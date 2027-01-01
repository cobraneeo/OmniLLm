"""The router serving agents on other company machines: private addresses only, its host names, NDA keys, mandatory TLS."""
from __future__ import annotations

import asyncio
import re
import socket
import ssl
import sys
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.gateway import GatewayConfig, GatewayServer, create_gateway_app, create_gateway_router
from backend.gateway.management import listen_host_error
from tests.test_gateway import ENGINE, _auth, _free_port, _store


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "::1", "0.0.0.0", "::", "192.168.1.10", "10.0.0.5", "fd00::5"])
def test_the_router_listens_on_this_machine_or_a_private_network(host: str) -> None:
    assert listen_host_error(host) == ""


@pytest.mark.parametrize("host", ["8.8.8.8", "2001:4860:4860::8888", "servidor.lan", "example.com"])
def test_never_on_a_public_address_or_a_name(host: str) -> None:
    assert listen_host_error(host)


def test_allowed_hosts_are_bare_names() -> None:
    cfg = GatewayConfig(host="0.0.0.0", allowed_hosts=[" Servidor.LAN. ", "192.168.1.10", "servidor.lan", ""])
    assert cfg.allowed_hosts == ["servidor.lan", "192.168.1.10"]
    assert cfg.listens_beyond_loopback and not GatewayConfig().listens_beyond_loopback
    with pytest.raises(ValueError):
        GatewayConfig(allowed_hosts=["http://servidor:7870"])


def _app(tmp_path: Path, config: GatewayConfig):
    store = _store(tmp_path)
    store.set_config(config)
    _, normal = store.create_client("portatil")
    _, nda = store.create_client("portatil-nda", nda=True)
    app = create_gateway_app(store, lambda: ENGINE, transport=httpx.MockTransport(lambda r: httpx.Response(200, json={})))
    return app, normal, nda


def test_other_machines_call_it_by_its_allowed_names(tmp_path: Path) -> None:
    app, normal, _ = _app(tmp_path, GatewayConfig(enabled=True, host="0.0.0.0", allowed_hosts=["192.168.1.10"]))
    by_ip = TestClient(app, base_url="http://192.168.1.10:7870")
    assert by_ip.get("/v1/models", headers=_auth(normal)).status_code == 200
    rebound = TestClient(app, base_url="http://atacante.example:7870")
    assert rebound.get("/v1/models", headers=_auth(normal)).json()["error"]["code"] == "host_refused"
    # Its key is still required.
    assert by_ip.get("/v1/models").status_code == 401


def test_a_key_says_whether_it_is_an_nda_client(tmp_path: Path) -> None:
    app, normal, nda = _app(tmp_path, GatewayConfig())
    c = TestClient(app, base_url="http://127.0.0.1:7870")
    assert c.get("/v1/omnillm/client", headers=_auth(nda)).json() == {"object": "omnillm.client", "id": "portatil-nda", "nda": True}
    assert c.get("/v1/omnillm/client", headers=_auth(normal)).json()["nda"] is False
    assert c.get("/v1/omnillm/client").status_code == 401
    assert c.get("/v1/omnillm/client", headers=_auth("omk_falsa")).status_code == 401


def test_router_beyond_loopback_only_serves_https(tmp_path: Path) -> None:
    from micro_harness.local_only import _find_openssl_bin

    if not _find_openssl_bin():
        pytest.skip("openssl not available")

    async def scenario() -> None:
        store = _store(tmp_path)
        _, nda = store.create_client("portatil-nda", nda=True)
        app = create_gateway_app(store, lambda: ENGINE)
        server = GatewayServer(app, tls_dir=tmp_path / "gateway_tls")
        port = _free_port()
        cfg = GatewayConfig(enabled=True, host="0.0.0.0", port=port, allowed_hosts=["127.0.0.1"])
        await server.start(cfg)
        try:
            assert server.running and server.error == ""
            assert server.tls_enabled is True
            assert server.scheme == "https"
            assert re.fullmatch(r"([0-9A-F]{2}:){31}[0-9A-F]{2}", server.tls_fingerprint)

            # Cleartext HTTP against the LAN router must fail.
            async with httpx.AsyncClient() as plain:
                with pytest.raises(httpx.HTTPError):
                    await plain.get(f"http://127.0.0.1:{port}/v1/omnillm/client", headers=_auth(nda))

            # HTTPS using the generated certificate succeeds.
            cert_path = tmp_path / "gateway_tls" / "lan_cert.pem"
            ssl_ctx = ssl.create_default_context(cafile=str(cert_path))
            async with httpx.AsyncClient(verify=ssl_ctx) as tls_client:
                resp = await tls_client.get(f"https://127.0.0.1:{port}/v1/omnillm/client", headers=_auth(nda))
                assert resp.status_code == 200
                assert resp.json()["nda"] is True
        finally:
            await server.stop()

    asyncio.run(scenario())


def test_router_beyond_loopback_refuses_to_start_without_tls(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi import FastAPI

    store = _store(tmp_path)
    app = create_gateway_app(store, lambda: ENGINE)
    server = GatewayServer(app, tls_dir=tmp_path / "gateway_tls")
    monkeypatch.setattr("backend.gateway.server.ensure_lan_tls_cert", lambda *a, **k: None)

    mgmt = FastAPI()
    mgmt.include_router(create_gateway_router(store, server, lambda: ENGINE), prefix="/api/gateway")
    c = TestClient(mgmt, base_url="http://127.0.0.1:7860")
    r = c.put("/api/gateway/config", json={"enabled": True, "host": "0.0.0.0", "port": _free_port(), "allowed_hosts": ["192.168.1.10"]})
    assert r.status_code == 409
    assert "TLS" in r.json()["detail"]
    st = c.get("/api/gateway/status").json()
    assert st["running"] is False and st["tls"] is False and st["tls_fingerprint"] == ""


def test_gateway_status_reports_https_and_fingerprint(tmp_path: Path) -> None:
    from fastapi import FastAPI
    from micro_harness.local_only import _find_openssl_bin

    if not _find_openssl_bin():
        pytest.skip("openssl not available")

    store = _store(tmp_path)
    server = GatewayServer(create_gateway_app(store, lambda: ENGINE), tls_dir=tmp_path / "gateway_tls")
    mgmt = FastAPI()
    mgmt.include_router(create_gateway_router(store, server, lambda: ENGINE), prefix="/api/gateway")
    port = _free_port()
    with TestClient(mgmt, base_url="http://127.0.0.1:7860") as c:
        r = c.put("/api/gateway/config", json={"enabled": True, "host": "0.0.0.0", "port": port, "allowed_hosts": ["192.168.1.10"]})
        try:
            assert r.status_code == 200
            st = r.json()
            assert st["running"] is True
            assert st["tls"] is True
            assert st["url"] == f"https://192.168.1.10:{port}/v1"
            assert re.fullmatch(r"([0-9A-F]{2}:){31}[0-9A-F]{2}", st["tls_fingerprint"])
        finally:
            c.put("/api/gateway/config", json={"enabled": False, "host": "0.0.0.0", "port": port, "allowed_hosts": ["192.168.1.10"]})


def test_launch_main_api_enforces_https_in_lan_mode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    import launch
    from micro_harness.local_only import _find_openssl_bin

    if not _find_openssl_bin():
        pytest.skip("openssl not available")

    monkeypatch.setattr(launch, "DATA_DIR", tmp_path / "data")
    monkeypatch.setenv("OMNILLM_LAN_TOKEN", "fixed-omnillm-lan-token")
    for var in ("OMNILLM_ALLOWED_HOSTS", "OMNILLM_ALLOWED_ORIGINS"):
        monkeypatch.setenv(var, "")
        monkeypatch.delenv(var)

    captured: dict = {}

    class DummyServer:
        def __init__(self, config) -> None:
            captured["config"] = config
            self.should_exit = False

        def run(self) -> None:
            captured["ran"] = True

    monkeypatch.setattr(launch.uvicorn, "Server", DummyServer)
    monkeypatch.setattr(launch, "find_free_port", lambda host, preferred, strict=False: _free_port())
    monkeypatch.setattr(sys, "argv", ["launch.py", "--allow-external", "--no-window"])
    launch.main()

    cfg = captured["config"]
    assert captured.get("ran") is True
    assert cfg.host == "0.0.0.0"
    assert cfg.ssl_certfile and Path(cfg.ssl_certfile).is_file()
    assert cfg.ssl_keyfile and Path(cfg.ssl_keyfile).is_file()
    assert "https://" in (launch.os.environ.get("OMNILLM_ALLOWED_ORIGINS") or "")
    out = capsys.readouterr().out
    assert "TLS" in out and "https://" in out and "?token=" not in out

    # Fail-closed: if TLS cert creation fails in LAN mode, launch.py aborts instead of serving HTTP.
    monkeypatch.setattr(launch, "resolve_lan_tls_config", lambda *a, **k: None)
    with pytest.raises(SystemExit, match="TLS"):
        launch.main()
