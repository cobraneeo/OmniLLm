"""Adding a node by accepting it on the other machine (``backend.gateway.pairing``): no key copied by hand."""
from __future__ import annotations

import asyncio
import secrets
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.gateway import GatewayStore, create_gateway_app
from backend.gateway.models import GatewayNode
from backend.gateway.pairing import MAX_REQUESTS, PairingClient, PairingDesk, PairingError, code, commitment
from backend.main import create_app
from micro_harness.secrets import SecretStore


def _store(tmp: Path) -> GatewayStore:
    tmp.mkdir(exist_ok=True)
    return GatewayStore(tmp, SecretStore("omnillm-test", tmp / ".secrets.json", use_os_keyring=False))


class Pair:
    """``client`` asks the router of ``app``, reached as 192.168.1.20."""

    def __init__(self, tmp: Path) -> None:
        self.here, self.there = _store(tmp / "here"), _store(tmp / "there")
        self.app = create_gateway_app(self.there, lambda: None)
        self.desk: PairingDesk = self.app.state.pairing
        self.client = PairingClient(self.here, transport=httpx.MockTransport(self._handle))

    async def _handle(self, request: httpx.Request) -> httpx.Response:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app)) as http:
            r = await http.post(f"http://127.0.0.1{request.url.path}", content=request.content)
        return httpx.Response(r.status_code, json=r.json())

    def accept(self) -> None:
        self.desk.decide(self.desk.pending()[0]["id"], lambda name: self.there.rotate_client("nodo-x", name=name)[1])


def test_ask_accept_and_use(tmp_path) -> None:
    p = Pair(tmp_path)

    async def go() -> None:
        asked = await p.client.ask("http://192.168.1.20:7870")
        [seen] = p.desk.pending()
        assert seen["code"] == asked["code"] and len(asked["code"]) == 6
        assert await p.client.check(asked["id"]) == {"status": "pending"} and p.here.list_nodes() == []
        p.accept()
        assert (await p.client.check(asked["id"]))["status"] == "accepted"
        with pytest.raises(PairingError):
            await p.client.check(asked["id"])
    asyncio.run(go())
    [node] = p.here.list_nodes()
    assert node.base_url == "http://192.168.1.20:7870/v1" and p.there.authenticate(node.api_key).id == "nodo-x"
    assert p.desk.pending() == []


def test_asking_again_renews_the_same_node(tmp_path) -> None:
    p = Pair(tmp_path)
    p.here.upsert_node(GatewayNode(id="pc", name="PC", base_url="http://192.168.1.20:7870/v1", api_key="omk_old", slots=3))

    async def go() -> None:
        asked = await p.client.ask("http://192.168.1.20:7870/v1")
        p.accept()
        await p.client.check(asked["id"])
    asyncio.run(go())
    [node] = p.here.list_nodes()
    assert (node.id, node.slots) == ("pc", 3) and p.there.authenticate(node.api_key)


def test_rejected_saves_nothing(tmp_path) -> None:
    p = Pair(tmp_path)

    async def go() -> dict[str, str]:
        asked = await p.client.ask("http://192.168.1.20:7870")
        p.desk.decide(p.desk.pending()[0]["id"], None)
        return await p.client.check(asked["id"])
    assert asyncio.run(go()) == {"status": "rejected"}
    assert p.here.list_nodes() == [] and p.there.list_clients() == []


def test_someone_in_between_shows_another_code() -> None:
    desk = PairingDesk()
    mine, theirs = secrets.token_hex(32), secrets.token_hex(32)
    asked = desk.handle({"commit": commitment(theirs)}, "1", "REAL")
    desk.handle({"id": asked["id"], "nonce": theirs}, "1", "REAL")
    assert desk.pending()[0]["code"] == code(theirs, asked["nonce"], "REAL")
    assert code(mine, asked["nonce"], "REAL") != code(mine, asked["nonce"], "OTHER")
    # The number can't be changed once the other one is known.
    again = desk.handle({"commit": commitment(mine)}, "2", "REAL")
    with pytest.raises(PairingError):
        desk.handle({"id": again["id"], "nonce": theirs}, "2", "REAL")


def test_limits() -> None:
    now = [0.0]
    desk = PairingDesk(clock=lambda: now[0])
    for i in range(MAX_REQUESTS):
        desk.handle({"commit": "a" * 64}, str(i))
    desk.handle({"commit": "a" * 64}, "0")
    with pytest.raises(PairingError):
        desk.handle({"commit": "a" * 64}, "other")
    now[0] = 301.0
    desk.handle({"commit": "a" * 64}, "other")
    for bad in ([], {}, {"commit": 1}, {"id": []}, {"id": "x"}):
        with pytest.raises(PairingError):
            desk.handle(bad, "9")


def test_an_older_omnillm_is_told(tmp_path) -> None:
    client = PairingClient(_store(tmp_path), transport=httpx.MockTransport(lambda r: httpx.Response(404, json={"detail": "Not Found"})))
    with pytest.raises(PairingError, match="versión anterior"):
        asyncio.run(client.ask("http://192.168.1.20:7870"))


def test_router_refuses_browsers_and_service_mode_has_none(tmp_path) -> None:
    app = create_gateway_app(_store(tmp_path), lambda: None)
    c = TestClient(app, base_url="http://127.0.0.1:7870")
    assert c.post("/v1/omnillm/pair", json={}, headers={"origin": "http://x"}).status_code == 403
    assert c.post("/v1/omnillm/pair", content=b"[" * 5000).status_code == 413
    assert c.post("/v1/omnillm/pair", content=b"{").status_code == 400
    service = create_gateway_app(_store(tmp_path / "s"), lambda: None, service=True, router_token="t" * 40)
    assert TestClient(service, base_url="http://127.0.0.1:7870").post("/v1/omnillm/pair", json={"commit": "a" * 64}).status_code == 404


def test_management(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("OMNILLM_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("OMNILLM_DISABLE_KEYRING", "1")
    c = TestClient(create_app(), base_url="http://127.0.0.1:7860")
    assert c.get("/api/gateway/pairing-requests").json() == []
    assert c.post("/api/gateway/pairing-requests/x/accept").status_code == 404
    assert c.post("/api/gateway/nodes-pair", json={"base_url": "http://example.com/v1"}).status_code == 400
    assert c.post("/api/gateway/nodes-pair/x").status_code == 404
