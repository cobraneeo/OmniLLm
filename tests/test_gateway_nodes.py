"""Requests shared among several OmniLLm (``backend.gateway.nodes``). Real routers, in memory, on fake engines."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Optional

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.gateway import ActiveEngine, GatewayBackend, GatewayStore, create_gateway_app, node_discovery
from backend.gateway.models import GatewayNode, NodeSettings
from backend.gateway.node_discovery import discover, lan_addresses
from backend.gateway.nodes import conversation_key, same_model
from backend.main import create_app
from micro_harness.secrets import SecretStore


class Net:
    """Sends each request to the router or engine of its host; the engines wait while ``hold`` is set."""

    def __init__(self) -> None:
        self.routers: dict[str, httpx.ASGITransport] = {}
        self.engine_calls: list[tuple[str, dict[str, Any]]] = []
        self.node_requests: list[httpx.Request] = []
        self.down: set[str] = set()
        self.status: dict[str, int] = {}
        self.hold: Optional[asyncio.Event] = None

    async def handle(self, request: httpx.Request) -> httpx.Response:
        host = request.url.host
        if host in self.down:
            raise httpx.ConnectError("apagado", request=request)
        if host in self.routers:
            if request.method == "POST":
                self.node_requests.append(request)
            sent = httpx.Request(request.method, request.url, headers={**request.headers, "host": "127.0.0.1"},
                                 content=await request.aread())
            async with httpx.AsyncClient(transport=self.routers[host]) as http:
                r = await http.send(sent)
            return httpx.Response(r.status_code, headers=r.headers, content=r.content)
        body = json.loads(request.content)
        self.engine_calls.append((host, body))
        if self.hold is not None:
            await self.hold.wait()
        if host in self.status:
            return httpx.Response(self.status[host], json={"error": {"message": "fallo"}})
        if body.get("stream"):
            chunk = {"choices": [{"index": 0, "delta": {"content": host}}]}
            return httpx.Response(200, content=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode(),
                                  headers={"content-type": "text/event-stream"})
        return httpx.Response(200, json={"object": "chat.completion", "model": body["model"],
                                         "choices": [{"index": 0, "message": {"role": "assistant", "content": host}, "finish_reason": "stop"}],
                                         "usage": {"prompt_tokens": 2, "completion_tokens": 1}})

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handle)


class Machine:
    def __init__(self, net: Net, tmp: Path, ip: str, engine: Optional[ActiveEngine]) -> None:
        tmp.mkdir()
        self.net, self.ip, self.engine = net, ip, engine
        self.store = GatewayStore(tmp, SecretStore("omnillm-test", tmp / ".secrets.json", use_os_keyring=False))
        _, self.key = self.store.create_client("agente")
        _, self.nda = self.store.create_client("reservado", nda=True)
        self.app = create_gateway_app(self.store, lambda: self.engine, transport=net.transport)
        net.routers[ip] = httpx.ASGITransport(app=self.app)

    @property
    def pool(self):
        return self.app.state.nodes

    def add(self, other: "Machine", **extra: Any) -> None:
        self.store.upsert_node(GatewayNode(id=extra.pop("id", "pc"), base_url=f"http://{other.ip}:7870/v1",
                                           api_key=extra.pop("api_key", other.key), **extra))

    async def ask(self, text: str = "hola", model: str = "omnillm", key: str = "", headers: Optional[dict] = None,
                  path: str = "chat/completions", **body: Any) -> httpx.Response:
        async with httpx.AsyncClient(transport=self.net.routers[self.ip], base_url="http://127.0.0.1:7870") as http:
            return await http.post(f"/v1/{path}", headers={"Authorization": f"Bearer {key or self.key}", **(headers or {})},
                                   json={"model": model, "messages": [{"role": "user", "content": text}], **body})


def _engine(host: str, model: str = "qwen4", **kw: Any) -> ActiveEngine:
    return ActiveEngine(base_url=f"http://{host}:8080", model=model, **kw)


@pytest.fixture()
def net() -> Net:
    return Net()


@pytest.fixture()
def pair(net: Net, tmp_path: Path) -> tuple[Machine, Machine]:
    """``mac`` has ``pc`` as a node. Their engines are the hosts 10.1.0.1 and 10.1.0.2."""
    mac = Machine(net, tmp_path / "mac", "192.168.1.10", _engine("10.1.0.1"))
    pc = Machine(net, tmp_path / "pc", "192.168.1.20", _engine("10.1.0.2"))
    mac.add(pc)
    return mac, pc


async def _at_once(machine: Machine, net: Net, count: int, **kw: Any) -> list[str]:
    """``count`` different conversations together, none answered until all are being served."""
    net.hold = asyncio.Event()
    before = len(net.engine_calls)
    tasks = []
    for i in range(count):
        tasks.append(asyncio.create_task(machine.ask(f"tarea {i}", **kw)))
        while len(net.engine_calls) < before + i + 1:
            await asyncio.sleep(0)
    net.hold.set()
    for r in await asyncio.gather(*tasks):
        assert r.status_code == 200, r.text
    net.hold = None
    return [h for h, _ in net.engine_calls[before:]]


def test_three_requests_are_two_here_and_one_there(pair, net) -> None:
    mac, pc = pair
    assert asyncio.run(_at_once(mac, net, 3)) == ["10.1.0.1", "10.1.0.2", "10.1.0.1"]
    assert not any(mac.pool.inflight.values()) and not any(pc.pool.inflight.values())  # every place given back


def test_the_primary_breaks_ties_and_places_weigh(pair, net) -> None:
    mac, _ = pair
    mac.store.set_node_settings(NodeSettings(primary="pc", local_slots=1))
    mac.store.upsert_node(mac.store.get_node("pc").model_copy(update={"slots": 2}))
    assert asyncio.run(_at_once(mac, net, 3)) == ["10.1.0.2", "10.1.0.1", "10.1.0.2"]


def test_primary_mode_fills_the_primary_first(pair, net) -> None:
    mac, _ = pair
    mac.store.set_node_settings(NodeSettings(mode="primario", primary="local", local_slots=2))
    assert asyncio.run(_at_once(mac, net, 3)) == ["10.1.0.1", "10.1.0.1", "10.1.0.2"]


def test_the_work_a_node_already_has_counts(pair, net) -> None:
    mac, pc = pair
    pc.pool.inflight["local"] = 1  # someone is using the PC directly
    mac.store.set_node_settings(NodeSettings(primary="pc"))

    async def go() -> str:
        return (await mac.ask()).json()["choices"][0]["message"]["content"]
    assert asyncio.run(go()) == "10.1.0.1"


def test_a_conversation_goes_back_to_its_node(pair, net) -> None:
    mac, _ = pair

    async def go() -> list[str]:
        await _at_once(mac, net, 2)  # «tarea 1» went to the PC
        r = await mac.ask(model="omnillm", messages=[
            {"role": "user", "content": "tarea 1"}, {"role": "assistant", "content": "x"}, {"role": "user", "content": "sigue"}])
        return [r.headers["x-omnillm-backend"], (await mac.ask("otra")).headers["x-omnillm-backend"]]
    assert asyncio.run(go()) == ["nodo:pc", "local"]


@pytest.mark.parametrize("broken", ["down", "error"])
def test_if_a_node_fails_another_answers(pair, net, broken) -> None:
    mac, _ = pair
    mac.store.set_node_settings(NodeSettings(primary="pc"))

    async def go() -> list[httpx.Response]:
        first = await mac.ask("a")
        if broken == "down":
            net.down.add("192.168.1.20")
        else:
            net.status["10.1.0.2"] = 503
        return [first, await mac.ask("b")]
    first, second = asyncio.run(go())
    assert first.headers["x-omnillm-backend"] == "nodo:pc"
    assert second.status_code == 200 and second.headers["x-omnillm-backend"] == "local"
    assert [e["api"] for e in mac.app.state.recent][-2:] == ["openai·nodo:fallido", "openai"]


def test_two_that_share_with_each_other_do_not_loop(pair, net) -> None:
    mac, pc = pair
    pc.add(mac, id="mac")
    for m in (mac, pc):
        m.store.set_node_settings(NodeSettings(primary="pc" if m is mac else "mac"))

    async def go() -> httpx.Response:
        return await mac.ask()
    assert asyncio.run(go()).json()["choices"][0]["message"]["content"] == "10.1.0.2"
    assert len(net.node_requests) == 1


def test_without_an_engine_here_the_node_serves(pair, net) -> None:
    mac, _ = pair
    mac.engine = None

    async def go() -> tuple[Any, Any]:
        async with httpx.AsyncClient(transport=net.routers[mac.ip], base_url="http://127.0.0.1") as http:
            listed = (await http.get("/v1/models", headers={"x-api-key": mac.key})).json()
        return listed, await mac.ask()
    listed, answer = asyncio.run(go())
    assert [m["id"] for m in listed["data"]] == ["omnillm"]
    assert answer.status_code == 200 and answer.headers["x-omnillm-backend"] == "nodo:pc"


def test_model_names(pair, net) -> None:
    mac, pc = pair
    pc.engine = _engine("10.1.0.2", "llama")
    mac.store.set_node_settings(NodeSettings(primary="pc"))

    async def go() -> list[Any]:
        out = [(await mac.ask(model=m)).headers.get("x-omnillm-backend") for m in ("omnillm", "llama", "qwen4", "local/qwen4")]
        mac.store.set_node_settings(NodeSettings(primary="pc", same_model=True))
        return [*out, (await mac.ask("nueva")).headers["x-omnillm-backend"]]
    assert asyncio.run(go()) == ["nodo:pc", "nodo:pc", "local", "local", "local"]
    assert same_model((r"C:\m\Qwen4-IQ4.gguf", ""), ("qwen4-iq4", "")) and not same_model(("", ""), ("", ""))


def test_nda_only_goes_to_private_models(pair, net) -> None:
    mac, pc = pair
    mac.store.set_node_settings(NodeSettings(primary="pc"))

    async def go() -> list[str]:
        out = [(await mac.ask("a", key=mac.nda)).headers["x-omnillm-backend"]]
        pc.engine = _engine("10.1.0.2", "gpt-oss:120b-cloud")
        await mac.pool.refresh()
        return [*out, (await mac.ask("b", key=mac.nda)).headers["x-omnillm-backend"]]
    assert asyncio.run(go()) == ["nodo:pc", "local"]
    assert net.node_requests[0].headers["x-omnillm-confidencial"] == "1"


def test_anthropic_and_streaming_through_a_node(pair, net) -> None:
    mac, _ = pair
    mac.store.set_node_settings(NodeSettings(primary="pc"))

    async def go() -> tuple[httpx.Response, httpx.Response]:
        return (await mac.ask(path="messages", max_tokens=50), await mac.ask("b", stream=True))
    claude, stream = asyncio.run(go())
    assert claude.json()["content"][0]["text"] == "10.1.0.2" and claude.json()["model"] == "omnillm"
    assert "10.1.0.2" in stream.text and stream.headers["x-omnillm-backend"] == "nodo:pc"
    assert not any(mac.pool.inflight.values())


@pytest.mark.parametrize("stream", [True, False])
def test_hanging_up_before_the_answer_gives_the_place_back(pair, net, monkeypatch, stream) -> None:
    mac, _ = pair
    mac.store.set_node_settings(NodeSettings(primary="pc"))
    monkeypatch.setattr("backend.gateway.app._HANGUP_CHECK_S", 0.02)
    body = json.dumps({"model": "omnillm", "stream": stream, "messages": [{"role": "user", "content": "hola"}]}).encode()
    scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"}, "http_version": "1.1", "method": "POST",
             "scheme": "http", "path": "/v1/chat/completions", "raw_path": b"/v1/chat/completions", "query_string": b"",
             "root_path": "", "client": ("127.0.0.1", 5000), "server": ("127.0.0.1", 7870),
             "headers": [(b"host", b"127.0.0.1:7870"), (b"authorization", f"Bearer {mac.key}".encode()),
                         (b"content-type", b"application/json")]}

    async def go() -> None:
        net.hold, hung_up, sent = asyncio.Event(), asyncio.Event(), []
        parts = [{"type": "http.request", "body": body[:20], "more_body": True},
                 {"type": "http.request", "body": body[20:], "more_body": False}]

        async def receive() -> dict[str, Any]:
            if parts:
                return parts.pop(0)
            await hung_up.wait()
            return {"type": "http.disconnect"}

        async def send(message: dict[str, Any]) -> None:
            sent.append(message)

        task = asyncio.create_task(mac.app(scope, receive, send))
        while not net.engine_calls:
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.1)
        assert not task.done() and mac.pool.inflight["nodo:pc"] == 1  # the engine is silent, but the client waits
        hung_up.set()
        await asyncio.wait_for(task, 5)
        assert not sent and not any(mac.pool.inflight.values())
    asyncio.run(go())


def test_a_long_request_skips_the_node_with_a_small_window(pair, net) -> None:
    mac, pc = pair
    pc.engine = _engine("10.1.0.2", context_window=2048)
    mac.store.set_node_settings(NodeSettings(primary="pc"))

    async def go() -> str:
        return (await mac.ask("palabra " * 4000)).headers["x-omnillm-backend"]
    assert asyncio.run(go()) == "local"


def test_status_problems_are_told(pair, net, tmp_path) -> None:
    mac, pc = pair
    mac.add(pc, id="mala", api_key="omk_no-vale")
    mac.add(mac, id="yo")

    async def go() -> dict[str, Any]:
        return await mac.pool.view()
    view = asyncio.run(go())
    by_id = {n["id"]: n for n in view["nodes"]}
    assert by_id["pc"]["online"] and by_id["pc"]["model"] == "qwen4" and pc.key not in json.dumps(view)
    assert "clave" in by_id["mala"]["error"] and "mismo equipo" in by_id["yo"]["error"]


def test_an_older_omnillm_is_a_node_too(net, tmp_path) -> None:
    mac = Machine(net, tmp_path / "mac", "192.168.1.10", None)

    def old(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "omnillm", "omnillm": {"privacy": "privado", "alias_of": "local/qwen4"}}]})
        return httpx.Response(404, json={"detail": "Not Found"})
    mac.pool._transport = httpx.MockTransport(old)
    mac.store.upsert_node(GatewayNode(id="viejo", base_url="http://192.168.1.30:7870", api_key="omk_x"))

    async def go() -> dict[str, Any]:
        return (await mac.pool.view())["nodes"][0]
    node = asyncio.run(go())
    assert node["online"] and node["legacy"] and node["model"] == "qwen4" and node["base_url"].endswith(":7870/v1")


def test_keys_live_in_the_secret_store(pair, tmp_path) -> None:
    mac, pc = pair
    assert pc.key not in (tmp_path / "mac" / "gateway.json").read_text(encoding="utf-8")
    again = GatewayStore(tmp_path / "mac", SecretStore("omnillm-test", tmp_path / "mac" / ".secrets.json", use_os_keyring=False))
    assert again.get_node("pc").api_key == pc.key
    moved = again.upsert_node(GatewayNode(id="pc", base_url="http://192.168.1.99:7870/v1"))
    assert moved.api_key == ""  # the key was typed for another server


def test_conversation_key_ignores_later_turns() -> None:
    first = {"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "a"}]}
    later = {"messages": [*first["messages"], {"role": "assistant", "content": "b"}, {"role": "user", "content": "c"}]}
    assert conversation_key("x", first) == conversation_key("x", later) != conversation_key("y", first)


def test_management_api(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("OMNILLM_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("OMNILLM_DISABLE_KEYRING", "1")  # never this machine's own keys
    client = TestClient(create_app(), base_url="http://127.0.0.1:7860")
    base = "/api/gateway"
    node = {"id": "pc", "base_url": "http://192.168.1.20:7870/v1", "api_key": "omk_secreta-larga-1234", "enabled": False}
    saved = client.put(f"{base}/nodes/pc", json=node)
    assert saved.status_code == 200 and "omk_secreta" not in saved.text
    assert client.put(f"{base}/nodes/pc", json={**node, "base_url": "https://api.example.com/v1"}).status_code == 400
    assert client.put(f"{base}/nodes/pc", json={**node, "base_url": "http://192.168.1.21:7870/v1", "api_key": ""}).status_code == 400
    assert client.put(f"{base}/nodes/pc", json={**node, "ca_pem": "no es un certificado"}).status_code == 400
    assert client.put(f"{base}/nodes-settings", json={"primary": "nadie"}).status_code == 400
    assert client.put(f"{base}/nodes-settings", json={"primary": "pc", "mode": "primario"}).json()["settings"]["primary"] == "pc"
    assert client.delete(f"{base}/nodes/pc").json()["settings"]["primary"] == "local"


def test_discovery(monkeypatch) -> None:
    assert "192.168.1.10" not in lan_addresses(["192.168.1.10"]) and len(lan_addresses(["192.168.1.10", "8.8.8.8"])) == 253

    async def listens(host: str, port: int) -> bool:
        return (host, port) in {("192.168.1.20", 7870), ("192.168.1.21", 7870), ("192.168.1.22", 7443)}

    async def identify(host: str, port: int):
        return None if host.endswith(".21") else {"kind": "x", "base_url": f"http://{host}:{port}/v1", "fingerprint": ""}

    async def name(_host: str) -> str:
        return "equipo"
    monkeypatch.setattr(node_discovery, "_listens", listens)
    monkeypatch.setattr(node_discovery, "identify", identify)
    monkeypatch.setattr(node_discovery, "_name", name)
    found = asyncio.run(discover(7870, lan_addresses(["192.168.1.10"])))
    assert [f["host"] for f in found] == ["192.168.1.20", "192.168.1.22"]


def test_a_backend_cannot_pass_for_a_node() -> None:
    with pytest.raises(ValueError):
        GatewayBackend(id="nodo:pc", base_url="http://10.0.0.5")
