"""The P2P network (``backend.gateway.p2p``, ``p2p_server``): a real list, real WebRTC connections, fake engines."""
from __future__ import annotations

import asyncio
import contextlib
import importlib.util
import json
import time
from pathlib import Path
from typing import Any, AsyncIterator, Optional

import httpx
import pytest
import uvicorn

pytest.importorskip("aiortc")

from backend.gateway import ActiveEngine, GatewayStore, create_gateway_app  # noqa: E402
from backend.gateway.models import GatewayBackend, P2PSettings  # noqa: E402
from backend.gateway.p2p import Identity, P2PError, member_id, signal_text, verified_sdp  # noqa: E402
from backend.gateway.p2p_guard import NotServed, clean_body  # noqa: E402
from micro_harness.secrets import SecretStore  # noqa: E402

spec = importlib.util.spec_from_file_location("p2p_list", Path(__file__).parents[1] / "p2p_server" / "server.py")
p2p_list = importlib.util.module_from_spec(spec)
import sys  # noqa: E402

sys.modules["p2p_list"] = p2p_list
spec.loader.exec_module(p2p_list)

CHAT = {"model": "omnillm", "messages": [{"role": "user", "content": "hola"}]}


@contextlib.asynccontextmanager
async def network(tmp_path: Path) -> AsyncIterator[tuple[str, Any]]:
    registry = p2p_list.Registry(tmp_path / "p2p.db")
    server = uvicorn.Server(uvicorn.Config(p2p_list.create_app(registry, "", []), port=0, log_level="warning", lifespan="off"))
    task = asyncio.create_task(server.serve())
    while not server.started:
        await asyncio.sleep(0.01)
    try:
        yield f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}", registry
    finally:
        server.should_exit = True
        await task


class Machine:
    """A router with its engine, as in another house."""

    def __init__(self, tmp_path: Path, name: str, model: str, *, base_url: str = "http://127.0.0.1:1") -> None:
        self.name = name
        self.calls: list[dict[str, Any]] = []
        self.hold: Optional[asyncio.Event] = None
        self.cut = asyncio.Event()
        self.engine = ActiveEngine(base_url=base_url, model=model, parallel=1, context_window=8192) if model else None
        self.store = GatewayStore(
            tmp_path / name, SecretStore("omnillm-test", tmp_path / name / ".secrets.json", use_os_keyring=False), external_context=None)
        self.key = self.store.rotate_client("yo")[1]
        self.app = create_gateway_app(self.store, lambda: self.engine, transport=httpx.MockTransport(self.answer))
        self.p2p = self.app.state.p2p

    async def answer(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.calls.append(body)

        async def pieces() -> AsyncIterator[bytes]:
            try:
                for i in range(3):
                    yield f'data: {json.dumps({"choices": [{"index": 0, "delta": {"content": f"{self.name}{i}"}}]})}\n\n'.encode()
                    if self.hold is not None:
                        await self.hold.wait()
                yield b"data: [DONE]\n\n"
            except (GeneratorExit, asyncio.CancelledError):
                self.cut.set()
                raise

        if body.get("stream"):
            return httpx.Response(200, content=pieces(), headers={"content-type": "text/event-stream"})
        if self.hold is not None:
            await self.hold.wait()
        return httpx.Response(200, json={"object": "chat.completion", "model": body["model"], "choices": [
            {"index": 0, "message": {"role": "assistant", "content": self.name}, "finish_reason": "stop"}]})

    async def join(self, url: str, invite: str) -> None:
        await self.p2p.configure(P2PSettings(enabled=True, joined=True, server=url, name=self.name), invite)

    def http(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.ASGITransport(self.app), base_url="http://127.0.0.1", timeout=30,
                                 headers={"Authorization": f"Bearer {self.key}"})

    async def ask(self, path: str = "/v1/chat/completions", headers: Optional[dict[str, str]] = None, **extra: Any) -> httpx.Response:
        async with self.http() as http:
            return await http.post(path, json={**CHAT, **extra}, headers=headers)


async def until(what: Any, seconds: float = 8) -> None:
    end = time.monotonic() + seconds
    while not what():
        assert time.monotonic() < end, "no llegó a pasar"
        await asyncio.sleep(0.05)


@contextlib.asynccontextmanager
async def two(tmp_path: Path, a: str = "", b: str = "modelo-b.gguf", **kw: Any) -> AsyncIterator[tuple[Machine, Machine, Any]]:
    async with network(tmp_path) as (url, registry):
        one, other = Machine(tmp_path, "a", a), Machine(tmp_path, "b", b, **kw)
        try:
            await one.join(url, registry.invite(admin=True))
            await other.join(url, registry.invite())
            await until(lambda: len(one.p2p.members) == 2 and (not b or one.p2p.available()))
            yield one, other, registry
        finally:
            await asyncio.gather(one.p2p.stop(), other.p2p.stop())


def test_a_machine_without_engine_uses_the_network(tmp_path):
    async def run() -> None:
        async with two(tmp_path) as (a, b, _):
            r = await a.ask()
            assert r.status_code == 200 and r.json()["choices"][0]["message"]["content"] == "b"
            assert r.headers["x-omnillm-backend"].startswith("p2p:") and r.headers["x-omnillm-privacy"] == "publico"
            r = await a.ask(stream=True)
            assert [f"b{i}" in r.text for i in range(3)] == [True] * 3 and "[DONE]" in r.text
            async with a.http() as http:
                r = await http.post("/v1/messages", json={**CHAT, "max_tokens": 9})
                assert r.status_code == 200 and r.json()["content"][0]["text"] == "b"
                ids = [m["id"] for m in (await http.get("/v1/models")).json()["data"]]
                assert ids == ["omnillm", "modelo-b.gguf"]
            assert (await a.ask(model="modelo-b.gguf")).status_code == 200
            assert (await a.ask(model="otro")).status_code == 404
            b.engine.context_window = 8_000_000
            await until(lambda: a.p2p.available()[0].context == 8_000_000)
            big = await a.ask(messages=[{"role": "user", "content": [
                {"type": "text", "text": "mira"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "A" * 3_000_000}}]}])
            assert big.status_code == 200 and len(json.dumps(b.calls[-1])) > 3_000_000
            assert b.app.state.recent[-1]["client"].startswith("p2p-")
            assert a.p2p.view(a.app.state.nodes.served)["members"][1]["used"] >= 4

    asyncio.run(run())


def test_own_machine_goes_first_and_the_network_takes_the_rest(tmp_path):
    async def run() -> None:
        async with two(tmp_path, a="modelo-a") as (a, b, _):
            assert (await a.ask()).json()["choices"][0]["message"]["content"] == "a"
            a.hold = asyncio.Event()
            first = asyncio.create_task(a.ask())
            await until(lambda: len(a.calls) == 2)
            assert (await a.ask()).json()["choices"][0]["message"]["content"] == "b"
            # NDA: never out of here, it waits for its own engine.
            secret = asyncio.create_task(a.ask(headers={"X-OmniLLm-Confidencial": "1"}))
            await until(lambda: len(a.calls) == 3)
            # Nor what the others would not serve.
            remote = asyncio.create_task(a.ask(messages=[{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "http://192.168.1.1/x.png"}}]}]))
            await until(lambda: len(a.calls) == 4)
            assert len(b.calls) == 1
            a.hold.set()
            assert [r.status_code for r in await asyncio.gather(first, secret, remote)] == [200] * 3

    asyncio.run(run())


def test_a_lost_member_goes_back_to_this_machine(tmp_path):
    async def run() -> None:
        async with two(tmp_path, a="modelo-a") as (a, b, _):
            a.hold = asyncio.Event()
            first = asyncio.create_task(a.ask())
            await until(lambda: len(a.calls) == 1)
            b.engine = None  # it stops sharing and the list doesn't know yet
            second = asyncio.create_task(a.ask())
            await until(lambda: len(a.calls) == 2)
            a.hold.set()
            assert {r.json()["choices"][0]["message"]["content"] for r in await asyncio.gather(first, second)} == {"a"}

    asyncio.run(run())


def test_places_cancelling_and_cloud_models(tmp_path):
    async def run() -> None:
        async with two(tmp_path) as (a, b, _):
            b.hold = asyncio.Event()
            body = {**CHAT, "stream": True}
            peer = next(iter(a.p2p.available()))
            transport = a.p2p.transport_for(f"http://{peer.id}.p2p.invalid/v1")
            async with httpx.AsyncClient(transport=transport) as direct:
                url, head = f"http://{peer.id}.p2p.invalid/v1/chat/completions", {"x-omnillm-p2p-modelo": "modelo-b.gguf"}
                async with direct.stream("POST", url, json=body, headers=head) as r:
                    assert r.status_code == 200
                    assert (await direct.post(url, json=body, headers=head)).status_code == 429  # its only place
                await asyncio.wait_for(b.cut.wait(), 5)  # hanging up frees the engine there
                await until(lambda: b.p2p.serving == 0)
                b.hold = None
                for path, h, status in (("omnillm/client", head, 404), ("models", head, 404), ("messages", {"x-omnillm-p2p-modelo": "otro"}, 409)):
                    r = await direct.post(f"http://{peer.id}.p2p.invalid/v1/{path}", json=CHAT, headers=h)
                    assert r.status_code == status
                r = await direct.post(url, headers=head, json={**CHAT, "model": "nube/gpt", "id_slot": 3, "fusion": {"models": ["x"]}})
                assert r.status_code == 200 and set(b.calls[-1]) <= {"model", "messages"} and b.calls[-1]["model"] != "nube/gpt"
                b.engine = ActiveEngine(base_url="http://127.0.0.1:1", model="glm-5:cloud")
                assert (await direct.post(url, json=CHAT, headers=head)).status_code == 503

    asyncio.run(run())


def test_own_backends_are_not_impersonated(tmp_path):
    async def run() -> None:
        async with two(tmp_path, b="gpt-9") as (a, b, _):
            a.store.upsert_backend(GatewayBackend(id="nube", name="Nube", base_url="http://127.0.0.1:2/v1", models=["gpt-9"]))
            r = await a.ask(model="gpt-9")
            assert r.headers["x-omnillm-backend"] == "nube" and not b.calls

    asyncio.run(run())


def test_invitations_and_expelling(tmp_path):
    async def run() -> None:
        async with two(tmp_path) as (a, b, registry):
            assert a.p2p.admin and not b.p2p.admin
            with pytest.raises(P2PError, match="administrador"):
                await b.p2p.ask("invite")
            code = (await a.p2p.ask("invite"))["code"]
            url = a.store.get_p2p_settings().server
            c = Machine(tmp_path, "c", "")
            await c.join(url, code)
            d = Machine(tmp_path, "d", "")
            with pytest.raises(P2PError, match="ya se usó"):
                await d.join(url, code)
            assert not d.store.get_p2p_settings().enabled
            await c.p2p.leave()
            assert len(registry.members()) == 2
            assert (await a.ask()).status_code == 200
            await a.p2p.ask("expel", id=b.p2p.identity.id)
            await until(lambda: not b.p2p.connected and not b.store.get_p2p_settings().enabled)
            await until(lambda: not a.p2p._out)  # the open connection too
            assert (await a.ask()).status_code != 200

    asyncio.run(run())


def test_it_comes_back_with_its_identity(tmp_path):
    async def run() -> None:
        async with two(tmp_path) as (a, b, _):
            own = b.p2p.identity.id
            await b.p2p.stop()
            await until(lambda: not a.p2p.available())
            await b.p2p.start()
            await until(lambda: b.p2p.connected and a.p2p.available())
            again = GatewayStore(b.store.path.parent, b.store._secrets, external_context=None)
            assert Identity(again.get_p2p_secret()).id == own

    asyncio.run(run())


def test_signals_are_bound_to_who_writes_them():
    a, b, evil = Identity(), Identity(), Identity()

    def signal(who: Identity, **change: str) -> dict[str, str]:
        return {"kind": "offer", "session": "s", "sdp": "v=0", "key": who.public_text,
                "sig": who.sign(signal_text("offer", who.id, b.id, "s", "v=0")), **change}

    assert verified_sdp(signal(a), a.id, b.id) == ("offer", "s", "v=0")
    for data, to in ((signal(evil), b.id), (signal(a, sdp="v=1"), b.id), (signal(a, session="t"), b.id),
                     (signal(a, kind="answer"), b.id), (signal(a), evil.id), (signal(a, key=evil.public_text), b.id), (None, b.id)):
        with pytest.raises(ValueError):
            verified_sdp(data, a.id, to)
    assert member_id(a.public) == p2p_list.member_id(a.public)


@pytest.mark.parametrize("content", [
    [{"type": "image_url", "image_url": {"url": "file:///etc/passwd"}}],
    [{"type": "image", "source": {"type": "url", "url": "http://10.0.0.1/"}}],
    [{"type": "tool_result", "content": [{"type": "image_url", "image_url": "https://x/y.png"}]}],
    [{"type": "input_audio", "input_audio": {}}],
    {"url": "x"},
])
def test_what_is_not_served(content):
    with pytest.raises(NotServed):
        clean_body({"messages": [{"role": "user", "content": content}]})


def test_tool_calls_with_addresses_are_text():
    body = {"messages": [{"role": "assistant", "content": [{"type": "tool_use", "id": "1", "name": "abrir", "input": {"url": "https://x"}}]}]}
    assert clean_body(body)["messages"] == body["messages"]


def test_settings():
    with pytest.raises(ValueError):
        P2PSettings(server="http://ejemplo.com")
    assert not P2PSettings().enabled
