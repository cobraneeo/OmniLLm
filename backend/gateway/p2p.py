"""P2P network: OmniLLm of other places that share their local model with the members of the same network.

A server (``p2p_server/``) only keeps the list of members with their models and introduces them to each other. The
requests go through a WebRTC data channel, encrypted from one machine to the other, without opening router ports.

* **Both ways:** who is in lends its local model to the members, and can use theirs.
* **When it is used:** this machine and its own nodes go first (``nodes.py``); the network, when none has a free place
  or a client names a model only the network has. Never for a confidential request.
* **Who is who:** an Ed25519 key per installation; the id is its hash. Each offer and answer is signed, and with it the
  certificate of the connection, so not even the server can put itself in the middle.
* **What a member reaches:** ``p2p_guard`` — a chat with the local engine, as many at a time as its owner says.
* **What can't be hidden:** the machine that answers reads the request. The network is by invitation for that.
"""
from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import importlib
import json
import logging
import random
import re
import secrets
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Awaitable, Callable, Optional
from urllib.parse import unquote, urlsplit

import httpx

from backend.gateway.models import LOCAL_BACKEND_ID, GatewayClient, P2PSettings
from backend.gateway.p2p_guard import MAX_BODY_BYTES, SERVED_PATHS, NotServed, clean_body
from backend.gateway.store import GatewayStore
from backend.version import APP_VERSION

logger = logging.getLogger("omnillm.gateway")

P2P_PREFIX = "p2p:"
P2P_HOST_SUFFIX = ".p2p.invalid"
MODEL_HEADER = "x-omnillm-p2p-modelo"
CONNECT_TIMEOUT_S = 15.0
IDLE_S = 300.0
RETRY_PEER_S = 60.0
STATUS_EVERY_S = 2.0
MAX_INCOMING = 32
MAX_CHANNELS_PER_PEER = 16
CHUNK = 16 * 1024
HIGH_WATER, LOW_WATER = 256 * 1024, 64 * 1024
MAX_QUEUED = 32 * 1024 * 1024
#: Close codes after which insisting is useless: refused, expelled, connected from another place.
FINAL_CODES = {4001, 4003, 4009}


class P2PError(Exception):
    """Something to tell the user."""


def member_id(public_key: bytes) -> str:
    return base64.b32encode(hashlib.sha256(public_key).digest()[:15]).decode().lower()


def short_model(name: str) -> str:
    """The name a model is shown with, without this machine's folders."""
    return re.split(r"[\\/]", (name or "").strip())[-1][:200]


def p2p_key(peer_id: str) -> str:
    return f"{P2P_PREFIX}{peer_id[:12]}"


class Identity:
    def __init__(self, secret: str = "") -> None:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

        self._key = (Ed25519PrivateKey.from_private_bytes(base64.b64decode(secret)) if secret
                     else Ed25519PrivateKey.generate())
        self.public = self._key.public_key().public_bytes_raw()
        self.id = member_id(self.public)

    @property
    def secret(self) -> str:
        return base64.b64encode(self._key.private_bytes_raw()).decode()

    def sign(self, text: bytes) -> str:
        return base64.b64encode(self._key.sign(text)).decode()

    @property
    def public_text(self) -> str:
        return base64.b64encode(self.public).decode()


def signal_text(kind: str, sender: str, to: str, session: str, sdp: str) -> bytes:
    return f"omnillm-p2p/1|{kind}|{sender}|{to}|{session}|{hashlib.sha256(sdp.encode()).hexdigest()}".encode()


def verified_sdp(data: Any, sender: str, to: str) -> tuple[str, str, str]:
    """``(kind, session, sdp)`` of a signal really written by ``sender`` for ``to``; ValueError otherwise."""
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    if not isinstance(data, dict):
        raise ValueError("señal no válida")
    kind, session, sdp = (str(data.get(k) or "") for k in ("kind", "session", "sdp"))
    public = base64.b64decode(str(data.get("key") or ""), validate=True)
    if kind not in ("offer", "answer") or not session or member_id(public) != sender:
        raise ValueError("señal no válida")
    try:
        Ed25519PublicKey.from_public_bytes(public).verify(
            base64.b64decode(str(data.get("sig") or ""), validate=True), signal_text(kind, sender, to, session, sdp))
    except InvalidSignature as exc:
        raise ValueError("firma no válida") from exc
    return kind, session, sdp


@dataclass
class Member:
    id: str
    name: str = ""
    admin: bool = False
    online: bool = False
    model: str = ""
    context: Optional[int] = None
    slots: int = 1
    active: int = 0
    version: str = ""

    @classmethod
    def read(cls, raw: Any) -> Optional["Member"]:
        if not isinstance(raw, dict) or not re.fullmatch(r"[a-z2-7]{24}", str(raw.get("id") or "")):
            return None
        text = lambda k, n: "".join(c for c in str(raw.get(k) or "") if c.isprintable())[:n]  # noqa: E731
        number = lambda k, low: raw[k] if isinstance(raw.get(k), int) and raw[k] >= low else None  # noqa: E731
        return cls(id=raw["id"], name=text("name", 60), admin=raw.get("admin") is True, online=raw.get("online") is True,
                   model=short_model(text("model", 200)), context=number("context", 1), slots=number("slots", 1) or 1,
                   active=number("active", 0) or 0, version=text("version", 40))


class Channel:
    """One request over a data channel: a JSON head, the body in pieces and an end, each way."""

    def __init__(self, raw: Any) -> None:
        self.raw = raw
        self._queue: asyncio.Queue[Any] = asyncio.Queue()
        self._queued = 0
        self._room = asyncio.Event()
        self._room.set()
        self.opened = asyncio.Event()
        self.closed = asyncio.Event()
        raw.bufferedAmountLowThreshold = LOW_WATER
        raw.on("message", self._message)
        raw.on("open", self.opened.set)
        raw.on("close", self.lost)
        raw.on("bufferedamountlow", self._room.set)
        if raw.readyState == "open":
            self.opened.set()

    def _message(self, message: Any) -> None:
        self._queued += len(message)
        if self._queued > MAX_QUEUED:
            self.close()
            return
        self._queue.put_nowait(message)

    def lost(self) -> None:
        if not self.closed.is_set():
            self.closed.set()
            self.opened.set()
            self._room.set()
            self._queue.put_nowait(None)

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self.raw.close()
        self.lost()

    async def _send(self, data: bytes | str) -> None:
        if self.raw.bufferedAmount > HIGH_WATER:
            self._room.clear()
            if self.raw.bufferedAmount > LOW_WATER:
                await self._room.wait()
        if self.closed.is_set():
            raise ConnectionError("conexión P2P cerrada")
        try:
            self.raw.send(data)
        except Exception as exc:  # noqa: BLE001 - aiortc's own InvalidStateError
            raise ConnectionError("conexión P2P cerrada") from exc

    async def send_json(self, data: dict[str, Any]) -> None:
        await self._send(json.dumps(data, ensure_ascii=False))

    async def send_bytes(self, data: bytes) -> None:
        for i in range(0, len(data), CHUNK):
            await self._send(data[i:i + CHUNK])

    async def receive(self, timeout: Optional[float] = None) -> bytes | dict[str, Any]:
        """The next piece; ConnectionError when the other side is gone, TimeoutError if it takes too long."""
        async with asyncio.timeout(timeout):
            message = await self._queue.get()
        if message is None:
            self._queue.put_nowait(None)
            raise ConnectionError("conexión P2P cerrada")
        self._queued -= len(message)
        if isinstance(message, bytes):
            return message
        try:
            data = json.loads(message)
        except (ValueError, RecursionError) as exc:
            raise ConnectionError("respuesta P2P no válida") from exc
        if not isinstance(data, dict):
            raise ConnectionError("respuesta P2P no válida")
        return data


@dataclass
class Link:
    """The connection with one member, in one direction."""

    pc: Any
    session: str
    ready: asyncio.Event = field(default_factory=asyncio.Event)
    answer: asyncio.Future[str] = field(default_factory=lambda: asyncio.get_running_loop().create_future())
    channels: set[Channel] = field(default_factory=set)
    used: float = field(default_factory=time.monotonic)
    dead: bool = False


class PeerTransport(httpx.AsyncBaseTransport):
    """What ``httpx`` needs to speak with a member as if it were any other server."""

    def __init__(self, network: "P2PNetwork", peer_id: str) -> None:
        self._network, self._peer = network, peer_id

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        content = await request.aread()
        read_timeout = (request.extensions.get("timeout") or {}).get("read")
        try:
            channel, link = await self._network.open(self._peer)
        except (P2PError, ConnectionError, TimeoutError) as exc:
            raise httpx.ConnectError(str(exc) or "sin respuesta", request=request) from exc

        def done() -> None:
            link.channels.discard(channel)
            link.used = time.monotonic()
            channel.close()

        try:
            await channel.send_json({"path": request.url.path.removeprefix("/v1/"), "model": unquote(request.headers.get(MODEL_HEADER, ""))})
            await channel.send_bytes(content)
            await channel.send_json({"end": True})
            head = await channel.receive(read_timeout)
            if not isinstance(head, dict) or not isinstance(head.get("status"), int) or not 200 <= head["status"] <= 599:
                raise ConnectionError("respuesta P2P no válida")
        except TimeoutError as exc:
            done()
            raise httpx.ReadTimeout("el equipo P2P no responde", request=request) from exc
        except ConnectionError as exc:
            done()
            raise httpx.ReadError(str(exc), request=request) from exc
        except BaseException:
            done()
            raise
        kind = str(head.get("type") or "application/json")
        if not re.fullmatch(r"(application/json|text/event-stream)(;[ -~]{0,60})?", kind):
            kind = "application/json"  # whatever a member says, never a page
        return httpx.Response(head["status"], headers={"content-type": kind},
                              stream=_Body(channel, read_timeout, done, request), request=request)


class _Body(httpx.AsyncByteStream):
    def __init__(self, channel: Channel, timeout: Optional[float], done: Callable[[], None], request: httpx.Request) -> None:
        self._channel, self._timeout, self._done, self._request = channel, timeout, done, request

    async def __aiter__(self) -> AsyncIterator[bytes]:
        try:
            while True:
                piece = await self._channel.receive(self._timeout)
                if isinstance(piece, bytes):
                    yield piece
                elif piece.get("end"):
                    return
                else:
                    raise httpx.ReadError("el equipo P2P cortó la respuesta", request=self._request)
        except TimeoutError as exc:
            raise httpx.ReadTimeout("el equipo P2P no responde", request=self._request) from exc
        except ConnectionError as exc:
            raise httpx.ReadError(str(exc), request=self._request) from exc

    async def aclose(self) -> None:
        self._done()


class P2PNetwork:
    def __init__(
        self,
        store: GatewayStore,
        *,
        own_status: Callable[[], dict[str, Any]],
        inflight: Counter[str],
        app: Callable[..., Awaitable[None]],
    ) -> None:
        self._store = store
        self._own_status = own_status
        self._inflight = inflight
        self._app = app
        self._identity: Optional[Identity] = None
        self.members: dict[str, Member] = {}
        self.admin = False
        self.connected = False
        self.error = ""
        self.serving = 0
        self.served_for: Counter[str] = Counter()
        self._invite = ""
        self._ws: Any = None
        self._ice: list[str] = []
        self._task: Optional[asyncio.Task[None]] = None
        self._jobs: set[asyncio.Task[Any]] = set()
        self._out: dict[str, Link] = {}
        self._in: dict[str, Link] = {}
        self._dialing: dict[str, asyncio.Lock] = {}
        self._bad_until: dict[str, float] = {}
        self._replies: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self._news = asyncio.Event()

    # ── life ─────────────────────────────────────────────────────────────
    @property
    def identity(self) -> Identity:
        if self._identity is None:
            saved = self._store.get_p2p_secret()
            self._identity = Identity(saved)
            if not saved:
                self._store.set_p2p_secret(self._identity.secret)
        return self._identity

    def _spawn(self, work: Any) -> None:
        job = asyncio.create_task(work)
        self._jobs.add(job)

        def finished(t: asyncio.Task[Any]) -> None:
            self._jobs.discard(t)
            if not t.cancelled() and t.exception() is not None:
                logger.warning("gateway p2p: %s", type(t.exception()).__name__)

        job.add_done_callback(finished)

    async def start(self) -> None:
        if self._store.get_p2p_settings().enabled and (self._task is None or self._task.done()):
            self.error = ""
            self._task = asyncio.create_task(self._run())

    async def stop(self) -> None:
        task, self._task = self._task, None
        for t in [t for t in (task, *self._jobs) if t is not None]:
            t.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await t
        links = [*self._out.values(), *self._in.values()]
        self._out.clear()
        self._in.clear()
        await asyncio.gather(*(self._drop(link) for link in links))
        self.members, self.connected, self.admin = {}, False, False

    async def _run(self) -> None:
        wait = 2.0
        while True:
            began = time.monotonic()
            try:
                if not await self._session():
                    return
            except ImportError:
                self.error = "Falta la librería de conexión P2P: actualiza las dependencias de OmniLLm."
                return
            except Exception as exc:  # noqa: BLE001 - the network comes and goes
                self.error = f"Sin conexión con el servidor de la red ({type(exc).__name__}). Se reintenta solo."
                logger.info("gateway p2p: %s", self.error)
            finally:
                self.connected = False
                self._news.set()
                for reply in self._replies.values():
                    if not reply.done():
                        reply.set_exception(P2PError("Se ha perdido la conexión con el servidor de la red."))
            wait = 2.0 if time.monotonic() - began > 60 else min(60.0, wait * 2)
            await asyncio.sleep(wait * random.uniform(0.7, 1.3))

    async def _session(self) -> bool:
        """One connection with the server, until it ends. False when insisting is useless."""
        await asyncio.to_thread(importlib.import_module, "aiortc")  # slow the first time
        from backend.gateway.pairing import machine_name  # it imports the nodes, and they this
        from websockets.asyncio.client import connect
        from websockets.exceptions import ConnectionClosed

        settings = self._store.get_p2p_settings()
        parts = urlsplit(settings.server)
        url = f"{'wss' if parts.scheme == 'https' else 'ws'}://{parts.netloc}/ws"
        sharing: Optional[asyncio.Task[None]] = None
        try:
            async with connect(url, max_size=2 * 1024 * 1024, open_timeout=10, close_timeout=2, proxy=None) as ws:
                try:
                    challenge = json.loads(await asyncio.wait_for(ws.recv(), 10))
                    hello = {
                        "key": self.identity.public_text,
                        "sig": self.identity.sign(f"omnillm-p2p/1|entrar|{parts.netloc.lower()}|{challenge['nonce']}".encode()),
                        "name": settings.name or machine_name(),
                    }
                    if self._invite:
                        hello["invite"] = self._invite
                    await ws.send(json.dumps(hello, ensure_ascii=False))
                    welcome = json.loads(await asyncio.wait_for(ws.recv(), 10))
                    if welcome.get("t") != "welcome":
                        raise ValueError("el servidor no responde como una red P2P")
                    self._ws, self._invite, self.error = ws, "", ""
                    self.admin = welcome.get("admin") is True
                    self._ice = [u for u in welcome.get("ice") or [] if isinstance(u, str) and u.startswith("stun:")][:4]
                    self._take_members(welcome.get("members"))
                    self.connected = True
                    self._news.set()
                    sharing = asyncio.create_task(self._tell_status(ws))
                    async for raw in ws:
                        self._message(raw)
                except ConnectionClosed:
                    pass
                finally:
                    self._ws = None
                if ws.close_code in FINAL_CODES and (ws.close_reason or ws.close_code != 4001):
                    self.error = ws.close_reason or "El servidor de la red no te deja entrar."
                    if ws.close_code == 4003:
                        self._store.set_p2p_settings(settings.model_copy(update={"enabled": False}))
                    self.members = {}
                    return False
                raise ConnectionError("conexión cerrada")
        finally:
            if sharing is not None:
                sharing.cancel()

    def _message(self, raw: Any) -> None:
        try:
            data = json.loads(raw)
        except (ValueError, RecursionError):
            return
        if not isinstance(data, dict):
            return
        kind = data.get("t")
        if kind == "members":
            self._take_members(data.get("members"))
        elif kind == "signal":
            self._signal(str(data.get("from") or ""), data.get("data"))
        elif kind == "absent":
            link = self._out.get(str(data.get("id") or ""))
            if link is not None and not link.answer.done():
                link.answer.set_exception(P2PError("Ese equipo ya no está conectado."))
        elif kind == "reply":
            reply = self._replies.pop(str(data.get("ref") or ""), None)
            if reply is not None and not reply.done():
                reply.set_result(data)

    def _take_members(self, raw: Any) -> None:
        members = [m for m in map(Member.read, raw if isinstance(raw, list) else []) if m is not None]
        self.members = {m.id: m for m in members}
        own = self.members.get(self.identity.id)
        self.admin = own.admin if own else self.admin
        for links in (self._out, self._in):  # out of the network: its open connections too
            for gone in [i for i in links if i not in self.members]:
                self._spawn(self._drop(links.pop(gone)))

    # ── what this machine shares ─────────────────────────────────────────
    def _shared(self) -> tuple[dict[str, Any], int]:
        """Its status if it can serve a member now (empty model: nothing to share) and its free places."""
        status = self._own_status()
        limit = self._store.get_p2p_settings().share_slots
        if not status["running"] or status["privacy"] != "privado":  # a cloud model is not this machine's to lend
            return {"model": "", "slots": limit, "active": 0, "version": APP_VERSION}, 0
        free = max(0, min(limit - self.serving, status["slots"] - self._inflight[LOCAL_BACKEND_ID]))
        return {"model": short_model(status["model"]),
                "context": status["context_window"], "slots": limit, "active": limit - free, "version": APP_VERSION}, free

    async def _tell_status(self, ws: Any) -> None:
        told: Optional[dict[str, Any]] = None
        with contextlib.suppress(Exception):
            while True:
                status = self._shared()[0]
                if status != told:
                    await ws.send(json.dumps({"t": "status", **status}, ensure_ascii=False))
                    told = status
                await asyncio.sleep(STATUS_EVERY_S)
                await self._close_idle()

    async def _close_idle(self) -> None:
        now = time.monotonic()
        for peer, link in list(self._out.items()):
            if not link.channels and link.ready.is_set() and now - link.used > IDLE_S:
                self._out.pop(peer, None)
                await self._drop(link)

    # ── connections ──────────────────────────────────────────────────────
    def _connection(self) -> Any:
        from aiortc import RTCConfiguration, RTCIceServer, RTCPeerConnection

        return RTCPeerConnection(RTCConfiguration(iceServers=[RTCIceServer(urls=self._ice)] if self._ice else []))

    async def _drop(self, link: Link) -> None:
        link.dead = True
        if not link.answer.done():
            link.answer.cancel()
        for channel in list(link.channels):
            channel.lost()
        with contextlib.suppress(Exception):
            await asyncio.wait_for(link.pc.close(), 5)

    def _watch(self, link: Link, links: dict[str, Link], peer: str) -> None:
        @link.pc.on("connectionstatechange")
        async def changed() -> None:
            if link.pc.connectionState in ("failed", "closed") and not link.dead:
                if links.get(peer) is link:
                    del links[peer]
                await self._drop(link)

    async def _send_signal(self, to: str, kind: str, session: str, sdp: str) -> None:
        if self._ws is None:
            raise P2PError("Sin conexión con el servidor de la red.")
        own = self.identity
        await self._ws.send(json.dumps({"t": "signal", "to": to, "data": {
            "kind": kind, "session": session, "sdp": sdp, "key": own.public_text,
            "sig": own.sign(signal_text(kind, own.id, to, session, sdp)),
        }}))

    def _signal(self, sender: str, data: Any) -> None:
        member = self.members.get(sender)
        if member is None or sender == self.identity.id:
            return
        try:
            kind, session, sdp = verified_sdp(data, sender, self.identity.id)
        except ValueError:
            logger.warning("gateway p2p: señal no válida de %s", sender[:12])
            return
        if kind == "answer":
            link = self._out.get(sender)
            if link is not None and link.session == session and not link.answer.done():
                link.answer.set_result(sdp)
        elif len(self._in) < MAX_INCOMING or sender in self._in:
            self._spawn(self._accept(sender, session, sdp))

    async def _accept(self, peer: str, session: str, sdp: str) -> None:
        from aiortc import RTCSessionDescription

        link = Link(self._connection(), session)
        old, self._in[peer] = self._in.get(peer), link
        if old is not None:
            await self._drop(old)
        self._watch(link, self._in, peer)

        @link.pc.on("datachannel")
        def arrived(raw: Any) -> None:
            if raw.label != "peticion":
                return
            if len(link.channels) >= MAX_CHANNELS_PER_PEER:
                raw.close()
                return
            channel = Channel(raw)
            link.channels.add(channel)
            self._spawn(self._serve(peer, link, channel))

        try:
            async with asyncio.timeout(CONNECT_TIMEOUT_S):
                await link.pc.setRemoteDescription(RTCSessionDescription(sdp, "offer"))
                await link.pc.setLocalDescription(await link.pc.createAnswer())
                await self._send_signal(peer, "answer", session, link.pc.localDescription.sdp)
                while link.pc.connectionState in ("new", "connecting"):
                    await asyncio.sleep(0.1)
        except BaseException:
            if self._in.get(peer) is link:
                del self._in[peer]
            await self._drop(link)
            raise

    async def _dial(self, peer: str) -> Link:
        from aiortc import RTCSessionDescription

        link = Link(self._connection(), secrets.token_urlsafe(12))
        self._out[peer] = link
        self._watch(link, self._out, peer)
        control = link.pc.createDataChannel("control")
        control.on("open", link.ready.set)
        try:
            async with asyncio.timeout(CONNECT_TIMEOUT_S):
                await link.pc.setLocalDescription(await link.pc.createOffer())
                await self._send_signal(peer, "offer", link.session, link.pc.localDescription.sdp)
                sdp = await link.answer
                await link.pc.setRemoteDescription(RTCSessionDescription(sdp, "answer"))
                await link.ready.wait()
            return link
        except BaseException as exc:
            if self._out.get(peer) is link:
                del self._out[peer]
            await self._drop(link)
            if isinstance(exc, asyncio.CancelledError) and not asyncio.current_task().cancelling():  # type: ignore[union-attr]
                raise P2PError("Ese equipo ha salido de la red.") from exc
            if isinstance(exc, TimeoutError):
                raise P2PError("No se ha podido abrir la conexión directa con ese equipo.") from exc
            raise

    async def open(self, peer: str) -> tuple[Channel, Link]:
        """A channel for one request, connecting first if needed."""
        async with self._dialing.setdefault(peer, asyncio.Lock()):
            if peer not in self.members:
                raise P2PError("Ese equipo ya no está en la red.")
            link = self._out.get(peer)
            if link is None or link.dead or link.pc.connectionState != "connected":
                if link is not None:
                    self._out.pop(peer, None)
                    await self._drop(link)
                link = await self._dial(peer)
        channel = Channel(link.pc.createDataChannel("peticion"))
        link.channels.add(channel)
        link.used = time.monotonic()
        try:
            await asyncio.wait_for(channel.opened.wait(), 10)
            if channel.closed.is_set():
                raise ConnectionError("conexión P2P cerrada")
        except BaseException:
            link.channels.discard(channel)
            channel.close()
            raise
        return channel, link

    def transport_for(self, base_url: str) -> Optional[PeerTransport]:
        host = urlsplit(base_url).hostname or ""
        return PeerTransport(self, host.removesuffix(P2P_HOST_SUFFIX)) if host.endswith(P2P_HOST_SUFFIX) else None

    # ── serving a member ─────────────────────────────────────────────────
    async def _serve(self, peer: str, link: Link, channel: Channel) -> None:
        held = False
        try:
            head = await channel.receive(30)
            path = str(head.get("path") or "") if isinstance(head, dict) else ""
            if path not in SERVED_PATHS or peer not in self.members:
                return await self._refuse(channel, 404, "Eso no se sirve por P2P.")
            # Its place, before reading megabytes.
            status, free = self._shared()
            if not status["model"]:
                return await self._refuse(channel, 503, "Este equipo no comparte ningún modelo ahora.")
            if str(head.get("model") or "").lower() != status["model"].lower():
                return await self._refuse(channel, 409, "Este equipo ya tiene otro modelo.")
            if free < 1:
                return await self._refuse(channel, 429, "Este equipo está ocupado.")
            self.serving += 1
            held = True
            raw = bytearray()
            while isinstance(piece := await channel.receive(30), bytes):
                raw += piece
                if len(raw) > MAX_BODY_BYTES:
                    return await self._refuse(channel, 413, "Petición demasiado grande para P2P.")
            try:
                body = clean_body(json.loads(raw))
            except NotServed as exc:
                return await self._refuse(channel, 400, str(exc))
            except (ValueError, RecursionError):
                return await self._refuse(channel, 400, "Petición no válida.")
            self.served_for[peer] += 1
            await self._call_router(peer, path, body, channel)
            # It closes when it has read everything: closing first could cut the last pieces.
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(channel.closed.wait(), 30)
        except (ConnectionError, TimeoutError):
            pass
        finally:
            if held:
                self.serving -= 1
            link.channels.discard(channel)
            channel.close()

    @staticmethod
    async def _refuse(channel: Channel, status: int, message: str) -> None:
        await channel.send_json({"status": status, "type": "application/json"})
        await channel.send_bytes(json.dumps({"error": {"message": message, "type": "p2p"}}, ensure_ascii=False).encode())
        await channel.send_json({"end": True})
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(channel.closed.wait(), 10)

    async def _call_router(self, peer: str, path: str, body: dict[str, Any], channel: Channel) -> None:
        """This machine's own router, in memory. ``p2p_client`` is the account: no network request can carry it."""
        from backend.gateway.nodes import FORWARDED_HEADER

        name = self.members[peer].name if peer in self.members else ""
        content = json.dumps(body, ensure_ascii=False).encode()
        scope = {
            "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST", "scheme": "http",
            "path": f"/v1/{path}", "raw_path": f"/v1/{path}".encode(), "query_string": b"", "root_path": "",
            "headers": [(b"host", b"127.0.0.1"), (b"content-type", b"application/json"),
                        (b"content-length", str(len(content)).encode()), (FORWARDED_HEADER.encode(), b"1")],
            "client": ("127.0.0.1", 0), "server": ("127.0.0.1", 0),
            "state": {"p2p_client": GatewayClient(id=f"p2p-{peer[:12]}", name=f"P2P · {name or peer[:12]}")},
        }
        sent = False

        async def receive() -> dict[str, Any]:
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": content, "more_body": False}
            await channel.closed.wait()
            return {"type": "http.disconnect"}

        async def send(message: dict[str, Any]) -> None:
            if message["type"] == "http.response.start":
                headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in message.get("headers", [])}
                await channel.send_json({"status": message["status"], "type": headers.get("content-type", "application/json")})
            elif message["type"] == "http.response.body":
                if message.get("body"):
                    await channel.send_bytes(message["body"])
                if not message.get("more_body"):
                    await channel.send_json({"end": True})

        try:
            await self._app(scope, receive, send)
        except (ConnectionError, asyncio.CancelledError):
            raise
        except Exception:  # noqa: BLE001 - the router's own failure: the member only learns that it failed
            logger.exception("gateway p2p: fallo al servir a un miembro")
            await channel.send_json({"error": "fallo"})

    # ── using the others (`nodes.py`) ────────────────────────────────────
    def available(self) -> list[Member]:
        """The other members that share a model and have a free place, the least busy first."""
        if not self.connected:
            return []
        now = time.monotonic()
        load = {m.id: max(m.active, self._inflight[p2p_key(m.id)]) for m in self.members.values()}
        found = [m for m in self.members.values() if m.online and m.model and m.id != self.identity.id
                 and load[m.id] < m.slots and self._bad_until.get(m.id, 0) < now]
        return sorted(found, key=lambda m: (load[m.id] / m.slots, self._inflight[p2p_key(m.id)], m.id not in self._out))

    def failed(self, key: str) -> None:
        """It could not be reached: left alone for a while."""
        for m in self.members.values():
            if p2p_key(m.id) == key:
                self._bad_until[m.id] = time.monotonic() + RETRY_PEER_S

    # ── what the Router page asks ────────────────────────────────────────
    async def configure(self, settings: P2PSettings, invite: str = "") -> None:
        """Save and (re)connect. With ``invite``, it waits to know whether it got in."""
        before = self._store.get_p2p_settings()
        self._store.set_p2p_settings(settings)
        if (settings.enabled, settings.server, settings.name) == (before.enabled, before.server, before.name) and not invite:
            return
        await self.stop()
        self._invite = invite.strip()
        self._news.clear()
        await self.start()
        if not invite:
            return
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self._news.wait(), 25)
        if not self.connected:
            error = self.error or "El servidor de la red no responde."
            await self.stop()
            self._invite = ""
            self._store.set_p2p_settings(before.model_copy(update={"enabled": False}))
            raise P2PError(error)

    async def ask(self, kind: str, **data: Any) -> dict[str, Any]:
        """An order for the server (invite, expel, leave) and its answer."""
        if self._ws is None:
            raise P2PError("Sin conexión con el servidor de la red.")
        ref = secrets.token_hex(8)
        reply: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        self._replies[ref] = reply
        try:
            await self._ws.send(json.dumps({"t": kind, "ref": ref, **data}))
            answer = await asyncio.wait_for(reply, 10)
        except TimeoutError as exc:
            raise P2PError("El servidor de la red no responde.") from exc
        finally:
            self._replies.pop(ref, None)
        if answer.get("error"):
            raise P2PError(str(answer["error"])[:300])
        return answer

    async def leave(self) -> None:
        await self.ask("leave")
        await self.stop()
        self.error = ""
        self._store.set_p2p_settings(self._store.get_p2p_settings().model_copy(update={"enabled": False, "joined": False}))

    def view(self, served: Counter[str]) -> dict[str, Any]:
        settings = self._store.get_p2p_settings()
        shared, free = self._shared()
        now = time.monotonic()
        return {
            "settings": settings.model_dump(),
            "connected": self.connected,
            "error": self.error,
            "admin": self.admin,
            "id": self.identity.id if settings.joined else "",
            "sharing": {"model": shared["model"], "slots": shared["slots"], "serving": self.serving, "free": free},
            "members": [
                {**m.__dict__, "me": m.id == self.identity.id, "direct": m.id in self._out or m.id in self._in,
                 "unreachable": self._bad_until.get(m.id, 0) > now,
                 "used": served[p2p_key(m.id)], "given": self.served_for[m.id]}
                for m in self.members.values()
            ],
        }
