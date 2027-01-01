"""Nodes: other OmniLLm routers of the local network that share the work of this one.

The client keeps asking this router for ``omnillm`` and never learns which machine answered. A node is another
OmniLLm's router (``http://192.168.1.20:7870/v1``, one of its ``omk_`` keys) or a Plataforma's gateway
(``https://192.168.1.20:7443/v1``, an account's ``plk_`` key, its self-signed certificate pinned).

* **What is shared:** ``omnillm`` (whatever each node runs) and the plain name of a model (only the nodes that run
  that one). ``local/<model>``, backends and composite routes stay where they say.
* **Who gets it:** ``equilibrado`` = the least busy for its places; ``primario`` = the primary one while it has a free
  place, then the next. A node's occupation is what it reports (its own users included) plus what was sent since.
* **Conversations stay:** the engine of a node keeps the prompt it has read, and reading a long one again costs more
  than what sharing saves: when balancing, the next turn goes back to the same node if it has a free place.
* **No loops:** what is sent to a node carries ``X-OmniLLm-Reenviada``, and a router serves that on its own engine.
* **NDA:** nodes live on private addresses, and a confidential request only goes to one whose model is private too.
"""
from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import re
import socket
import ssl
import time
import uuid
from collections import Counter, OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Optional
from urllib.parse import quote

import httpx

from backend.gateway.models import (
    ACTIVE_MODEL_ALIASES,
    LOCAL_BACKEND_ID,
    NODE_PREFIX,
    ActiveEngine,
    ApiFormat,
    GatewayNode,
    ModelEntry,
    NodeSettings,
    RouteError,
    RouteTarget,
)
from backend.gateway.p2p import MODEL_HEADER, P2P_HOST_SUFFIX, P2P_PREFIX, P2PNetwork, p2p_key
from backend.gateway.p2p_guard import SERVED_PATHS, NotServed, clean_body
from backend.gateway.privacy import direct_transport
from backend.gateway.routing import effective_privacy, resolve_route
from backend.gateway.store import GatewayStore
from backend.gateway.translate import estimate_input_tokens
from backend.version import APP_VERSION

logger = logging.getLogger("omnillm.gateway")

#: Marks a request another OmniLLm already shared out: it is served here, never sent on.
FORWARDED_HEADER = "x-omnillm-reenviada"
NODE_FAILED_ROLE = "nodo:fallido"
POLL_S = 3.0
POLL_TIMEOUT = httpx.Timeout(3.0)
MAX_CONVERSATIONS = 1000
#: Members of the P2P network tried for one request.
MAX_P2P_TRIES = 3


@dataclass
class NodeStatus:
    """What a node said the last time it was asked."""

    online: bool = False
    error: str = ""
    model: str = ""
    served_model: str = ""
    context_window: Optional[int] = None
    privacy: str = "publico"
    active: int = 0
    slots: int = 1
    version: str = ""
    latency_ms: float = 0.0
    checked_at: float = 0.0
    #: Requests of ours it was serving when it answered: they are in ``active`` too.
    ours: int = 0
    #: An OmniLLm from before the nodes: its model is known, its occupation is not.
    legacy: bool = False


@dataclass
class _Member:
    target: RouteTarget
    load: int
    slots: int
    order: int

    @property
    def free(self) -> bool:
        return self.load < self.slots

    @property
    def ratio(self) -> float:
        return self.load / self.slots


def node_key(node_id: str) -> str:
    """The ``backend_id`` of a node in headers, activity and ledger (a saved backend's id can't have ``:``)."""
    return f"{NODE_PREFIX}{node_id}"


def model_key(name: str) -> str:
    """A model's name without what changes between machines: folder, extension and case."""
    return re.sub(r"\.(gguf|strata|basalt)$", "", re.split(r"[\\/]", (name or "").strip())[-1].lower())


def same_model(a: tuple[str, str], b: tuple[str, str]) -> bool:
    """Whether two ``(model, served_model)`` pairs name the same one."""
    return bool({model_key(n) for n in a if n} & {model_key(n) for n in b if n})


def pinned_transport(ca_pem: str) -> Optional[httpx.AsyncHTTPTransport]:
    """For a node with a pinned certificate: trusts that one only, without a proxy. None if it has none."""
    if not ca_pem:
        return None
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.load_verify_locations(cadata=ca_pem)
    return httpx.AsyncHTTPTransport(verify=context)


def conversation_key(client_id: str, body: dict[str, Any]) -> str:
    """The same for every turn of a conversation: its client and how it begins (system and first user message)."""
    messages = body.get("messages")
    if not isinstance(messages, list):
        return ""
    start: list[Any] = [client_id, body.get("system")]
    for m in messages:
        if isinstance(m, dict):
            start.append(m.get("content"))
            if m.get("role") == "user":
                break
    return hashlib.sha256(json.dumps(start, ensure_ascii=False, default=str).encode("utf-8", "replace")).hexdigest()


class Lease:
    """A request's place in the node that serves it, moved if it ends up in another one."""

    def __init__(self, inflight: Counter[str]) -> None:
        self._inflight = inflight
        self._key = ""

    def move(self, key: str) -> None:
        if key == self._key:
            return
        if self._key:
            self._inflight[self._key] -= 1
        if key:
            self._inflight[key] += 1
        self._key = key

    def release(self) -> None:
        self.move("")


class NodePool:
    def __init__(
        self,
        store: GatewayStore,
        active_engine: Callable[[], Optional[ActiveEngine]],
        *,
        transport: Optional[httpx.AsyncBaseTransport] = None,
    ) -> None:
        self._store = store
        self._active_engine = active_engine
        self._transport = transport
        #: The P2P network, set by the router that has one.
        self.p2p: Optional[P2PNetwork] = None
        #: Tells this router from another one: a node that answers with it is this same machine.
        self.instance = uuid.uuid4().hex
        self.inflight: Counter[str] = Counter()
        self.served: Counter[str] = Counter()
        self._status: dict[str, NodeStatus] = {}
        self._homes: OrderedDict[str, str] = OrderedDict()
        self._task: Optional[asyncio.Task[None]] = None

    # ── occupation ───────────────────────────────────────────────────────
    def lease(self) -> Lease:
        return Lease(self.inflight)

    @contextlib.contextmanager
    def using(self, key: str) -> Iterator[None]:
        lease = self.lease()
        lease.move(key)
        try:
            yield
        finally:
            lease.release()

    def local_slots(self, engine: Optional[ActiveEngine]) -> int:
        return self._store.get_node_settings().local_slots or (engine.parallel if engine else None) or 1

    def _load(self, key: str, status: Optional[NodeStatus] = None) -> int:
        others = max(0, status.active - status.ours) if status else 0
        return self.inflight[key] + others

    def own_status(self) -> dict[str, Any]:
        """What this machine tells another OmniLLm that has it as a node (``GET /v1/omnillm/node``)."""
        engine = self._active_engine()
        return {
            "object": "omnillm.node",
            "instance": self.instance,
            "name": socket.gethostname(),
            "version": APP_VERSION,
            "running": engine is not None,
            "model": engine.model if engine else "",
            "served_model": engine.served_model if engine else "",
            "context_window": engine.context_window if engine else None,
            "privacy": effective_privacy("privado", engine.base_url, engine.model) if engine else "publico",
            "active": self.inflight[LOCAL_BACKEND_ID],
            "slots": self.local_slots(engine),
        }

    # ── asking the nodes ─────────────────────────────────────────────────
    async def start(self) -> None:
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._poll())

    async def stop(self) -> None:
        task, self._task = self._task, None
        if task is not None:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    async def _poll(self) -> None:
        while True:
            try:
                await self.refresh()
            except Exception:  # noqa: BLE001 - asking again in a moment is the cure
                logger.exception("gateway nodos: fallo al consultar los nodos")
            await asyncio.sleep(POLL_S)

    async def refresh(self) -> None:
        nodes = [n for n in self._store.list_nodes() if n.enabled]
        for gone in set(self._status) - {n.id for n in nodes}:
            self._status.pop(gone, None)
        await asyncio.gather(*(self._ask(n) for n in nodes))

    async def _ensure_known(self) -> None:
        """Without the poll (the router just started, tests) the answer could be missing or old: ask now."""
        polling = self._task is not None and not self._task.done()
        now = time.time()
        for n in self._store.list_nodes():
            known = self._status.get(n.id)
            if n.enabled and (known is None or (not polling and now - known.checked_at > POLL_S)):
                await self.refresh()
                return

    async def _ask(self, node: GatewayNode) -> None:
        was = self._status.get(node.id)
        status = await self.probe(node)
        if was is None or was.online != status.online:
            logger.info("gateway nodos: %s %s", node.id, "conectado" if status.online else f"no disponible ({status.error})")
        self._status[node.id] = status

    def forget(self, node_id: str) -> None:
        """Its settings changed: what it said before no longer counts."""
        self._status.pop(node_id, None)

    async def probe(self, node: GatewayNode) -> NodeStatus:
        status = NodeStatus(checked_at=time.time())
        t0 = time.perf_counter()
        headers = {"Authorization": f"Bearer {node.api_key}"} if node.api_key else {}
        try:
            async with httpx.AsyncClient(
                timeout=POLL_TIMEOUT, follow_redirects=False,
                transport=self._transport or pinned_transport(node.ca_pem) or direct_transport(node.base_url),
            ) as http:
                r = await http.get(f"{node.base_url}/omnillm/node", headers=headers)
                if r.status_code == 404:
                    status.legacy = True
                    r = await http.get(f"{node.base_url}/models", headers=headers)
            status.ours = self.inflight[node_key(node.id)]
            if r.status_code in (401, 403):
                status.error = "No acepta la clave guardada."
                return status
            if r.status_code != 200:
                status.error = f"Respondió {r.status_code}."
                return status
            data = r.json()
            if not isinstance(data, dict):
                raise ValueError("no es un objeto")
            if status.legacy:
                self._read_models(status, data)
            elif data.get("object") != "omnillm.node":
                status.error = "En esa dirección no responde un OmniLLm."
                return status
            elif data.get("instance") == self.instance:
                status.error = "Es este mismo equipo."
                return status
            else:
                running = bool(data.get("running"))
                window = data.get("context_window")
                status.model = str(data.get("model") or "") if running else ""
                status.served_model = str(data.get("served_model") or "") if running else ""
                status.context_window = window if isinstance(window, int) and window > 0 else None
                status.privacy = "privado" if data.get("privacy") == "privado" else "publico"
                status.active = max(0, int(data.get("active") or 0))
                status.slots = max(1, int(data.get("slots") or 1))
                status.version = str(data.get("version") or "")[:40]
        except ssl.SSLError:
            status.error = "Su certificado no vale."
            return status
        except httpx.HTTPError as exc:
            status.error = ("Su certificado no es el guardado: vuelve a añadir el nodo." if "CERTIFICATE_VERIFY_FAILED" in str(exc)
                            else f"No se puede conectar ({type(exc).__name__}).")
            return status
        except (ValueError, TypeError):
            status.error = "Su respuesta no es la de un OmniLLm."
            return status
        status.latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        status.online = True
        return status

    @staticmethod
    def _read_models(status: NodeStatus, data: dict[str, Any]) -> None:
        for entry in data.get("data") or []:
            if isinstance(entry, dict) and entry.get("id") == "omnillm":
                info = entry.get("omnillm") if isinstance(entry.get("omnillm"), dict) else {}
                status.model = str(info.get("alias_of") or "").removeprefix(f"{LOCAL_BACKEND_ID}/")
                status.privacy = "privado" if info.get("privacy") == "privado" else "publico"

    def failed(self, key: str) -> None:
        """It could not be reached: out until it answers the next time it is asked."""
        if key.startswith(P2P_PREFIX) and self.p2p is not None:
            self.p2p.failed(key)
            return
        status = self._status.get(key.removeprefix(NODE_PREFIX)) if key.startswith(NODE_PREFIX) else None
        if status is not None:
            status.online, status.error = False, "Dejó de responder."

    # ── choosing ─────────────────────────────────────────────────────────
    def _node_target(self, node: GatewayNode, status: NodeStatus, public_model: str, alias: bool, inbound: ApiFormat) -> RouteTarget:
        private = effective_privacy("privado", node.base_url, status.model) == "privado" and status.privacy == "privado"
        return RouteTarget(
            backend_id=node_key(node.id),
            backend_name=node.name or node.id,
            base_url=node.base_url,
            api_format=inbound,  # the other router speaks both and translates for its own engine
            api_key=node.api_key,
            extra_headers={FORWARDED_HEADER: "1"},
            privacy="privado" if private else "publico",
            upstream_model="omnillm" if alias else f"{LOCAL_BACKEND_ID}/{status.model}",
            public_model=public_model,
            context_window=status.context_window,
            ca_pem=node.ca_pem,
        )

    def _members(
        self, requested: str, settings: NodeSettings, *, confidential: bool, engine: Optional[ActiveEngine], inbound: ApiFormat
    ) -> list[_Member]:
        alias = requested.lower() in ACTIVE_MODEL_ALIASES
        wanted = (requested, "")
        own = (engine.model, engine.served_model) if engine else None
        if alias and settings.same_model and own:
            wanted = own
        found: list[_Member] = []
        if engine is not None and own is not None and (alias or same_model(wanted, own)):
            # Another spelling of the running model (its file name on another node) is the running model too.
            name = requested if alias or requested in own else "omnillm"
            try:
                target = resolve_route(name, confidential=confidential, backends=[], engine=engine)
                found.append(_Member(target.model_copy(update={"public_model": requested or "omnillm"}),
                                     self._load(LOCAL_BACKEND_ID), self.local_slots(engine),
                                     0 if settings.primary == LOCAL_BACKEND_ID else 1))
            except RouteError:
                pass  # its model runs in Ollama's cloud and the request is confidential
        for i, node in enumerate(n for n in self._store.list_nodes() if n.enabled):
            status = self._status.get(node.id)
            if status is None or not status.online or not status.model:
                continue
            strict = not alias or (settings.same_model and own is not None)
            if strict and not same_model(wanted, (status.model, status.served_model)):
                continue
            target = self._node_target(node, status, requested or "omnillm", alias, inbound)
            if confidential and target.privacy != "privado":
                continue
            found.append(_Member(target, self._load(target.backend_id, status), node.slots or status.slots,
                                 0 if settings.primary == node.id else 2 + i))
        return found

    async def plan(
        self,
        model: str,
        *,
        confidential: bool,
        engine: Optional[ActiveEngine],
        inbound: ApiFormat,
        body: dict[str, Any],
        client_id: str,
        path: str = "chat/completions",
    ) -> list[RouteTarget]:
        """Who should serve this request, the best first and the rest in case it fails. Empty: nothing to share, the
        usual rules decide."""
        settings = self._store.get_node_settings()
        requested = (model or "").strip()
        if "/" in requested:
            return []
        members: list[_Member] = []
        if settings.enabled and any(n.enabled for n in self._store.list_nodes()):
            await self._ensure_known()
            members = self._members(requested, settings, confidential=confidential, engine=engine, inbound=inbound)
        if not any(m.free for m in members):
            far = self._p2p_targets(requested, confidential=confidential, engine=engine, inbound=inbound, body=body, path=path)
            if far:
                return self._with_p2p(far, members, requested, confidential=confidential, engine=engine)
        if not any(m.target.backend_id != LOCAL_BACKEND_ID for m in members):
            return []
        needed = estimate_input_tokens(body)
        fits = [m for m in members if not m.target.context_window or needed <= m.target.context_window]
        members = fits or members
        if settings.mode == "primario":
            members.sort(key=lambda m: (0, 0.0, m.order) if m.free else (1, m.ratio, m.order))
        else:
            members.sort(key=lambda m: (m.ratio, m.order))
            home = self._homes.get(conversation_key(client_id, body))
            members.sort(key=lambda m: 0 if m.free and m.target.backend_id == home else 1)  # stable: the rest as they were
        return [m.target for m in members]

    def _p2p_targets(
        self, requested: str, *, confidential: bool, engine: Optional[ActiveEngine], inbound: ApiFormat,
        body: dict[str, Any], path: str,
    ) -> list[RouteTarget]:
        """Members of the P2P network that can take this request now."""
        if self.p2p is None or confidential or path not in SERVED_PATHS:
            return []
        members = self.p2p.available()
        if not members:
            return []
        try:
            clean_body(body)
        except NotServed:
            return []
        alias = requested.lower() in ACTIVE_MODEL_ALIASES
        own = (engine.model, engine.served_model) if engine else None
        if not alias:
            # A name one of this router's own backends answers to is never taken by a member that says it has it.
            with contextlib.suppress(RouteError):
                resolve_route(requested, confidential=False, backends=self._store.list_backends(), engine=None)
                return []
            members = [m for m in members if same_model((requested, ""), (m.model, ""))]
        elif own and self._store.get_p2p_settings().same_model:
            members = [m for m in members if same_model(own, (m.model, ""))]
        needed = estimate_input_tokens(body)
        return [
            RouteTarget(
                backend_id=p2p_key(m.id), backend_name=f"P2P · {m.name or m.id[:12]}",
                base_url=f"http://{m.id}{P2P_HOST_SUFFIX}/v1", api_format=inbound,
                extra_headers={MODEL_HEADER: quote(m.model)}, privacy="publico", upstream_model="omnillm",
                public_model=requested or "omnillm", context_window=m.context,
            )
            for m in members if not m.context or needed <= m.context
        ][:MAX_P2P_TRIES]

    def _with_p2p(
        self, far: list[RouteTarget], own: list[_Member], requested: str, *, confidential: bool, engine: Optional[ActiveEngine]
    ) -> list[RouteTarget]:
        """The network, unless this machine is free; and this machine and its nodes, full, in case the network fails."""
        if own:
            return [*far, *(m.target for m in sorted(own, key=lambda m: (m.ratio, m.order)))]
        try:
            local = resolve_route(requested, confidential=confidential, backends=[], engine=engine)
        except RouteError:
            return far
        if self._load(LOCAL_BACKEND_ID) < self.local_slots(engine):
            return []
        return [*far, local]

    def p2p_models(self) -> list[ModelEntry]:
        """What the network offers now, for ``GET /v1/models``: by its name, if nothing here has it."""
        found = {model_key(m.model): m for m in reversed(self.p2p.available())} if self.p2p is not None else {}
        return [ModelEntry(id=m.model, backend_id=p2p_key(m.id), privacy="publico", upstream_model=m.model, owned_by="p2p")
                for m in found.values()]

    def answered(self, key: str, client_id: str, body: dict[str, Any]) -> None:
        """``key`` has begun to answer: it counts, and the conversation now lives there."""
        self.served[key] += 1
        conversation = conversation_key(client_id, body)
        if conversation:
            self._homes[conversation] = key
            self._homes.move_to_end(conversation)
            while len(self._homes) > MAX_CONVERSATIONS:
                self._homes.popitem(last=False)

    async def model_entry(self, *, confidential: bool) -> Optional[ModelEntry]:
        """``omnillm`` for ``GET /v1/models`` when this machine runs no engine but a node does."""
        settings = self._store.get_node_settings()
        if not settings.enabled or not any(n.enabled for n in self._store.list_nodes()):
            return None
        await self._ensure_known()
        members = self._members("omnillm", settings, confidential=confidential, engine=None, inbound="openai")
        if not members:
            return None
        private = all(m.target.privacy == "privado" for m in members)
        return ModelEntry(id="omnillm", backend_id=members[0].target.backend_id,
                          privacy="privado" if private else "publico", upstream_model="omnillm")

    # ── what the Router page shows ───────────────────────────────────────
    async def view(self) -> dict[str, Any]:
        await self._ensure_known()
        settings = self._store.get_node_settings()
        engine = self._active_engine()
        own = (engine.model, engine.served_model) if engine else None
        nodes: list[dict[str, Any]] = []
        for node in self._store.list_nodes(mask=True):
            status = self._status.get(node.id) or NodeStatus(error="Desactivado." if not node.enabled else "Sin consultar.")
            key = node_key(node.id)
            nodes.append({
                **node.model_dump(exclude={"ca_pem"}),
                "pinned": bool(node.ca_pem),
                "online": status.online,
                "error": status.error,
                "model": status.model,
                "different_model": bool(own and status.model and not same_model(own, (status.model, status.served_model))),
                "context_window": status.context_window,
                "version": status.version,
                "legacy": status.legacy,
                "latency_ms": status.latency_ms,
                "active": self._load(key, status) if status.online else self.inflight[key],
                "total_slots": node.slots or status.slots,
                "served": self.served[key],
            })
        return {
            "settings": settings.model_dump(),
            "local": {
                "running": engine is not None,
                "model": engine.model if engine else "",
                "active": self.inflight[LOCAL_BACKEND_ID],
                "total_slots": self.local_slots(engine),
                "served": self.served[LOCAL_BACKEND_ID],
            },
            "nodes": nodes,
        }
