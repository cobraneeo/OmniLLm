"""Pairing: a node is added by accepting it on the other machine, without copying a key by hand.

The machine that wants the other's models asks (``PairingClient``); the other one shows the request on its Router page
and, if its user accepts, makes a key for it and hands it over once (``PairingDesk``). Without that yes anyone on the
network could use the models. The Plataforma has the same desk for its accounts (``plataforma/nodos.py``).

Both screens show the same six digits. They come from a random number of each side and from the certificate the asking
machine sees, and its number is promised (its hash) before it knows the other's: someone in between, with a certificate
of their own, can't make both screens match. Over plain ``http://`` there is no certificate to compare: the key travels
as readable as every request to that router does.
"""
from __future__ import annotations

import hashlib
import re
import secrets
import socket
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional
from urllib.parse import urlsplit

import httpx

from backend.gateway.models import GatewayNode, same_engine_endpoint
from backend.gateway.node_discovery import fetch_certificate, fingerprint
from backend.gateway.nodes import pinned_transport
from backend.gateway.privacy import direct_transport
from backend.gateway.store import GatewayStore

LIFETIME_S = 300.0
MAX_REQUESTS = 8
PLATFORM_PATH = "/platform/nodos"
_HEX = re.compile(r"^[0-9a-f]{64}$")


class PairingError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status, self.message = status, message


def machine_name() -> str:
    return clean_name(socket.gethostname().split(".", 1)[0])


def clean_name(name: Any) -> str:
    """A name from the network, fit to be shown."""
    return re.sub(r"[^\w .-]+", "", name).strip()[:40] if isinstance(name, str) else ""


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9_-]+", "-", name.lower()).strip("-_")[:30] or "equipo"


def commitment(nonce: str) -> str:
    return hashlib.sha256(nonce.encode("ascii")).hexdigest()


def code(asker_nonce: str, desk_nonce: str, certificate: str) -> str:
    """The six digits both screens show. ``certificate``: its fingerprint, "" without TLS."""
    digest = hashlib.sha256("|".join((asker_nonce, desk_nonce, certificate)).encode("ascii")).digest()
    return f"{int.from_bytes(digest[:8], 'big') % 1_000_000:06d}"


@dataclass
class _Request:
    public_id: str
    name: str
    ip: str
    commit: str
    nonce: str
    expires: float
    code: str = ""
    status: str = "new"
    key: str = ""


class PairingDesk:
    """Who asks to use this machine. In memory only: a restart forgets them."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._requests: dict[str, _Request] = {}

    def _clean(self) -> None:
        now = self._clock()
        self._requests = {t: r for t, r in self._requests.items() if r.expires > now}

    def handle(self, body: Any, ip: str, certificate: str = "") -> dict[str, Any]:
        """One step of the asking machine: promise a number, reveal it, or ask whether it was accepted."""
        if not isinstance(body, dict):
            raise PairingError(400, "Petición no válida.")
        with self._lock:
            self._clean()
            if "commit" in body:
                if not isinstance(body["commit"], str) or not _HEX.match(body["commit"]):
                    raise PairingError(400, "Petición no válida.")
                # One per machine: asking again replaces what it had asked.
                self._requests = {t: r for t, r in self._requests.items() if r.ip != ip}
                if len(self._requests) >= MAX_REQUESTS:
                    raise PairingError(429, "Hay demasiadas peticiones pendientes en ese equipo.")
                token = secrets.token_urlsafe(32)
                request = _Request(secrets.token_hex(8), clean_name(body.get("name")) or "Otro equipo", ip,
                                   body["commit"], secrets.token_hex(32), self._clock() + LIFETIME_S)
                self._requests[token] = request
                return {"id": token, "nonce": request.nonce, "name": machine_name()}
            found = self._requests.get(body["id"]) if isinstance(body.get("id"), str) else None
            if found is None:
                raise PairingError(404, "Esa petición ya no existe o ha caducado.")
            if found.status == "new":
                nonce = body.get("nonce")
                if not isinstance(nonce, str) or not _HEX.match(nonce) or commitment(nonce) != found.commit:
                    del self._requests[body["id"]]
                    raise PairingError(400, "Petición no válida.")
                found.code, found.status = code(nonce, found.nonce, certificate), "pending"
            if found.status in ("accepted", "rejected"):
                del self._requests[body["id"]]  # told once
                return {"status": found.status, **({"api_key": found.key} if found.key else {})}
            return {"status": "pending"}

    def pending(self) -> list[dict[str, str]]:
        with self._lock:
            self._clean()
            return [{"id": r.public_id, "name": r.name, "ip": r.ip, "code": r.code}
                    for r in self._requests.values() if r.status == "pending"]

    def decide(self, public_id: str, make_key: Optional[Callable[[str], str]]) -> None:
        """Accept (``make_key`` gets the machine's name and returns its key) or, with None, reject."""
        with self._lock:
            self._clean()
            found = next((r for r in self._requests.values() if r.public_id == public_id and r.status == "pending"), None)
            if found is None:
                raise PairingError(404, "Esa petición ya no existe o ha caducado.")
            if make_key is not None:
                found.key = make_key(found.name)
            found.status = "rejected" if make_key is None else "accepted"


@dataclass
class _Asked:
    base_url: str
    url: str
    token: str
    name: str
    ca_pem: str
    expires: float


class PairingClient:
    """Asks other machines for a key and, when one accepts, saves it as a node."""

    def __init__(self, store: GatewayStore, *, transport: Optional[httpx.AsyncBaseTransport] = None) -> None:
        self._store = store
        self._transport = transport
        self._asked: dict[str, _Asked] = {}

    async def _post(self, url: str, ca_pem: str, body: dict[str, Any]) -> dict[str, Any]:
        try:
            async with httpx.AsyncClient(
                timeout=5.0, follow_redirects=False,
                transport=self._transport or pinned_transport(ca_pem) or direct_transport(url),
            ) as http:
                r = await http.post(url, json=body)
            data = r.json()
        except httpx.HTTPError as exc:
            raise PairingError(502, "No se puede conectar con ese equipo.") from exc
        except ValueError as exc:
            raise PairingError(502, "Ese equipo no responde como un OmniLLm.") from exc
        if r.status_code == 200 and isinstance(data, dict):
            return data
        if r.status_code in (401, 403, 405) or (r.status_code == 404 and "commit" in body):
            raise PairingError(409, "Ese equipo tiene una versión anterior, que no sabe emparejarse: actualízalo o añádelo con una clave.")
        said = data.get("error") if isinstance(data, dict) else ""
        said = said.get("message") if isinstance(said, dict) else said
        raise PairingError(r.status_code if r.status_code in (404, 409, 429) else 502,
                           str(said)[:200] if said else f"Ese equipo respondió {r.status_code}.")

    async def ask(self, base_url: str) -> dict[str, str]:
        """Starts: the code to compare. The caller has checked that ``base_url`` is a private address."""
        base_url = GatewayNode(id="x", base_url=base_url).base_url
        parts = urlsplit(base_url)
        ca_pem = ""
        url = f"{base_url}/omnillm/pair"
        if parts.scheme == "https":
            ca_pem = await fetch_certificate(parts.hostname or "", parts.port or 443)
            if not ca_pem:
                raise PairingError(502, "En esa dirección no responde una Plataforma con su certificado.")
            url = f"https://{parts.netloc}{PLATFORM_PATH}"
        nonce = secrets.token_hex(32)
        first = await self._post(url, ca_pem, {"commit": commitment(nonce), "name": machine_name()})
        token, other = first.get("id"), first.get("nonce")
        if not isinstance(token, str) or not isinstance(other, str) or not _HEX.match(other):
            raise PairingError(502, "Ese equipo no responde como un OmniLLm.")
        await self._post(url, ca_pem, {"id": token, "nonce": nonce})
        now = time.monotonic()
        self._asked = {k: a for k, a in self._asked.items() if a.expires > now and a.base_url != base_url}
        pair_id = secrets.token_hex(8)
        name = clean_name(first.get("name")) or parts.hostname or ""
        self._asked[pair_id] = _Asked(base_url, url, token, name, ca_pem, now + LIFETIME_S)
        return {"id": pair_id, "name": name, "code": code(nonce, other, fingerprint(ca_pem) if ca_pem else "")}

    async def check(self, pair_id: str) -> dict[str, str]:
        """``pending``, ``rejected`` or, with the node saved, ``accepted``."""
        asked = self._asked.get(pair_id)
        if asked is None or asked.expires <= time.monotonic():
            self._asked.pop(pair_id, None)
            raise PairingError(404, "La petición ha caducado: vuelve a pedirlo.")
        data = await self._post(asked.url, asked.ca_pem, {"id": asked.token})
        status = data.get("status")
        if status == "pending":
            return {"status": "pending"}
        self._asked.pop(pair_id, None)
        key = data.get("api_key")
        if status != "accepted" or not isinstance(key, str) or not key:
            return {"status": "rejected"}
        nodes = self._store.list_nodes()
        known = next((n for n in nodes if same_engine_endpoint(n.base_url, asked.base_url)), None)
        if known is not None:
            node = known.model_copy(update={"api_key": key, "ca_pem": asked.ca_pem, "base_url": asked.base_url, "enabled": True})
        else:
            used, base = {n.id for n in nodes} | {"local"}, slug(asked.name)
            node_id = next(i for i in (base, *(f"{base}-{n}" for n in range(2, 1000))) if i not in used)
            node = GatewayNode(id=node_id, name=asked.name, base_url=asked.base_url, api_key=key, ca_pem=asked.ca_pem)
        self._store.upsert_node(node)
        return {"status": "accepted", "node": node.id}
