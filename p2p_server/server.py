"""The list of a P2P network of OmniLLm: who is in it, who is connected and which model each one shares.

It only keeps that list and introduces two members to each other (the signed WebRTC offer and its answer). Requests,
answers and keys never pass through here: they go encrypted from one machine to the other.

* **Identity:** each OmniLLm has an Ed25519 key; its id comes out of the public one, so nobody can take another's.
* **Invitation:** one use, seven days. Only its hash is stored. Administrators create them and expel members.

    python server.py invitar [--admin]      # the first one, for who will manage the network
    python server.py miembros
    python server.py expulsar <id>
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import contextlib
import hashlib
import json
import logging
import os
import secrets
import sqlite3
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from fastapi import FastAPI, WebSocket, WebSocketDisconnect

logger = logging.getLogger("omnillm.p2p")

INVITE_DAYS = 7
MAX_MEMBERS = 500
MAX_PENDING_INVITES = 50
MAX_MESSAGE = 64 * 1024
HELLO_TIMEOUT_S = 10.0
MAX_STRANGERS_PER_IP = 10
#: Messages a member may send: this many at once, and this many more each second.
BURST, PER_SECOND = 60, 10
BROADCAST_EVERY_S = 1.0


class Refused(Exception):
    """What the other side is told before closing."""


def member_id(public_key: bytes) -> str:
    return base64.b32encode(hashlib.sha256(public_key).digest()[:15]).decode().lower()


def hello_text(host: str, nonce: str) -> bytes:
    """What a member signs to come in. It names the server: a signature for one is worthless in another."""
    return f"omnillm-p2p/1|entrar|{host.lower()}|{nonce}".encode()


def clean(value: Any, limit: int) -> str:
    return "".join(c for c in str(value or "") if c.isprintable())[:limit].strip()


def whole(value: Any, low: int, high: int) -> Optional[int]:
    return min(high, max(low, value)) if isinstance(value, int) and not isinstance(value, bool) else None


class Registry:
    """Members and invitations, on disk."""

    def __init__(self, path: Path | str) -> None:
        self.db = sqlite3.connect(str(path), isolation_level=None, check_same_thread=False, timeout=5)
        self.db.executescript(
            "CREATE TABLE IF NOT EXISTS members(id TEXT PRIMARY KEY, name TEXT NOT NULL, admin INTEGER NOT NULL, joined REAL NOT NULL);"
            "CREATE TABLE IF NOT EXISTS invites(hash TEXT PRIMARY KEY, admin INTEGER NOT NULL, expires REAL NOT NULL);"
        )

    def members(self) -> list[dict[str, Any]]:
        return [{"id": i, "name": n, "admin": bool(a)}
                for i, n, a in self.db.execute("SELECT id, name, admin FROM members ORDER BY joined")]

    def get(self, mid: str) -> Optional[dict[str, Any]]:
        return next((m for m in self.members() if m["id"] == mid), None)

    def rename(self, mid: str, name: str) -> None:
        self.db.execute("UPDATE members SET name=? WHERE id=?", (name, mid))

    def expel(self, mid: str) -> bool:
        return self.db.execute("DELETE FROM members WHERE id=?", (mid,)).rowcount > 0

    def invite(self, admin: bool = False) -> str:
        now = time.time()
        self.db.execute("DELETE FROM invites WHERE expires<?", (now,))
        if self.db.execute("SELECT COUNT(*) FROM invites").fetchone()[0] >= MAX_PENDING_INVITES:
            raise Refused("Hay demasiadas invitaciones sin usar: espera a que caduquen.")
        code = secrets.token_urlsafe(18)
        self.db.execute("INSERT INTO invites VALUES(?,?,?)", (self._hash(code), int(admin), now + INVITE_DAYS * 86400))
        return code

    @staticmethod
    def _hash(code: str) -> str:
        return hashlib.sha256(code.strip().encode("utf-8", "replace")).hexdigest()

    def join(self, mid: str, name: str, code: str) -> dict[str, Any]:
        if len(self.members()) >= MAX_MEMBERS:
            raise Refused("La red está llena.")
        row = self.db.execute("DELETE FROM invites WHERE hash=? AND expires>=? RETURNING admin",
                              (self._hash(code), time.time())).fetchone()
        if row is None:
            raise Refused("La invitación no vale: ya se usó o ha caducado. Pide otra.")
        self.db.execute("INSERT INTO members VALUES(?,?,?,?)", (mid, name, row[0], time.time()))
        return {"id": mid, "name": name, "admin": bool(row[0])}


@dataclass
class Online:
    socket: WebSocket
    status: dict[str, Any] = field(default_factory=dict)
    allowance: float = BURST
    last: float = field(default_factory=time.monotonic)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    def spend(self) -> bool:
        now = time.monotonic()
        self.allowance = min(BURST, self.allowance + (now - self.last) * PER_SECOND) - 1
        self.last = now
        return self.allowance >= 0

    async def send(self, message: dict[str, Any]) -> None:
        """A member that doesn't read must not hold the rest."""
        with contextlib.suppress(Exception):
            async with asyncio.timeout(5):
                async with self.lock:
                    await self.socket.send_text(json.dumps(message, ensure_ascii=False))


def read_status(data: dict[str, Any]) -> dict[str, Any]:
    slots = whole(data.get("slots"), 1, 256) or 1
    return {
        "model": clean(data.get("model"), 200),
        "context": whole(data.get("context"), 1, 100_000_000),
        "slots": slots,
        "active": whole(data.get("active"), 0, 10_000) or 0,
        "version": clean(data.get("version"), 40),
    }


def create_app(registry: Registry, host: str = "", ice: Optional[list[str]] = None) -> FastAPI:
    app = FastAPI(title="OmniLLm P2P", docs_url=None, redoc_url=None, openapi_url=None)
    online: dict[str, Online] = {}
    strangers: Counter[str] = Counter()
    changed = asyncio.Event()
    tasks: set[asyncio.Task[None]] = set()
    ice_servers = ice if ice is not None else []

    def listing() -> list[dict[str, Any]]:
        return [{**m, "online": m["id"] in online, **(online[m["id"]].status if m["id"] in online else {})}
                for m in registry.members()]

    async def broadcaster() -> None:
        while True:
            await changed.wait()
            changed.clear()
            try:
                message = {"t": "members", "members": listing()}
                known = {m["id"] for m in message["members"]}
                for mid in [m for m in online if m not in known]:  # expelled, maybe from the command line
                    with contextlib.suppress(Exception):
                        await online[mid].socket.close(4003, "Ya no estás en esta red.")
                await asyncio.gather(*(o.send(message) for o in list(online.values())))
            except Exception:  # noqa: BLE001 - one failed round must not end the list
                logger.exception("p2p: fallo al repartir la lista")
            await asyncio.sleep(BROADCAST_EVERY_S)

    async def sweeper() -> None:
        """The command line works on the same file: what it changes reaches the members in a moment."""
        before = registry.members()
        while True:
            await asyncio.sleep(5)
            now = registry.members()
            if now != before:
                before = now
                changed.set()

    def ensure_tasks() -> None:
        if not tasks:
            tasks.update((asyncio.create_task(broadcaster()), asyncio.create_task(sweeper())))

    @app.get("/")
    async def root() -> dict[str, str]:
        return {"service": "omnillm-p2p"}

    async def come_in(ws: WebSocket) -> dict[str, Any]:
        nonce = secrets.token_urlsafe(24)
        await ws.send_text(json.dumps({"t": "challenge", "nonce": nonce}))
        async with asyncio.timeout(HELLO_TIMEOUT_S):
            raw = await ws.receive_text()
        if len(raw) > 4096:
            raise Refused("Saludo demasiado grande.")
        try:
            hello = json.loads(raw)
            key = base64.b64decode(str(hello["key"]), validate=True)
            signature = base64.b64decode(str(hello["sig"]), validate=True)
            Ed25519PublicKey.from_public_bytes(key).verify(
                signature, hello_text(host or ws.headers.get("host", ""), nonce))
        except (ValueError, KeyError, TypeError, AttributeError, RecursionError, InvalidSignature) as exc:
            raise Refused("Identidad no válida.") from exc
        mid, name = member_id(key), clean(hello.get("name"), 60)
        member = registry.get(mid)
        if member is None:
            if not hello.get("invite"):
                raise Refused("No estás en esta red: hace falta una invitación.")
            member = registry.join(mid, name or mid[:8], str(hello["invite"]))
            logger.info("p2p: entra %s", mid)
        elif name and name != member["name"]:
            registry.rename(mid, name)
            member["name"] = name
        return member

    async def handle(mid: str, me: Online, data: dict[str, Any]) -> None:
        kind = data.get("t")
        if kind == "status":
            status = read_status(data)
            if status != me.status:
                me.status = status
                changed.set()
        elif kind == "signal":
            to = str(data.get("to") or "")
            other = online.get(to)
            if other is None or to == mid or registry.get(mid) is None:
                await me.send({"t": "absent", "id": to[:40]})
            else:
                await other.send({"t": "signal", "from": mid, "data": data.get("data")})
        elif kind in ("invite", "expel"):
            reply: dict[str, Any] = {"t": "reply", "ref": clean(data.get("ref"), 40)}
            try:
                if not (registry.get(mid) or {}).get("admin"):
                    raise Refused("Solo un administrador de la red puede hacerlo.")
                if kind == "invite":
                    reply["code"] = registry.invite(admin=False)
                elif str(data.get("id")) == mid:
                    raise Refused("No puedes expulsarte a ti.")
                elif not registry.expel(str(data.get("id"))):
                    raise Refused("Ese miembro ya no está.")
                else:
                    changed.set()
            except Refused as exc:
                reply["error"] = str(exc)
            await me.send(reply)
        elif kind == "leave":
            registry.expel(mid)
            changed.set()
            await me.send({"t": "reply", "ref": clean(data.get("ref"), 40)})

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket) -> None:
        ensure_tasks()
        ip = (ws.headers.get("x-real-ip") if host else None) or (ws.client.host if ws.client else "")
        if strangers[ip] >= MAX_STRANGERS_PER_IP:
            await ws.close(4008)
            return
        strangers[ip] += 1
        try:
            await ws.accept()
            member = await come_in(ws)
        except Refused as exc:
            with contextlib.suppress(Exception):
                await ws.close(4001, str(exc))
            return
        except (TimeoutError, WebSocketDisconnect, RuntimeError, KeyError):
            with contextlib.suppress(Exception):
                await ws.close(4001)
            return
        finally:
            strangers[ip] -= 1
            if strangers[ip] <= 0:
                del strangers[ip]
        mid = member["id"]
        old, me = online.get(mid), Online(ws)
        online[mid] = me
        if old is not None:
            with contextlib.suppress(Exception):
                await old.socket.close(4009, "Esta identidad se ha conectado desde otro sitio.")
        try:
            await me.send({"t": "welcome", "id": mid, "admin": member["admin"], "ice": ice_servers, "members": listing()})
            changed.set()
            while True:
                raw = await ws.receive_text()
                if len(raw) > MAX_MESSAGE or not me.spend():
                    await ws.close(4008, "Demasiados mensajes.")
                    break
                try:
                    data = json.loads(raw)
                except (ValueError, RecursionError):
                    continue
                if isinstance(data, dict):
                    await handle(mid, me, data)
        except (WebSocketDisconnect, RuntimeError, KeyError):
            pass
        finally:
            if online.get(mid) is me:
                del online[mid]
            changed.set()

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Lista de nodos de una red P2P de OmniLLm")
    parser.add_argument("--datos", default=os.environ.get("P2P_DB", "p2p.db"))
    sub = parser.add_subparsers(dest="orden", required=True)
    s = sub.add_parser("servir")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--puerto", type=int, default=8777)
    i = sub.add_parser("invitar")
    i.add_argument("--admin", action="store_true", help="quien la use podrá invitar y expulsar")
    sub.add_parser("miembros")
    e = sub.add_parser("expulsar")
    e.add_argument("id")
    args = parser.parse_args()
    registry = Registry(args.datos)
    if args.orden == "invitar":
        print(registry.invite(admin=args.admin))
    elif args.orden == "miembros":
        for m in registry.members():
            print(m["id"], "admin" if m["admin"] else "     ", m["name"])
    elif args.orden == "expulsar":
        print("expulsado" if registry.expel(args.id) else "no está")
    else:
        import uvicorn

        logging.basicConfig(level=logging.INFO)
        ice = [u.strip() for u in os.environ.get("P2P_ICE", "stun:stun.l.google.com:19302").split(",") if u.strip()]
        uvicorn.run(create_app(registry, os.environ.get("P2P_HOST", ""), ice), host=args.host, port=args.puerto,
                    ws_max_size=MAX_MESSAGE, access_log=False, log_level="warning", proxy_headers=False)


if __name__ == "__main__":
    main()
