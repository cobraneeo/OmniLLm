"""Finds other OmniLLm routers on the local network, without any key.

Each address of this machine's LAN (its /24) is tried on the router's port (7870) and the Plataforma's (7443), and
this machine on the router's next ports. An OmniLLm of any version gives itself away by how it refuses a request
without a key; a Plataforma, by the certificate it publishes. Nothing is sent but those two GETs.
"""
from __future__ import annotations

import asyncio
import contextlib
import hashlib
import ipaddress
import socket
import ssl
from typing import Any, Iterable, Optional

import httpx

from backend.gateway.self_hosts import own_ips

ROUTER_PORT = 7870
PLATFORM_PORT = 7443
LOCAL_PORTS = range(7870, 7880)
CONNECT_S = 0.6
AT_ONCE = 128
MAX_NETWORKS = 3


def fingerprint(pem: str) -> str:
    """SHA-256 of a certificate as ``plataforma red`` shows it; ``ValueError`` if it is not one."""
    digest = hashlib.sha256(ssl.PEM_cert_to_DER_cert(pem.strip())).hexdigest().upper()
    return ":".join(digest[i:i + 2] for i in range(0, len(digest), 2))


def lan_addresses(ips: Optional[Iterable[str]] = None) -> list[str]:
    """Every other address of this machine's private IPv4 networks, as /24."""
    own = list(own_ips("0.0.0.0") if ips is None else ips)
    networks: dict[ipaddress.IPv4Network, None] = {}
    for ip in own:
        addr = ipaddress.ip_address(ip)
        if isinstance(addr, ipaddress.IPv4Address) and addr.is_private:
            networks[ipaddress.ip_network(f"{ip}/24", strict=False)] = None
    return [str(h) for net in list(networks)[:MAX_NETWORKS] for h in net.hosts() if str(h) not in own]


async def _listens(host: str, port: int) -> bool:
    try:
        _, writer = await asyncio.wait_for(asyncio.open_connection(host, port), CONNECT_S)
    except (OSError, asyncio.TimeoutError):
        return False
    writer.close()
    with contextlib.suppress(OSError):
        await writer.wait_closed()
    return True


async def fetch_certificate(host: str, port: int) -> str:
    """The certificate a Plataforma publishes (PEM), or "". Not trusted yet: the user compares its fingerprint."""
    shown = f"[{host}]" if ":" in host else host
    try:
        async with httpx.AsyncClient(verify=False, trust_env=False, timeout=4.0, follow_redirects=False) as http:
            r = await http.get(f"https://{shown}:{port}/platform/certificado.pem")
        fingerprint(r.text)
    except (httpx.HTTPError, ValueError):
        return ""
    return r.text.strip() if r.status_code == 200 else ""


async def identify(host: str, port: int) -> Optional[dict[str, Any]]:
    """What answers at ``host:port`` if it is an OmniLLm router or a Plataforma."""
    if port == PLATFORM_PORT:
        pem = await fetch_certificate(host, port)
        if not pem:
            return None
        return {"kind": "plataforma", "base_url": f"https://{host}:{port}/v1", "fingerprint": fingerprint(pem)}
    try:
        async with httpx.AsyncClient(trust_env=False, timeout=3.0, follow_redirects=False) as http:
            r = await http.get(f"http://{host}:{port}/v1/omnillm/client")
        error = r.json().get("error")
    except (httpx.HTTPError, ValueError, AttributeError):
        return None
    if r.status_code != 401 or not isinstance(error, dict) or "omk_" not in str(error.get("message")):
        return None
    return {"kind": "omnillm", "base_url": f"http://{host}:{port}/v1", "fingerprint": ""}


async def _name(host: str) -> str:
    try:
        name, _ = await asyncio.wait_for(asyncio.get_running_loop().getnameinfo((host, 0), socket.NI_NAMEREQD), 1.0)
    except (OSError, asyncio.TimeoutError):
        return ""
    return name.split(".", 1)[0]


async def discover(own_port: int, addresses: Optional[Iterable[str]] = None) -> list[dict[str, Any]]:
    """The OmniLLm routers found, in order of address. ``own_port``: this router's, which is not one of them."""
    places = [("127.0.0.1", p) for p in LOCAL_PORTS if p != own_port]
    places += [(h, p) for h in (lan_addresses() if addresses is None else addresses) for p in (ROUTER_PORT, PLATFORM_PORT)]
    gate = asyncio.Semaphore(AT_ONCE)

    async def look(host: str, port: int) -> Optional[dict[str, Any]]:
        async with gate:
            if not await _listens(host, port):
                return None
        found = await identify(host, port)
        return {**found, "host": host, "name": await _name(host)} if found else None

    return [f for f in await asyncio.gather(*(look(h, p) for h, p in places)) if f]
