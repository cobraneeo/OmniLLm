"""The router must start in the windowed build, where there is no stdout/stderr."""
from __future__ import annotations

import asyncio
import socket
import sys

from fastapi import FastAPI

from backend.gateway.models import GatewayConfig
from backend.gateway.server import GatewayServer


def test_router_starts_without_standard_streams(monkeypatch):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    async def run() -> tuple[bool, str]:
        server = GatewayServer(FastAPI())
        await server.start(GatewayConfig(host="127.0.0.1", port=port))
        result = (server.running, server.error)
        await server.stop()
        return result

    # A PyInstaller windowed exe (console=False) runs with both streams set to None.
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    running, error = asyncio.run(run())
    monkeypatch.undo()

    assert running, error
