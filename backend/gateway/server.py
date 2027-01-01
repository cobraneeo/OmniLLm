"""Runs the gateway app on its own port inside OmniLLm's event loop."""
from __future__ import annotations

import asyncio
import contextlib
import logging
from pathlib import Path
from typing import Any, Iterator, Optional

import uvicorn
from fastapi import FastAPI

from backend.gateway.models import GatewayConfig
from micro_harness.local_only import ensure_lan_tls_cert

logger = logging.getLogger("omnillm.gateway")


class _EmbeddedServer(uvicorn.Server):
    """A uvicorn server that leaves signal handling to OmniLLm's main server."""

    @contextlib.contextmanager
    def capture_signals(self) -> Iterator[None]:  # type: ignore[override]
        yield


class GatewayServer:
    def __init__(self, app: FastAPI, tls_dir: Optional[Path] = None) -> None:
        self.app = app
        self._tls_dir = tls_dir
        self._server: Optional[_EmbeddedServer] = None
        self._task: Optional[asyncio.Task[None]] = None
        self.listening: Optional[GatewayConfig] = None
        self.tls_fingerprint: str = ""
        self.error = ""

    @property
    def running(self) -> bool:
        return self._task is not None and not self._task.done()

    @property
    def tls_enabled(self) -> bool:
        return self.listening is not None and bool(self.tls_fingerprint)

    @property
    def scheme(self) -> str:
        return "https" if self.tls_enabled else "http"

    async def start(self, config: GatewayConfig) -> None:
        await self.stop()
        self.error = ""
        uv_kwargs: dict[str, Any] = {
            "host": config.host,
            "port": config.port,
            "log_level": "warning",
            "access_log": False,
            "lifespan": "off",
            "ws": "none",
            # uvicorn's default log formatter calls sys.stdout.isatty(), and the windowed exe has no stdout.
            "log_config": None,
        }
        fingerprint = ""
        if config.listens_beyond_loopback:
            tls_res = (
                ensure_lan_tls_cert(self._tls_dir, extra_hosts=[config.host, *config.allowed_hosts])
                if self._tls_dir is not None
                else None
            )
            if tls_res is None:
                self.error = "No se pudo crear el certificado TLS: el router no se expone sin cifrar."
                logger.warning("gateway: %s", self.error)
                return
            cert_path, key_path, fingerprint = tls_res
            uv_kwargs["ssl_certfile"] = str(cert_path)
            uv_kwargs["ssl_keyfile"] = str(key_path)

        uv_config = uvicorn.Config(self.app, **uv_kwargs)
        server = _EmbeddedServer(uv_config)
        self._server = server
        self._task = asyncio.create_task(server.serve())
        # Wait until it listens or fails (port taken...), so callers get a real answer.
        for _ in range(100):
            if server.started or self._task.done():
                break
            await asyncio.sleep(0.05)
        if self._task.done() or not server.started:
            self.error = f"No se pudo abrir {config.host}:{config.port} (¿puerto ocupado?)."
            logger.warning("gateway: %s", self.error)
            await self.stop()
            return
        self.listening = config.model_copy()
        self.tls_fingerprint = fingerprint
        logger.info("gateway listening on %s://%s:%d", self.scheme, config.host, config.port)

    async def stop(self) -> None:
        server, task = self._server, self._task
        self._server, self._task, self.listening = None, None, None
        self.tls_fingerprint = ""
        if server is not None:
            server.should_exit = True
        if task is not None:
            with contextlib.suppress(BaseException):
                await asyncio.wait_for(task, timeout=5.0)
