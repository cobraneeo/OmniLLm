"""What a member of the P2P network may ask of this machine: text (and embedded images) for its local model.

The rest of a request never gets through: remote addresses the engine would fetch from this network, options of the
engine that touch its files or its cache, other routes of the router. The side that asks applies the same rules to
know beforehand which requests can't go out.
"""
from __future__ import annotations

from typing import Any

SERVED_PATHS = frozenset({"chat/completions", "messages"})
MAX_BODY_BYTES = 8 * 1024 * 1024

_FIELDS = frozenset({
    "messages", "system", "stream", "stream_options", "max_tokens", "max_completion_tokens", "temperature", "top_p",
    "top_k", "min_p", "stop", "stop_sequences", "seed", "presence_penalty", "frequency_penalty", "repeat_penalty", "n",
    "tools", "tool_choice", "parallel_tool_calls", "response_format", "reasoning_effort", "reasoning_budget_tokens",
    "thinking",
})


class NotServed(ValueError):
    """Why this request can't go through the P2P network."""


def _check_part(part: Any, depth: int = 0) -> None:
    if not isinstance(part, dict):
        return
    if depth > 4:
        raise NotServed("Contenido demasiado anidado.")
    kind = str(part.get("type") or "text")
    if kind in ("text", "input_text", "output_text", "thinking", "redacted_thinking", "tool_use"):
        return
    if kind == "tool_result":
        inner = part.get("content")
        for p in inner if isinstance(inner, list) else []:
            _check_part(p, depth + 1)
        return
    if kind == "image_url":
        image = part.get("image_url")
        url = image.get("url") if isinstance(image, dict) else image
        if isinstance(url, str) and url.startswith("data:image/"):
            return
    if kind == "image":
        source = part.get("source")
        if isinstance(source, dict) and source.get("type") == "base64":
            return
    raise NotServed("Por P2P solo van texto e imágenes incluidas en la petición, no direcciones ni otros archivos.")


def clean_body(body: Any) -> dict[str, Any]:
    """The request as it may be served, or :class:`NotServed`."""
    if not isinstance(body, dict) or not isinstance(body.get("messages"), list):
        raise NotServed("Petición no válida.")
    for message in [*body["messages"], {"content": body.get("system")}]:
        if not isinstance(message, dict):
            raise NotServed("Petición no válida.")
        content = message.get("content")
        if isinstance(content, dict):
            raise NotServed("Petición no válida.")
        for part in content if isinstance(content, list) else []:
            _check_part(part)
    if body.get("n") not in (None, 1):
        raise NotServed("Por P2P solo se pide una respuesta cada vez.")
    return {**{k: v for k, v in body.items() if k in _FIELDS}, "model": "omnillm"}
