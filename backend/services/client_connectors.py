"""Client configuration writers for OpenCode and DeepSeek Harness."""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any, Optional

import httpx
import yaml

from micro_harness.secrets import redact_secrets_in_text, write_private_text

PLACEHOLDER_KEY = "omnillm-local"


def strip_jsonc_comments(text: str) -> str:
    """Strip // and /* ... */ comments outside double-quoted JSON strings."""
    out: list[str] = []
    i = 0
    n = len(text)
    in_str = False
    escaped = False

    while i < n:
        ch = text[i]
        if in_str:
            out.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            i += 1
            continue

        if ch == '"':
            in_str = True
            out.append(ch)
            i += 1
        elif ch == "/" and i + 1 < n and text[i + 1] == "/":
            i += 2
            while i < n and text[i] not in ("\r", "\n"):
                i += 1
        elif ch == "/" and i + 1 < n and text[i + 1] == "*":
            i += 2
            while i + 1 < n and not (text[i] == "*" and text[i + 1] == "/"):
                i += 1
            i += 2
        else:
            out.append(ch)
            i += 1

    return "".join(out)


def strip_jsonc_trailing_commas(text: str) -> str:
    """Drop trailing commas before ``}``/``]`` outside double-quoted strings.

    JSONC (the format used by OpenCode for ``opencode.jsonc``) allows trailing
    commas, while ``json.loads`` rejects them. Without this, a perfectly valid
    user config would fail to parse and every other setting in it (theme,
    username, unrelated providers, ...) would be silently dropped on merge.
    """
    out: list[str] = []
    in_str = False
    escaped = False
    n = len(text)

    for i, ch in enumerate(text):
        if in_str:
            out.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            continue

        if ch == '"':
            in_str = True
            out.append(ch)
            continue

        if ch == ",":
            j = i + 1
            while j < n and text[j] in " \t\r\n":
                j += 1
            if j < n and text[j] in "}]":
                continue

        out.append(ch)

    return "".join(out)


def parse_jsonc(text: str) -> Any:
    """Parse JSONC text (comments and trailing commas allowed)."""
    cleaned = strip_jsonc_trailing_commas(strip_jsonc_comments(text)).strip()
    if not cleaned:
        return None
    return json.loads(cleaned)


class TaggedYamlValue:
    """Inert carrier for YAML values that use custom tags (e.g. DSH ``!!js``).

    DeepSeek Harness profile patches explicitly allow ``!!js`` expressions, but
    ``yaml.safe_load`` raises ``ConstructorError`` on them and ``yaml.safe_dump``
    cannot emit them back. Keeping tag and value as plain data lets us read and
    rewrite the patch without executing or losing the expression.
    """

    __slots__ = ("tag", "value")

    def __init__(self, tag: str, value: Any) -> None:
        self.tag = tag
        self.value = value

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"TaggedYamlValue({self.tag!r}, {self.value!r})"

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, TaggedYamlValue)
            and self.tag == other.tag
            and self.value == other.value
        )


class DshPatchLoader(yaml.SafeLoader):
    """SafeLoader that preserves unknown tags instead of failing."""


def _construct_tagged_value(loader: yaml.Loader, tag_suffix: str, node: yaml.Node) -> TaggedYamlValue:
    if isinstance(node, yaml.ScalarNode):
        value: Any = loader.construct_scalar(node)
    elif isinstance(node, yaml.SequenceNode):
        value = loader.construct_sequence(node, deep=True)
    else:
        value = loader.construct_mapping(node, deep=True)
    return TaggedYamlValue(node.tag, value)


DshPatchLoader.add_multi_constructor("", _construct_tagged_value)


class DshPatchDumper(yaml.SafeDumper):
    """SafeDumper that can re-emit preserved custom tags."""


def _represent_tagged_value(dumper: yaml.Dumper, data: TaggedYamlValue) -> yaml.Node:
    if isinstance(data.value, dict):
        return dumper.represent_mapping(data.tag, data.value)
    if isinstance(data.value, list):
        return dumper.represent_sequence(data.tag, data.value)
    return dumper.represent_scalar(data.tag, str(data.value))


DshPatchDumper.add_multi_representer(TaggedYamlValue, _represent_tagged_value)


def default_opencode_path() -> Path:
    xdg_cfg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    cfg_root = Path(xdg_cfg) if xdg_cfg else (Path.home() / ".config")
    cfg_dir = cfg_root / "opencode"
    jsonc = cfg_dir / "opencode.jsonc"
    json_p = cfg_dir / "opencode.json"
    if jsonc.exists():
        return jsonc
    if json_p.exists():
        return json_p
    return jsonc


def default_deepseek_harness_path() -> Path:
    return Path.home() / ".dsh" / "profiles" / "desktop" / "cordis.patch.yml"


def get_clients_status(
    opencode_path: Optional[Path] = None,
    dsh_path: Optional[Path] = None,
) -> dict[str, Any]:
    oc = opencode_path or default_opencode_path()
    dsh = dsh_path or default_deepseek_harness_path()
    return {
        "opencode": {
            "id": "opencode",
            "title": "OpenCode",
            "config_path": str(oc),
            "exists": oc.exists(),
            "installed": oc.parent.exists() or shutil.which("opencode") is not None,
        },
        "deepseek-harness": {
            "id": "deepseek-harness",
            "title": "DeepSeek Harness",
            "config_path": str(dsh),
            "exists": dsh.exists(),
            "installed": dsh.parent.exists() or (Path.home() / ".dsh").exists(),
        },
    }


def resolve_served_model_id(api_url: str, fallback: str = "", api_key: str = "") -> str:
    """Query /v1/models on the active engine to get the canonical model id."""
    headers = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    try:
        r = httpx.get(f"{api_url.rstrip('/')}/v1/models", headers=headers, timeout=2.0)
        if r.status_code == 200:
            data = r.json().get("data") or []
            if isinstance(data, list) and data and isinstance(data[0], dict) and data[0].get("id"):
                return str(data[0]["id"])
    except Exception:
        pass
    clean_fallback = (fallback or "").strip()
    return clean_fallback or "local-model"


def _deep_merge(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in patch.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _backup_file(path: Path) -> str:
    if not path.exists():
        return ""
    bak = path.with_name(f"{path.name}.omnillm.bak")
    shutil.copy2(path, bak)
    return str(bak)


def _compute_limits(max_context: int, max_output_tokens: int) -> tuple[int, int, int]:
    ctx = max(4096, int(max_context or 32768))
    output_cap = max(4096, min(int(max_output_tokens or 4096), ctx // 4))
    input_limit = max(1024, ctx - output_cap)
    compact_at = max(15000, int(input_limit * 15000 / (32768 - 4096)))
    if compact_at >= input_limit:
        compact_at = max(1024, int(input_limit * 0.7))
    buffer = max(1024, input_limit - compact_at)
    return output_cap, input_limit, buffer


def configure_opencode(
    api_url: str,
    model_id: str,
    engine: str,
    max_context: int = 32768,
    max_output_tokens: int = 4096,
    api_key: str = "",
    vision: str = "off",
    config_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Configure OpenCode (~/.config/opencode/opencode.jsonc) to use the running OmniLLm server."""
    path = config_path or default_opencode_path()
    path.parent.mkdir(parents=True, exist_ok=True)

    existing: dict[str, Any] = {}
    backup_path = ""
    if path.exists():
        backup_path = _backup_file(path)
        raw = path.read_text(encoding="utf-8-sig")
        try:
            parsed = parse_jsonc(raw)
            if isinstance(parsed, dict):
                existing = parsed
        except json.JSONDecodeError:
            existing = {}

    base_url = f"{api_url.rstrip('/')}/v1"
    eff_key = api_key or PLACEHOLDER_KEY
    ctx = max(4096, int(max_context or 32768))
    output_cap, input_limit, buffer = _compute_limits(ctx, max_output_tokens)
    supports_images = bool(vision and vision != "off")

    patch = {
        "$schema": "https://opencode.ai/config.json",
        "model": f"omnillm/{model_id}",
        "compaction": {"auto": True, "buffer": buffer},
        "share": "disabled",
        "providers": {
            "omnillm": {
                "package": "@opencode/ai/providers/openai-compatible",
                "name": f"OmniLLm ({engine})",
                "settings": {"baseURL": base_url, "apiKey": eff_key},
                "models": {
                    model_id: {
                        "name": f"{model_id} ({engine}, local)",
                        "type": "chat",
                        "capabilities": {
                            "tools": True,
                            "input": ["text", "image"] if supports_images else ["text"],
                            "output": ["text"],
                            "reasoning": {
                                "supported": True,
                                "effort": ["low", "medium", "high"],
                                "toggle": True,
                            },
                        },
                        "compatibility": {"reasoningField": "reasoning_content"},
                        "variants": [
                            {
                                "id": "low",
                                "settings": {"reasoningEffort": "low"},
                                "body": {"reasoning_budget_tokens": 2048},
                            },
                            {"id": "none", "body": {"reasoning_effort": "none"}},
                            {"id": "budget", "body": {"reasoning_budget_tokens": 4096}},
                        ],
                        "limit": {"context": ctx, "input": input_limit, "output": output_cap},
                    }
                },
            }
        },
    }

    merged = _deep_merge(existing, patch)
    rendered = json.dumps(merged, indent=2, ensure_ascii=False) + "\n"
    write_private_text(path, rendered)
    # Preview only the OmniLLm patch so existing user secrets in other providers never leak.
    preview_rendered = json.dumps(patch, indent=2, ensure_ascii=False) + "\n"
    preview = redact_secrets_in_text(preview_rendered, [api_key] if api_key else ())

    return {
        "client": "opencode",
        "title": "OpenCode",
        "path": str(path),
        "backup_path": backup_path,
        "model_id": model_id,
        "base_url": base_url,
        "provider": "omnillm",
        "preview": preview,
    }


def configure_deepseek_harness(
    api_url: str,
    model_id: str,
    engine: str,
    max_context: int = 32768,
    max_output_tokens: int = 4096,
    api_key: str = "",
    vision: str = "off",
    config_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Configure DeepSeek Harness (cordis.patch.yml) with the running OmniLLm provider."""
    path = config_path or default_deepseek_harness_path()
    path.parent.mkdir(parents=True, exist_ok=True)

    entries: list[dict[str, Any]] = []
    backup_path = ""
    if path.exists():
        backup_path = _backup_file(path)
        raw = path.read_text(encoding="utf-8-sig")
        loaded = yaml.load(raw, Loader=DshPatchLoader)  # noqa: S506 - SafeLoader subclass, no arbitrary objects
        if isinstance(loaded, list):
            entries = [e for e in loaded if isinstance(e, dict)]

    base_url = f"{api_url.rstrip('/')}/v1"
    ctx = max(4096, int(max_context or 32768))
    output_cap = max(4096, min(int(max_output_tokens or 4096), ctx // 2))
    supports_images = bool(vision and vision != "off")

    provider_entry: dict[str, Any] = {
        "displayName": f"OmniLLm ({engine})",
        "api": "openai-completions",
        "baseURL": base_url,
        "headers": {"Authorization": f"Bearer {api_key or PLACEHOLDER_KEY}"},
        "defaultContextWindow": ctx,
        "defaultMaxTokens": output_cap,
        "models": [
            {
                "id": model_id,
                "name": f"{model_id} ({engine} local)",
                "contextWindow": ctx,
                "maxTokens": output_cap,
                "input": ["text", "image"] if supports_images else ["text"],
                "reasoningEfforts": {
                    "off": "off",
                    "low": "low",
                    "high": "high",
                    "xhigh": "xhigh",
                },
            }
        ],
    }

    # Upsert agent-default-model
    default_entry = None
    pi_ai_entry = None
    for item in entries:
        if item.get("id") == "agent-default-model":
            default_entry = item
        elif item.get("id") == "llm-pi-ai":
            pi_ai_entry = item

    if default_entry is None:
        default_entry = {
            "id": "agent-default-model",
            "name": "@deepseek-ai/dsh-agent-default-model",
            "config": {},
        }
        entries.insert(0, default_entry)
    default_entry["config"] = {"provider": "omnillm", "model": model_id}

    if pi_ai_entry is None:
        pi_ai_entry = {
            "id": "llm-pi-ai",
            "name": "@deepseek-ai/dsh-llm-pi-ai",
            "config": {"providers": {}},
        }
        entries.append(pi_ai_entry)

    pi_cfg = pi_ai_entry.setdefault("config", {})
    if not isinstance(pi_cfg, dict):
        pi_cfg = {}
        pi_ai_entry["config"] = pi_cfg
    providers = pi_cfg.setdefault("providers", {})
    if not isinstance(providers, dict):
        providers = {}
        pi_cfg["providers"] = providers
    providers["omnillm"] = provider_entry

    rendered = yaml.dump(entries, Dumper=DshPatchDumper, sort_keys=False, allow_unicode=True)
    write_private_text(path, rendered)
    # Preview only the OmniLLm entries so existing user secrets in cordis.patch.yml never leak.
    preview_entries = [
        {
            "id": "agent-default-model",
            "name": "@deepseek-ai/dsh-agent-default-model",
            "config": {"provider": "omnillm", "model": model_id},
        },
        {
            "id": "llm-pi-ai",
            "name": "@deepseek-ai/dsh-llm-pi-ai",
            "config": {"providers": {"omnillm": provider_entry}},
        },
    ]
    preview_rendered = yaml.dump(preview_entries, Dumper=DshPatchDumper, sort_keys=False, allow_unicode=True)
    preview = redact_secrets_in_text(preview_rendered, [api_key] if api_key else ())

    return {
        "client": "deepseek-harness",
        "title": "DeepSeek Harness",
        "path": str(path),
        "backup_path": backup_path,
        "model_id": model_id,
        "base_url": base_url,
        "provider": "omnillm",
        "preview": preview,
    }
