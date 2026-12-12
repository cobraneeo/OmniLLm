"""Strata inference engine adapter."""
from __future__ import annotations

import re
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Optional

import httpx

from backend.engines.base import (
    BaseEngineAdapter,
    LaunchSpec,
    format_cmd_preview,
    parse_basalt_metrics_json,
    run_version_probe,
    split_extra_args,
)
from backend.models import AppSettings, EngineCapability, EngineStatus, LaunchConfig

# Strata's CLI is still moving fast (presets, tuning, drafting, `--mtp`, ...):
# its `launch` subcommand gains and loses flags between releases, and passing a
# flag the installed binary does not know aborts the launch with exit code 2.
# The adapter therefore only forwards flags that the configured binary itself
# advertises in `strata launch --help`, falling back to this known-good set for
# Strata 0.2.x when the probe cannot run (no binary configured, tests, ...).
_FALLBACK_LAUNCH_FLAGS = frozenset(
    {
        "--access",
        "--api-key",
        "--api-key-env",
        "--backend",
        "--context",
        "--data-dir",
        "--draft-vocab",
        "--drafting",
        "--family",
        "--feed",
        "--gpu",
        "--gpu-roles",
        "--kv",
        "--listen",
        "--model",
        "--model-path",
        "--mtp",
        "--no-api-key",
        "--no-tui",
        "--open",
        "--parallel",
        "--plan",
        "--port",
        "--preset",
        "--restart",
        "--save-preset",
        "--set",
        "--split-engine",
        "--tune",
        "--vision",
        "--yes",
    }
)

_FLAG_RE = re.compile(r"--[a-zA-Z][\w-]*")
_FLAG_CACHE: dict[tuple[str, float, int], frozenset[str]] = {}
_FLAG_CACHE_LOCK = threading.Lock()

_VALID_KV = ("int8", "q4_0", "k8v4", "fp16")
_VALID_KV_CUDA = ("k8v8", "fp8")
_VALID_VISION = ("off", "on", "gpu", "cpu")
_VALID_DRAFTING = ("auto", "mtp", "dflash2", "off")


def _launch_flags_for(exe_prefix: list[str]) -> Optional[frozenset[str]]:
    """Return the flags the installed `strata launch` accepts, or None.

    The result is cached per (resolved binary, mtime, size) so a Strata update
    invalidates it. Returns None when the binary cannot be run, letting the
    caller fall back to :data:`_FALLBACK_LAUNCH_FLAGS`.
    """
    try:
        resolved = Path(exe_prefix[-1]).resolve()
        stat = resolved.stat()
        key = (str(resolved), stat.st_mtime, stat.st_size)
    except OSError:
        return None

    with _FLAG_CACHE_LOCK:
        cached = _FLAG_CACHE.get(key)
    if cached is not None:
        return cached

    try:
        res = subprocess.run(
            [*exe_prefix, "launch", "--help"],
            capture_output=True,
            timeout=8,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except Exception:
        return None

    raw = (res.stdout or b"") + (res.stderr or b"")
    flags = frozenset(_FLAG_RE.findall(raw.decode("utf-8", errors="replace")))
    # A plausible help output always lists more than a handful of flags.
    if len(flags) < 8:
        return None

    with _FLAG_CACHE_LOCK:
        _FLAG_CACHE[key] = flags
    return flags


class StrataAdapter(BaseEngineAdapter):
    _cuda_like = sys.platform in ("win32", "linux")
    capability = EngineCapability(
        id="strata",
        name="Strata",
        tagline="Motor local con soporte GGUF / .strata, auto-tuning y MoE",
        accent="#a78bfa",
        default_port=8080,
        supported_formats=["gguf", "strata"],
        kv_options=["auto", "fp16", "int8", "q4_0", "k8v4"] + (["k8v8", "fp8"] if _cuda_like else []),
        # Strata tunes VRAM/RAM use on its own and has no flags for explicit
        # budgets, resident experts, speculative token counts or reasoning
        # effort; advertising them only produced invalid launch commands.
        supports_budgets=False,
        supports_resident_experts=False,
        supports_parallel=True,
        supports_vision=True,
        supports_speculative=True,
        supports_reasoning_effort=False,
        max_context_limit=1048576,
    )

    def detect(self, settings: AppSettings) -> EngineStatus:
        raw_path = settings.engine_paths.get("strata", "").strip()
        p = Path(raw_path) if raw_path else None
        installed = bool(p and p.exists() and p.is_file())
        version = ""
        notes = ""
        if installed and p is not None:
            if sys.platform == "win32" and p.suffix.lower() in (".cmd", ".bat"):
                version = run_version_probe(["cmd", "/c", str(p), "--version"])
            else:
                version = run_version_probe([str(p), "--version"])
        else:
            if sys.platform == "win32":
                notes = "Configura la ruta a strata.cmd o strata.exe en Ajustes"
            else:
                notes = "Instala Strata Terminal o configura la ruta a `strata` en Ajustes"

        return EngineStatus(
            id="strata",
            name="Strata",
            installed=installed,
            binary_path=str(p) if p else "",
            version=version,
            supported_formats=self.capability.supported_formats,
            default_port=self.capability.default_port,
            notes=notes,
            capability=self.capability,
        )

    def build_launch_spec(
        self,
        config: LaunchConfig,
        settings: AppSettings,
        runtime_dir: Path,
    ) -> LaunchSpec:
        default_bin = "strata.cmd" if sys.platform == "win32" else "strata"
        exe = settings.engine_paths.get("strata", "").strip() or default_bin
        exe_path = Path(exe)
        if sys.platform == "win32" and exe_path.suffix.lower() in (".cmd", ".bat"):
            exe_prefix = ["cmd", "/c", str(exe_path)]
        else:
            exe_prefix = [str(exe_path)]

        argv = [*exe_prefix, "launch"]
        warnings: list[str] = []
        supported = _launch_flags_for(exe_prefix) or _FALLBACK_LAUNCH_FLAGS

        def add_flag(flag: str, *values: str) -> None:
            if flag not in supported:
                warnings.append(f"Esta versión de Strata no reconoce {flag}; se omite.")
                return
            argv.append(flag)
            argv.extend(values)

        model_target = config.model_path
        if model_target:
            add_flag("--model-path", model_target)

        add_flag("--context", str(int(config.max_context)))
        parallel = max(1, min(64, int(config.parallel or 1)))
        if parallel != int(config.parallel or 1):
            warnings.append(f"Strata admite entre 1 y 64 peticiones en paralelo; se usa {parallel}.")
        add_flag("--parallel", str(parallel))
        add_flag("--listen", config.host or "127.0.0.1")
        add_flag("--port", str(int(config.port)))
        add_flag("--yes")
        add_flag("--no-tui")
        add_flag("--restart")

        kv = (config.kv_cache_type or "").strip().lower()
        if kv and kv != "auto":
            valid_kv = _VALID_KV + (_VALID_KV_CUDA if self._cuda_like else ())
            if kv in valid_kv:
                add_flag("--kv", kv)
            else:
                warnings.append(
                    f"Strata no admite KV `{config.kv_cache_type}`; usa {', '.join(valid_kv)}. Se omite."
                )

        vision = config.vision
        if vision == "dynamic":
            vision = "gpu"
        if vision in _VALID_VISION:
            add_flag("--vision", vision)
        elif vision and vision != "off":
            warnings.append(f"Strata no admite visión `{config.vision}`; se usa off.")
            add_flag("--vision", "off")

        if config.gpu:
            add_flag("--gpu", config.gpu)

        if config.drafter in _VALID_DRAFTING:
            add_flag("--drafting", config.drafter)
        elif config.drafter and config.drafter != "auto":
            warnings.append(f"Strata no admite el drafter `{config.drafter}`; se usa auto.")
            add_flag("--drafting", "auto")

        if config.vram_budget_gib is not None and config.vram_budget_gib > 0:
            warnings.append(
                f"Strata ajusta la VRAM automáticamente: se ignora vram_budget_gib={config.vram_budget_gib}."
            )
        if config.ram_budget_gib is not None and config.ram_budget_gib > 0:
            warnings.append(
                f"Strata ajusta la RAM automáticamente: se ignora ram_budget_gib={config.ram_budget_gib}."
            )
        if config.spec_tokens and config.spec_tokens > 0:
            warnings.append(f"Strata no expone tokens especulativos; se ignora spec_tokens={config.spec_tokens}.")
        if config.reasoning_effort not in ("", "auto", "off"):
            warnings.append(
                f"Strata no admite esfuerzo de razonamiento (`{config.reasoning_effort}`); se ignora."
            )
        if not config.resident_experts:
            warnings.append("Strata gestiona los expertos residentes por sí mismo; se ignora resident_experts=false.")

        if config.api_key:
            add_flag("--api-key", config.api_key)
        else:
            add_flag("--no-api-key")

        argv.extend(split_extra_args(config.extra_args))

        host_url = "127.0.0.1" if config.host in ("0.0.0.0", "::", "") else config.host
        base_url = f"http://{host_url}:{config.port}"
        return LaunchSpec(
            argv=argv,
            cwd=str(runtime_dir),
            preview_cmd=format_cmd_preview(argv),
            health_url=f"{base_url}/health",
            api_base_url=base_url,
            warnings=warnings,
        )

    async def fetch_metrics(self, client: httpx.AsyncClient, base_url: str) -> dict[str, Any]:
        out: dict[str, Any] = {}
        try:
            hr = await client.get(f"{base_url}/health", timeout=1.5)
            if hr.status_code == 200:
                hdata = hr.json()
                out["loaded"] = bool(hdata.get("loaded", hdata.get("status") == "ok"))
                out["loading"] = bool(hdata.get("loading", False))
        except Exception:
            pass
        try:
            mr = await client.get(f"{base_url}/metrics", headers={"Accept": "application/json"}, timeout=1.5)
            if mr.status_code == 200:
                m = mr.json()
                if isinstance(m, dict):
                    out.update(parse_basalt_metrics_json(m))
        except Exception:
            pass
        return out

    def stop_extra(self, config: LaunchConfig | None, settings: AppSettings) -> None:
        exe = settings.engine_paths.get("strata", "").strip()
        if not exe:
            return
        p = Path(exe)
        if not p.exists():
            return
        cmd = (
            ["cmd", "/c", str(p), "launch", "--stop"]
            if (sys.platform == "win32" and p.suffix.lower() in (".cmd", ".bat"))
            else [str(p), "launch", "--stop"]
        )
        try:
            subprocess.run(
                cmd,
                capture_output=True,
                timeout=8,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except Exception:
            pass

    def preflight_error(self, spec: LaunchSpec) -> str:
        """Ask Strata to validate the launch with `--plan` before spawning it.

        Strata refuses unsupported flags and models with exit code 2/5 in a way
        that would otherwise only appear as a failed process. The dry run makes
        the reason available before the engine is marked as starting.
        """
        if spec.cwd and not Path(spec.cwd).exists():
            return ""
        try:
            res = subprocess.run(
                [*spec.argv, "--plan"],
                capture_output=True,
                cwd=spec.cwd or None,
                timeout=45,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except Exception:
            # Never block a launch because the optional dry run did not work.
            return ""
        if res.returncode == 0:
            return ""

        raw = (res.stderr or b"") + (res.stdout or b"")
        text = raw.decode("utf-8", errors="replace").strip()
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if not lines:
            return f"Strata rechazó el arranque (código {res.returncode})."
        message = lines[-1]
        if message.lower().startswith("strata:"):
            message = message[len("strata:") :].strip()
        return message
