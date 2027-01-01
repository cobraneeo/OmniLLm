"""One-click installer jobs and platform catalogs for inference engines."""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Optional

import httpx
from pydantic import BaseModel, Field

from backend.config_store import ConfigStore, bundle_root, detect_default_engine_paths, platform_key
from backend.engines.vllm import windows_to_wsl_path
from backend.harness_loader import (
    _decode_ed25519_signature,
    _get_release_public_key_b64,
    verify_ed25519_signature,
)
from backend.models import AppSettings, EngineId, EngineStatus

# Pinned release tags and verified SHA-256 checksums (never `latest` or `| sh`)
PINNED_STRATA_VERSION = "v0.2.30"
PINNED_STRATA_SCRIPTS: dict[str, tuple[str, str]] = {
    "windows": (
        f"https://github.com/Niko1221/Strata/releases/download/{PINNED_STRATA_VERSION}/install.ps1",
        "231b6323ecd99b42ac645056a9c5d162b2e1610ad6d4a8956b24de996c86dde9",
    ),
    "unix": (
        f"https://github.com/Niko1221/Strata/releases/download/{PINNED_STRATA_VERSION}/install.sh",
        "d67f9fb21904dad2f19909452e67b79ba7f0fc93454b9447c3a02b91fc0002e4",
    ),
}

PINNED_OLLAMA_VERSION = "v0.40.22"
PINNED_OLLAMA_LINUX_SCRIPT = (
    f"https://github.com/ollama/ollama/releases/download/{PINNED_OLLAMA_VERSION}/install.sh",
    "17659c2456c9e65a3b11056b76da51774911cb822f47bf44f7f3ecc0c40528a8",
)

PINNED_LLAMACPP_VERSION = "b13171"
PINNED_LLAMACPP_SHA256: dict[str, str] = {
    "llama-b13171-bin-ubuntu-vulkan-arm64.tar.gz": "ca976ee4314b0555021d4592864b46f0529731bb13defbcd88d3b035d03c139f",
    "llama-b13171-bin-ubuntu-vulkan-x64.tar.gz": "40233e459624654c2d05cc4e43df51c3072be4ac255e3d83e69380fe1a2708b0",
    "llama-b13171-bin-ubuntu-x64.tar.gz": "9dfd06783e12d2d03db426fa77497f380acea847b8b3ce1c24b9d6b11b401e9b",
    "llama-b13171-bin-win-cpu-arm64.zip": "ce9979d10ef19cda45ffcec16fe32ccb390ab25b3316ddf2ccf4246cbbd12c98",
    "llama-b13171-bin-win-cpu-x64.zip": "5d91f747a77f5418ba825ec7f6b7a51c31fdbada720a51ad6ba3c3982525fbef",
    "llama-b13171-bin-win-cuda-12.4-x64.zip": "eeb76673d161f9711eccc069628d922ed2e21447f9204908a8b51c48bf07207b",
    "llama-b13171-bin-win-cuda-13.5-arm64.zip": "2a32965252bfd22afe5caebead355a2deebc70c95a600944c1f4e0689f295ca9",
    "llama-b13171-bin-win-cuda-13.5-x64.zip": "a3dda258640781774c571ad944708a854f8058970c5a64494c8e9af7d13b106a",
    "llama-b13171-bin-win-vulkan-arm64.zip": "4c2ad3b5f810514ab27c8ff7de22aa9d43df7abda6717867481056d79605c225",
    "llama-b13171-bin-win-vulkan-x64.zip": "71436f810fce3195ce5f90603184cc14da31f5401c60d1624ef8c723ff74a0cd",
}

PINNED_BASALT_VERSION = "v0.7.3"
PINNED_BASALT_SHA256: dict[str, str] = {
    "basalt-v0.7.3-linux-arm64.tar.gz": "1a325d51989301e7b1d88ceb0cd96084d939b0511259c461e49722657210b20a",
    "basalt-v0.7.3-linux-x64.tar.gz": "800395a6520157e02096d9397548e8da0f492077e13b4c8fbc409659132852a3",
    "basalt-v0.7.3-windows-arm64.zip": "41f47ed9a24d52bc97226d28ab87836b063488d0d574c680ef182e3ee421e87b",
    "basalt-v0.7.3-windows-x64.zip": "7da2e73c36262bec8d7d320eea5ac13eb8257989ff031332bd4975535ab11fbb",
}

PINNED_VLLM_VERSION = "0.35.0"
PINNED_PIP_VERSION = "25.1.1"

KNOWN_GITHUB_RELEASES: dict[str, dict[str, dict[str, str]]] = {
    "ggml-org/llama.cpp": {
        PINNED_LLAMACPP_VERSION: PINNED_LLAMACPP_SHA256,
    },
    "jesdga95/basalt": {
        PINNED_BASALT_VERSION: PINNED_BASALT_SHA256,
    },
}
_SIGNED_MANIFEST_NAMES: tuple[str, ...] = ("omnillm-engines.json", "omnillm-manifest.json")


def _resolve_vllm_lock_path() -> Path:
    """Return the hashed requirements lockfile path for vLLM installations."""
    local_path = Path(__file__).resolve().parent / "vllm-requirements.lock"
    if local_path.is_file():
        return local_path
    bundled = bundle_root() / "backend" / "services" / "vllm-requirements.lock"
    if bundled.is_file():
        return bundled
    raise FileNotFoundError(
        "No se encontró backend/services/vllm-requirements.lock para verificar hashes de vLLM."
    )


def _pinned_vllm_version() -> str:
    """Return the vLLM version pinned in vllm-requirements.lock (or PINNED_VLLM_VERSION)."""
    try:
        lock_text = _resolve_vllm_lock_path().read_text(encoding="utf-8")
        match = re.search(r"^vllm==([^\s\\]+)", lock_text, re.MULTILINE)
        if match:
            return match.group(1).strip()
    except FileNotFoundError:
        pass
    return PINNED_VLLM_VERSION


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 256), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def verify_file_sha256(path: Path, expected_sha256: str) -> str:
    """Verify SHA-256 of *path*; deletes *path* and raises ValueError on mismatch."""
    expected = (expected_sha256 or "").strip().lower()
    if expected.startswith("sha256:"):
        expected = expected[len("sha256:") :]
    if not expected:
        path.unlink(missing_ok=True)
        raise ValueError(f"Falta el hash SHA-256 esperado para verificar {path.name}.")
    actual = compute_sha256(path)
    if not hmac.compare_digest(actual, expected):
        path.unlink(missing_ok=True)
        raise ValueError(
            f"Verificación SHA-256 fallida para {path.name}: esperado {expected}, obtenido {actual}."
        )
    return actual


class EngineInstallCatalogItem(BaseModel):
    engine: EngineId
    name: str
    supported: bool = True
    method: str
    command_preview: str
    notes: str = ""
    version: str = ""
    sha256: str = ""


ENGINE_ORDER: tuple[EngineId, ...] = ("basalt", "strata", "llamacpp", "vllm", "ollama")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$", re.IGNORECASE)
_SEMVER_RE = re.compile(r"\bv?(\d+(?:\.\d+)+)\b")
_BUILD_NUM_RE = re.compile(r"(?:\bbuild\s+|\bb)(\d{3,})\b", re.IGNORECASE)
_BUILD_TAG_RE = re.compile(r"^b(\d+)$", re.IGNORECASE)


def _extract_json_object(raw: str) -> Optional[dict[str, Any]]:
    """Parse the first JSON object found in CLI output that may contain warnings."""
    if not raw:
        return None
    start = raw.find("{")
    end = raw.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        data = json.loads(raw[start : end + 1])
        return data if isinstance(data, dict) else None
    except ValueError:
        return None


def _extract_semver_tuple(raw: str) -> Optional[tuple[int, ...]]:
    m = _SEMVER_RE.search(raw or "")
    if not m:
        return None
    return tuple(int(part) for part in m.group(1).split("."))


def _extract_build_number(raw: str) -> Optional[int]:
    m = _BUILD_NUM_RE.search(raw or "")
    if not m:
        return None
    return int(m.group(1))


def is_newer_engine_version(current: str, latest: str) -> bool:
    """Return True when *latest* represents a strictly newer version than *current*."""
    cur = (current or "").strip()
    lat = (latest or "").strip()
    if not cur or not lat:
        return False

    if _BUILD_TAG_RE.match(lat):
        cur_build = _extract_build_number(cur)
        lat_build = _extract_build_number(lat)
        if cur_build is not None and lat_build is not None:
            return lat_build > cur_build

    cur_sem = _extract_semver_tuple(cur)
    lat_sem = _extract_semver_tuple(lat)
    if cur_sem is not None and lat_sem is not None:
        max_len = max(len(cur_sem), len(lat_sem))
        cur_padded = cur_sem + (0,) * (max_len - len(cur_sem))
        lat_padded = lat_sem + (0,) * (max_len - len(lat_sem))
        return lat_padded > cur_padded

    return lat.lstrip("v").lower() != cur.lstrip("v").lower()


def _fetch_github_latest_release(repo: str, timeout: float = 12.0) -> dict[str, Any]:
    url = f"https://api.github.com/repos/{repo}/releases/latest"
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "OmniLLm-Updater"}
    with httpx.Client(follow_redirects=True, timeout=timeout) as client:
        resp = client.get(url, headers=headers)
        resp.raise_for_status()
        data = resp.json()
        return data if isinstance(data, dict) else {}


def _fetch_github_release_by_tag(repo: str, tag: str, timeout: float = 15.0) -> dict[str, Any]:
    url = f"https://api.github.com/repos/{repo}/releases/tags/{tag}"
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "OmniLLm-Updater"}
    with httpx.Client(follow_redirects=True, timeout=timeout) as client:
        resp = client.get(url, headers=headers)
        resp.raise_for_status()
        data = resp.json()
        return data if isinstance(data, dict) else {}


def _fetch_pypi_latest_version(pkg: str, timeout: float = 12.0) -> str:
    url = f"https://pypi.org/pypi/{pkg}/json"
    headers = {"Accept": "application/json", "User-Agent": "OmniLLm-Updater"}
    with httpx.Client(follow_redirects=True, timeout=timeout) as client:
        resp = client.get(url, headers=headers)
        resp.raise_for_status()
        data = resp.json()
        if isinstance(data, dict) and isinstance(data.get("info"), dict):
            return str(data["info"].get("version") or "").strip()
        return ""


def _normalize_hash_map(raw: Any) -> dict[str, str]:
    if not isinstance(raw, dict):
        return {}
    out: dict[str, str] = {}
    for name, sha in raw.items():
        if isinstance(name, str) and isinstance(sha, str):
            clean_name = name.strip()
            clean_sha = sha.strip().lower()
            if clean_sha.startswith("sha256:"):
                clean_sha = clean_sha[len("sha256:") :].strip()
            if clean_name and _HEX64_RE.match(clean_sha):
                out[clean_name] = clean_sha
    return out


def verify_signed_engine_manifest(
    manifest_bytes: bytes,
    sig_raw: bytes,
    *,
    repo: str,
    tag: str,
) -> dict[str, str]:
    """Verify an Ed25519-signed engine hash manifest bound to *repo* and *tag*."""
    if not manifest_bytes or not sig_raw or not repo or not tag:
        return {}
    try:
        pk_bytes = base64.b64decode(_get_release_public_key_b64().strip())
        sig_bytes = _decode_ed25519_signature(sig_raw)
    except Exception:
        return {}
    if not verify_ed25519_signature(manifest_bytes, sig_bytes, pk_bytes):
        return {}
    try:
        data = json.loads(manifest_bytes.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    if data.get("repo") == repo and data.get("tag") == tag:
        return _normalize_hash_map(data.get("assets"))
    releases = data.get("releases")
    if isinstance(releases, dict) and isinstance(releases.get(repo), dict):
        return _normalize_hash_map(releases[repo].get(tag))
    return {}


def _resolve_verified_release_hashes(
    repo: str,
    tag: str,
    rel: Optional[dict[str, Any]] = None,
) -> dict[str, str]:
    """Return verified `{asset_name: sha256}` from pinned hashes or an Ed25519-signed manifest."""
    clean_tag = (tag or "").strip()
    if not clean_tag:
        return {}
    pinned = KNOWN_GITHUB_RELEASES.get(repo, {}).get(clean_tag)
    if pinned:
        return _normalize_hash_map(pinned)
    if not isinstance(rel, dict):
        return {}

    by_lower = {
        str(a.get("name") or "").lower(): a
        for a in (rel.get("assets") or [])
        if isinstance(a, dict) and a.get("name")
    }
    for manifest_name in _SIGNED_MANIFEST_NAMES:
        m_asset = by_lower.get(manifest_name)
        s_asset = by_lower.get(f"{manifest_name}.sig")
        if not m_asset or not s_asset:
            continue
        m_url = str(m_asset.get("browser_download_url") or "").strip()
        s_url = str(s_asset.get("browser_download_url") or "").strip()
        if not m_url or not s_url:
            continue
        try:
            with httpx.Client(follow_redirects=True, timeout=15.0) as client:
                mr = client.get(m_url, headers={"User-Agent": "OmniLLm-Updater"})
                mr.raise_for_status()
                sr = client.get(s_url, headers={"User-Agent": "OmniLLm-Updater"})
                sr.raise_for_status()
            verified = verify_signed_engine_manifest(
                mr.content,
                sr.content,
                repo=repo,
                tag=clean_tag,
            )
            if verified:
                return verified
        except Exception:
            continue
    return {}


def _resolve_release_asset_sha256(
    rel: dict[str, Any],
    asset: dict[str, Any],
    pinned_hashes: dict[str, str],
) -> str:
    """Return the verified SHA-256 for *asset* from *pinned_hashes*, or '' if unverified.

    Never trusts unverified GitHub API `asset["digest"]` or unsigned checksum files
    hosted alongside the same release.
    """
    asset_name = str(asset.get("name") or "")
    sha = str((pinned_hashes or {}).get(asset_name) or "").strip()
    if _HEX64_RE.match(sha):
        return sha.lower()
    return ""


def _brew_info_formulae(formulae: list[str], *, run_brew_update: bool = False) -> dict[str, dict[str, Any]]:
    """Query Homebrew formula versions without auto-update noise."""
    if not formulae or shutil.which("brew") is None:
        return {}
    if run_brew_update:
        try:
            subprocess.run(
                ["brew", "update"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=15.0,
                env={**os.environ, "HOMEBREW_NO_ENV_HINTS": "1"},
            )
        except Exception:
            pass
    try:
        res = subprocess.run(
            ["brew", "info", "--json=v2", *formulae],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15.0,
            env={**os.environ, "HOMEBREW_NO_AUTO_UPDATE": "1", "HOMEBREW_NO_ENV_HINTS": "1"},
        )
        data = _extract_json_object(res.stdout or "")
        if not data:
            return {}
        out: dict[str, dict[str, Any]] = {}
        for f in data.get("formulae") or []:
            if isinstance(f, dict) and f.get("name"):
                out[str(f["name"])] = f
        return out
    except Exception:
        return {}


def _score_release_asset(
    asset: dict[str, Any],
    plat: str,
    is_arm: bool,
    prefer_cuda: bool,
    allowed_names: Optional[set[str]] = None,
) -> int:
    raw_name = str(asset.get("name") or "")
    if allowed_names is not None and raw_name not in allowed_names:
        return -1000
    name = raw_name.lower()
    if not (name.endswith(".zip") or name.endswith(".tar.gz") or name.endswith(".tgz")):
        return -1000
    if plat == "windows":
        if "win" not in name and "windows" not in name:
            return -500
        if "arm64" in name and not is_arm:
            return -400
        if is_arm and "arm64" not in name:
            return -300
        score = 50
        if prefer_cuda and ("cudart" in name or "cuda" in name or "cu12" in name or "cu13" in name):
            score += 5 if "cudart" in name else 40
        elif "vulkan" in name:
            score += 20
        elif "cpu" in name or "x64" in name:
            score += 10
        if "llama" in name and "bin" in name:
            score += 30
        return score
    else:
        if "linux" not in name and "ubuntu" not in name:
            return -500
        if is_arm and ("arm64" not in name and "aarch64" not in name):
            return -300
        if not is_arm and ("arm64" in name or "aarch64" in name):
            return -300
        score = 50
        if prefer_cuda and "cuda" in name:
            score += 35
        elif "vulkan" in name:
            score += 20
        if "x64" in name or "x86_64" in name:
            score += 10
        return score


class EngineInstallJob(BaseModel):
    id: str
    engine: EngineId
    action: str = "install"  # install | update
    status: str = "running"  # running | completed | failed
    command_preview: str = ""
    logs: list[str] = Field(default_factory=list)
    binary_path: str = ""
    error: str = ""
    started_at: float = 0.0
    finished_at: Optional[float] = None


class EngineUpdateStatus(BaseModel):
    engine: EngineId
    name: str
    installed: bool = False
    current_version: str = ""
    latest_version: str = ""
    update_available: bool = False
    can_update: bool = False
    method: str = ""
    command_preview: str = ""
    release_url: str = ""
    checked_at: float = 0.0
    error: str = ""
    notes: str = ""


def _has_nvidia_gpu() -> bool:
    return shutil.which("nvidia-smi") is not None


def get_install_catalog(plat: Optional[str] = None) -> list[EngineInstallCatalogItem]:
    """Return platform-appropriate installation instructions/methods for each engine."""
    p = plat or platform_key()
    arch = platform.machine().lower()
    is_arm = arch in ("arm64", "aarch64")

    if p == "windows":
        has_wsl = shutil.which("wsl") is not None
        strata_url, strata_sha = PINNED_STRATA_SCRIPTS["windows"]
        return [
            EngineInstallCatalogItem(
                engine="basalt",
                name="Basalt",
                supported=not is_arm or True,
                method="github_release",
                version=PINNED_BASALT_VERSION,
                command_preview=f"Descargar jesdga95/basalt {PINNED_BASALT_VERSION}, verificar SHA-256 y extraer en data/engines/basalt",
                notes="Requiere GPU NVIDIA Blackwell (CUDA 13).",
            ),
            EngineInstallCatalogItem(
                engine="strata",
                name="Strata",
                supported=True,
                method="script",
                version=PINNED_STRATA_VERSION,
                sha256=strata_sha,
                command_preview=f"Descargar {strata_url}, verificar SHA-256 ({strata_sha[:12]}…) y ejecutar powershell -File install.ps1",
                notes="Instalación oficial verificada sin permisos de administrador.",
            ),
            EngineInstallCatalogItem(
                engine="llamacpp",
                name="llama.cpp",
                supported=True,
                method="github_release",
                version=PINNED_LLAMACPP_VERSION,
                command_preview=f"Descargar ggml-org/llama.cpp {PINNED_LLAMACPP_VERSION}, verificar SHA-256 y extraer en data/engines/llamacpp",
                notes="Incluye llama-server.exe (CUDA si hay NVIDIA o Vulkan/CPU).",
            ),
            EngineInstallCatalogItem(
                engine="vllm",
                name="vLLM",
                supported=has_wsl,
                method="wsl_pip" if has_wsl else "unsupported",
                version=PINNED_VLLM_VERSION,
                command_preview=f"wsl --exec python3 -m venv $HOME/.omnillm-vllm && wsl --exec $HOME/.omnillm-vllm/bin/pip install pip=={PINNED_PIP_VERSION} && wsl --exec $HOME/.omnillm-vllm/bin/pip install --require-hashes -r backend/services/vllm-requirements.lock",
                notes="Se instala dentro de tu distro WSL2 por defecto." if has_wsl else "Instala primero WSL2 (`wsl --install`) para usar vLLM en Windows.",
            ),
            EngineInstallCatalogItem(
                engine="ollama",
                name="Ollama",
                supported=True,
                method="winget",
                version=PINNED_OLLAMA_VERSION,
                command_preview=f"winget install --id Ollama.Ollama --version {PINNED_OLLAMA_VERSION.lstrip('v')} --accept-package-agreements --accept-source-agreements",
                notes="Instalador oficial firmado mediante winget.",
            ),
        ]

    if p == "darwin":
        strata_url, strata_sha = PINNED_STRATA_SCRIPTS["unix"]
        return [
            EngineInstallCatalogItem(
                engine="basalt",
                name="Basalt",
                supported=False,
                method="unsupported",
                command_preview="No disponible en macOS (solo NVIDIA CUDA Windows/Linux)",
                notes="Usa llama.cpp, Ollama o Strata con aceleración Metal en Apple Silicon.",
            ),
            EngineInstallCatalogItem(
                engine="strata",
                name="Strata",
                supported=True,
                method="script",
                version=PINNED_STRATA_VERSION,
                sha256=strata_sha,
                command_preview=f"Descargar {strata_url}, verificar SHA-256 ({strata_sha[:12]}…) y ejecutar sh install.sh",
                notes="Instalación oficial verificada de Strata Terminal.",
            ),
            EngineInstallCatalogItem(
                engine="llamacpp",
                name="llama.cpp",
                supported=True,
                method="brew",
                command_preview="brew install llama.cpp",
                notes="Incluye soporte nativo Metal via Homebrew.",
            ),
            EngineInstallCatalogItem(
                engine="vllm",
                name="vLLM",
                supported=False,
                method="unsupported",
                command_preview="No soportado oficialmente en GPU macOS",
                notes="Recomendado llama.cpp u Ollama con Metal en macOS.",
            ),
            EngineInstallCatalogItem(
                engine="ollama",
                name="Ollama",
                supported=True,
                method="brew",
                command_preview="brew install ollama",
                notes="Instala el CLI/daemon de Ollama con Homebrew.",
            ),
        ]

    # Linux
    strata_url, strata_sha = PINNED_STRATA_SCRIPTS["unix"]
    ollama_url, ollama_sha = PINNED_OLLAMA_LINUX_SCRIPT
    return [
        EngineInstallCatalogItem(
            engine="basalt",
            name="Basalt",
            supported=True,
            method="github_release",
            version=PINNED_BASALT_VERSION,
            command_preview=f"Descargar jesdga95/basalt {PINNED_BASALT_VERSION}, verificar SHA-256 y extraer en data/engines/basalt",
            notes="Requiere GPU NVIDIA Blackwell + glibc 2.38+.",
        ),
        EngineInstallCatalogItem(
            engine="strata",
            name="Strata",
            supported=True,
            method="script",
            version=PINNED_STRATA_VERSION,
            sha256=strata_sha,
            command_preview=f"Descargar {strata_url}, verificar SHA-256 ({strata_sha[:12]}…) y ejecutar sh install.sh",
            notes="Instalación oficial verificada sin root.",
        ),
        EngineInstallCatalogItem(
            engine="llamacpp",
            name="llama.cpp",
            supported=True,
            method="github_release",
            version=PINNED_LLAMACPP_VERSION,
            command_preview=f"Descargar ggml-org/llama.cpp {PINNED_LLAMACPP_VERSION}, verificar SHA-256 y extraer en data/engines/llamacpp",
            notes="Descarga el binario Linux precompilado y lo registra automáticamente.",
        ),
        EngineInstallCatalogItem(
            engine="vllm",
            name="vLLM",
            supported=True,
            method="pip_venv",
            version=PINNED_VLLM_VERSION,
            command_preview=f"python3 -m venv data/engines/vllm-venv && pip install pip=={PINNED_PIP_VERSION} && pip install --require-hashes -r backend/services/vllm-requirements.lock",
            notes="Entorno virtual aislado con hashes verificados en el directorio de datos de OmniLLm.",
        ),
        EngineInstallCatalogItem(
            engine="ollama",
            name="Ollama",
            supported=True,
            method="script",
            version=PINNED_OLLAMA_VERSION,
            sha256=ollama_sha,
            command_preview=f"Descargar {ollama_url}, verificar SHA-256 ({ollama_sha[:12]}…) y ejecutar sh install.sh",
            notes="Instalador oficial fijado y verificado de Ollama para Linux.",
        ),
    ]


class EngineInstallerService:
    """Runs engine installation scripts/downloads asynchronously and updates settings."""

    def __init__(self, store: ConfigStore, on_complete: Optional[Callable[[], None]] = None) -> None:
        self._store = store
        self._on_complete = on_complete
        self._jobs: dict[str, EngineInstallJob] = {}
        self._update_cache: dict[EngineId, EngineUpdateStatus] = {}
        self._lock = threading.Lock()

    def get_cached_updates(self) -> list[EngineUpdateStatus]:
        from backend.engines import ADAPTERS

        settings = self._store.get_settings()
        results: list[EngineUpdateStatus] = []
        with self._lock:
            cached_copy = {k: v.model_copy(deep=True) for k, v in self._update_cache.items()}

        for eid in ENGINE_ORDER:
            if eid in cached_copy:
                results.append(cached_copy[eid])
            else:
                adapter = ADAPTERS[eid]
                eng_status = adapter.detect(settings)
                results.append(
                    EngineUpdateStatus(
                        engine=eid,
                        name=adapter.capability.name,
                        installed=eng_status.installed,
                        current_version=eng_status.version,
                        checked_at=0.0,
                    )
                )
        return results

    def check_updates(self, engine_id: Optional[EngineId] = None) -> list[EngineUpdateStatus]:
        from backend.engines import ADAPTERS

        plat = platform_key()
        settings = self._store.get_settings()
        target_ids: list[EngineId] = [engine_id] if engine_id is not None else list(ENGINE_ORDER)
        statuses: dict[EngineId, EngineStatus] = {eid: ADAPTERS[eid].detect(settings) for eid in target_ids}

        brew_map: dict[str, dict[str, Any]] = {}
        if plat == "darwin":
            formulae: list[str] = []
            if "llamacpp" in target_ids:
                formulae.append("llama.cpp")
            if "ollama" in target_ids:
                formulae.append("ollama")
            if formulae:
                brew_map = _brew_info_formulae(formulae, run_brew_update=True)

        checked: dict[EngineId, EngineUpdateStatus] = {}
        if len(target_ids) == 1:
            eid = target_ids[0]
            checked[eid] = self._check_single_engine_update(statuses[eid], settings, plat, brew_map)
        else:
            with ThreadPoolExecutor(max_workers=len(target_ids)) as pool:
                futures = {
                    pool.submit(self._check_single_engine_update, statuses[eid], settings, plat, brew_map): eid
                    for eid in target_ids
                }
                for fut, eid in futures.items():
                    checked[eid] = fut.result()

        with self._lock:
            for eid, upd in checked.items():
                self._update_cache[eid] = upd.model_copy(deep=True)
            ordered = [self._update_cache[eid].model_copy(deep=True) for eid in target_ids if eid in self._update_cache]
        return ordered

    def _populate_github_release_update(
        self,
        base: EngineUpdateStatus,
        status: EngineStatus,
        *,
        repo: str,
        pinned_version: str,
        supported: bool,
        install_dir_label: str,
    ) -> None:
        rel = _fetch_github_latest_release(repo)
        latest_ver = str(rel.get("tag_name") or "").strip()
        base.latest_version = latest_ver
        base.release_url = str(rel.get("html_url") or base.release_url)
        base.update_available = bool(status.installed and is_newer_engine_version(status.version, latest_ver))
        if not (status.installed and supported):
            base.can_update = False
            base.method = "manual"
            return

        verified_hashes = _resolve_verified_release_hashes(repo, latest_ver, rel)
        if verified_hashes:
            base.can_update = True
            base.method = "github_release"
            base.command_preview = (
                f"Descargar {repo} {latest_ver}, verificar SHA-256 y extraer en {install_dir_label}"
            )
        elif is_newer_engine_version(status.version, pinned_version):
            base.latest_version = pinned_version
            base.release_url = f"https://github.com/{repo}/releases/tag/{pinned_version}"
            base.update_available = True
            base.can_update = True
            base.method = "github_release"
            base.command_preview = (
                f"Descargar {repo} {pinned_version}, verificar SHA-256 y extraer en {install_dir_label}"
            )
        else:
            base.can_update = False
            base.method = "manual"
            if base.update_available and latest_ver:
                base.notes = f"{repo} {latest_ver} no está en la lista de versiones verificadas; actualiza OmniLLm."

    def _check_single_engine_update(
        self,
        status: EngineStatus,
        settings: AppSettings,
        plat: str,
        brew_map: dict[str, dict[str, Any]],
    ) -> EngineUpdateStatus:
        now = time.time()
        base = EngineUpdateStatus(
            engine=status.id,
            name=status.name,
            installed=status.installed,
            current_version=status.version,
            checked_at=now,
        )
        try:
            if status.id == "strata":
                base.release_url = "https://github.com/Niko1221/Strata/releases"
                if status.installed:
                    from backend.engines.strata import _resolve_strata_prefix, _validate_cmd_safe_argv

                    prefix, uses_cmd = _resolve_strata_prefix(Path(status.binary_path))
                    argv = [*prefix, "update", "--check", "--output", "json"]
                    if uses_cmd:
                        _validate_cmd_safe_argv(argv)
                    res = subprocess.run(
                        argv,
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        timeout=20.0,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    )
                    data = _extract_json_object(res.stdout or "")
                    if res.returncode != 0 or not data:
                        err_txt = (res.stderr or res.stdout or f"código {res.returncode}").strip()[-300:]
                        raise RuntimeError(f"strata update --check falló: {err_txt}")

                    engine_info = data.get("engine") or {}
                    control_info = data.get("control") or {}
                    eng_cur = str((engine_info.get("installed") or {}).get("version") or "")
                    eng_off = str((engine_info.get("offered") or {}).get("version") or "")
                    ctrl_cur = str(control_info.get("installed") or "")
                    ctrl_off = str(control_info.get("offered") or "")
                    eng_avail = engine_info.get("status") == "available"
                    ctrl_avail = control_info.get("status") == "available"

                    base.current_version = eng_cur or ctrl_cur or status.version
                    base.latest_version = (
                        (eng_off if eng_avail else "")
                        or (ctrl_off if ctrl_avail else "")
                        or eng_off
                        or ctrl_off
                    )
                    base.update_available = bool(eng_avail or ctrl_avail)
                    base.can_update = True
                    base.method = "strata_update"
                    base.command_preview = "strata update --yes"
                    notes_parts: list[str] = []
                    if eng_avail and eng_cur and eng_off:
                        notes_parts.append(f"Motor {eng_cur} → {eng_off}")
                    if ctrl_avail and ctrl_cur and ctrl_off:
                        notes_parts.append(f"CLI {ctrl_cur} → {ctrl_off}")
                    base.notes = " · ".join(notes_parts)
                else:
                    rel = _fetch_github_latest_release("Niko1221/Strata")
                    base.latest_version = str(rel.get("tag_name") or "").strip()
                    base.release_url = str(rel.get("html_url") or base.release_url)
                    base.can_update = False
                return base

            if status.id == "llamacpp":
                base.release_url = "https://github.com/ggml-org/llama.cpp/releases"
                formula = brew_map.get("llama.cpp") if plat == "darwin" else None
                installed_list = (formula.get("installed") or []) if isinstance(formula, dict) else []
                if formula and installed_list:
                    cur_ver = str((installed_list[-1] or {}).get("version") or status.version).strip()
                    latest_ver = str((formula.get("versions") or {}).get("stable") or "").strip()
                    base.current_version = cur_ver
                    base.latest_version = latest_ver
                    base.update_available = bool(status.installed and is_newer_engine_version(cur_ver, latest_ver))
                    base.can_update = bool(status.installed)
                    base.method = "brew_upgrade"
                    base.command_preview = "brew upgrade llama.cpp"
                else:
                    self._populate_github_release_update(
                        base,
                        status,
                        repo="ggml-org/llama.cpp",
                        pinned_version=PINNED_LLAMACPP_VERSION,
                        supported=plat in ("windows", "linux"),
                        install_dir_label="data/engines/llamacpp",
                    )
                return base

            if status.id == "ollama":
                base.release_url = "https://github.com/ollama/ollama/releases"
                formula = brew_map.get("ollama") if plat == "darwin" else None
                installed_list = (formula.get("installed") or []) if isinstance(formula, dict) else []
                if formula and installed_list:
                    cur_ver = str((installed_list[-1] or {}).get("version") or status.version).strip()
                    latest_ver = str((formula.get("versions") or {}).get("stable") or "").strip()
                    base.current_version = cur_ver
                    base.latest_version = latest_ver
                    base.update_available = bool(status.installed and is_newer_engine_version(cur_ver, latest_ver))
                    base.can_update = bool(status.installed)
                    base.method = "brew_upgrade"
                    base.command_preview = "brew upgrade ollama"
                else:
                    rel = _fetch_github_latest_release("ollama/ollama")
                    latest_ver = str(rel.get("tag_name") or "").strip()
                    base.latest_version = latest_ver
                    base.release_url = str(rel.get("html_url") or base.release_url)
                    base.update_available = bool(status.installed and is_newer_engine_version(status.version, latest_ver))
                    if plat == "windows":
                        base.can_update = bool(status.installed and shutil.which("winget") is not None)
                        base.method = "winget_upgrade"
                        base.command_preview = (
                            "winget upgrade --id Ollama.Ollama --accept-package-agreements --accept-source-agreements"
                        )
                    else:
                        base.can_update = False
                        base.method = "manual"
                        base.notes = "Actualiza desde la app oficial de Ollama o descarga la nueva release desde GitHub."
                return base

            if status.id == "basalt":
                base.release_url = "https://github.com/jesdga95/basalt/releases"
                if plat == "darwin":
                    rel = _fetch_github_latest_release("jesdga95/basalt")
                    latest_ver = str(rel.get("tag_name") or "").strip()
                    base.latest_version = latest_ver
                    base.release_url = str(rel.get("html_url") or base.release_url)
                    base.update_available = bool(status.installed and is_newer_engine_version(status.version, latest_ver))
                    base.can_update = False
                    base.method = "unsupported"
                    base.notes = "No disponible en macOS (solo NVIDIA CUDA Windows/Linux)."
                else:
                    self._populate_github_release_update(
                        base,
                        status,
                        repo="jesdga95/basalt",
                        pinned_version=PINNED_BASALT_VERSION,
                        supported=True,
                        install_dir_label="data/engines/basalt",
                    )
                return base

            if status.id == "vllm":
                base.release_url = "https://pypi.org/project/vllm/"
                pypi_ver = _fetch_pypi_latest_version("vllm")
                locked_ver = _pinned_vllm_version()
                can_lock_upgrade = bool(
                    status.installed and is_newer_engine_version(status.version, locked_ver)
                )
                if plat == "darwin":
                    base.latest_version = pypi_ver or locked_ver
                    base.update_available = bool(
                        status.installed and is_newer_engine_version(status.version, base.latest_version)
                    )
                    base.can_update = False
                    base.method = "unsupported"
                    base.notes = "vLLM no tiene soporte GPU oficial en macOS."
                elif plat == "linux":
                    pip_candidates = [self._store.data_dir / "engines" / "vllm-venv" / "bin" / "pip"]
                    if status.binary_path:
                        pip_candidates.append(Path(status.binary_path).parent / "pip")
                    pip_bin = next((p for p in pip_candidates if p.is_file()), None)
                    if can_lock_upgrade and pip_bin is not None:
                        lock_path = _resolve_vllm_lock_path()
                        base.latest_version = locked_ver
                        base.update_available = True
                        base.can_update = True
                        base.method = "pip_upgrade"
                        base.command_preview = (
                            f"{pip_bin} install --require-hashes --no-deps -r {lock_path}"
                        )
                        if pypi_ver and is_newer_engine_version(locked_ver, pypi_ver):
                            base.notes = (
                                f"Actualiza al lock verificado ({locked_ver}). "
                                f"PyPI tiene {pypi_ver}, aún no incluida en el lock."
                            )
                    else:
                        base.latest_version = pypi_ver or locked_ver
                        base.update_available = bool(
                            status.installed and is_newer_engine_version(status.version, base.latest_version)
                        )
                        base.can_update = False
                        base.method = "manual"
                        base.command_preview = ""
                        if status.installed and not can_lock_upgrade and base.update_available:
                            base.notes = (
                                f"La versión fijada en el lock ({locked_ver}) ya está instalada; "
                                f"{base.latest_version} no está en el lock verificado de OmniLLm."
                            )
                        elif can_lock_upgrade:
                            base.notes = "No se encontró pip en el entorno virtual gestionado de vLLM."
                elif plat == "windows":
                    if can_lock_upgrade and status.wsl_enabled:
                        base.latest_version = locked_ver
                        base.update_available = True
                        base.can_update = True
                        base.method = "wsl_pip_upgrade"
                        base.command_preview = (
                            'wsl --exec "$HOME/.omnillm-vllm/bin/pip" '
                            "install --require-hashes --no-deps -r backend/services/vllm-requirements.lock"
                        )
                        if pypi_ver and is_newer_engine_version(locked_ver, pypi_ver):
                            base.notes = (
                                f"Actualiza al lock verificado ({locked_ver}). "
                                f"PyPI tiene {pypi_ver}, aún no incluida en el lock."
                            )
                    else:
                        base.latest_version = pypi_ver or locked_ver
                        base.update_available = bool(
                            status.installed and is_newer_engine_version(status.version, base.latest_version)
                        )
                        base.can_update = False
                        base.method = "manual"
                        base.command_preview = ""
                        if status.installed and not can_lock_upgrade and base.update_available:
                            base.notes = (
                                f"La versión fijada en el lock ({locked_ver}) ya está instalada; "
                                f"{base.latest_version} no está en el lock verificado de OmniLLm."
                            )
                        elif can_lock_upgrade:
                            base.notes = "Habilita WSL2 para actualizar vLLM desde el lock verificado."
                return base
        except Exception as exc:
            base.error = str(exc)[:300]
        return base

    def start_update(self, engine_id: EngineId) -> EngineInstallJob:
        plat = platform_key()
        with self._lock:
            cached = self._update_cache.get(engine_id)
            upd = cached.model_copy(deep=True) if cached is not None else None
        if upd is None:
            upd = self.check_updates(engine_id)[0]

        if not upd.installed:
            raise ValueError(f"{upd.name} no está instalado. Instálalo primero.")
        if not upd.can_update:
            detail = upd.notes or f"Actualización automática no disponible para {upd.name} en {plat}."
            raise ValueError(detail)

        with self._lock:
            for existing in self._jobs.values():
                if existing.engine == engine_id and existing.status == "running":
                    return existing.model_copy(deep=True)

            target_ver = upd.latest_version or "nueva versión"
            job = EngineInstallJob(
                id=uuid.uuid4().hex[:10],
                engine=engine_id,
                action="update",
                status="running",
                command_preview=upd.command_preview,
                logs=[f"[updater] Iniciando actualización de {upd.name} ({upd.current_version or '?'} → {target_ver})..."],
                started_at=time.time(),
            )
            self._jobs[job.id] = job

        t = threading.Thread(target=self._run_update_job, args=(job.id, upd, plat), daemon=True)
        t.start()
        return job.model_copy(deep=True)

    def list_jobs(self) -> list[EngineInstallJob]:
        with self._lock:
            jobs = [j.model_copy(deep=True) for j in self._jobs.values()]
        jobs.sort(key=lambda j: j.started_at, reverse=True)
        return jobs

    def start_install(self, engine_id: EngineId) -> EngineInstallJob:
        plat = platform_key()
        item = next((c for c in get_install_catalog(plat) if c.engine == engine_id), None)
        if item is None or not item.supported:
            detail = item.notes if item else f"Motor {engine_id} no soportado en {plat}"
            raise ValueError(detail or f"Instalación automática no disponible para {engine_id} en {plat}")

        with self._lock:
            for existing in self._jobs.values():
                if existing.engine == engine_id and existing.status == "running":
                    return existing.model_copy(deep=True)

            job = EngineInstallJob(
                id=uuid.uuid4().hex[:10],
                engine=engine_id,
                status="running",
                command_preview=item.command_preview,
                logs=[f"[installer] Iniciando instalación de {item.name} ({plat})..."],
                started_at=time.time(),
            )
            self._jobs[job.id] = job

        t = threading.Thread(target=self._run_job, args=(job.id, item, plat), daemon=True)
        t.start()
        return job.model_copy(deep=True)

    def _append_log(self, job_id: str, line: str) -> None:
        clean = line.rstrip()
        if not clean:
            return
        with self._lock:
            job = self._jobs.get(job_id)
            if job is not None:
                job.logs.append(clean)
                if len(job.logs) > 400:
                    job.logs = job.logs[-400:]

    def _run_subprocess(self, job_id: str, argv: list[str], cwd: Optional[Path] = None) -> int:
        self._append_log(job_id, f"$ {' '.join(argv)}")
        popen_kwargs: dict[str, Any] = {
            "stdout": subprocess.PIPE,
            "stderr": subprocess.STDOUT,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
            "bufsize": 1,
        }
        if cwd is not None:
            popen_kwargs["cwd"] = str(cwd)
        if os.name == "nt":
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.Popen(argv, **popen_kwargs)
        if proc.stdout is not None:
            for line in iter(proc.stdout.readline, ""):
                self._append_log(job_id, line)
        return proc.wait()

    def _download_verified_file(
        self,
        job_id: str,
        url: str,
        dest: Path,
        expected_sha256: str,
    ) -> Path:
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_suffix(dest.suffix + ".part")
        headers = {"Accept": "application/octet-stream", "User-Agent": "OmniLLm-Installer"}
        self._append_log(job_id, f"[installer] Descargando {dest.name} desde {url}...")

        with httpx.Client(
            follow_redirects=True,
            timeout=httpx.Timeout(connect=10.0, read=300.0, write=30.0, pool=10.0),
        ) as client:
            with client.stream("GET", url, headers=headers) as resp:
                resp.raise_for_status()
                total = int(resp.headers.get("content-length") or 0)
                downloaded = 0
                last_pct = -10
                with part.open("wb") as fh:
                    for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                        fh.write(chunk)
                        downloaded += len(chunk)
                        if total > 0:
                            pct = int((downloaded * 100) / total)
                            if pct >= last_pct + 20:
                                last_pct = pct
                                self._append_log(
                                    job_id,
                                    f"[installer] Progreso descarga: {pct}% ({downloaded // (1024 * 1024)} MiB)",
                                )

        actual = verify_file_sha256(part, expected_sha256)
        self._append_log(job_id, f"[installer] SHA-256 verificado ({dest.name}): {actual}")
        part.replace(dest)
        return dest

    def _download_github_release_engine(
        self,
        job_id: str,
        repo: str,
        tag: str,
        expected_hashes: dict[str, str],
        engine_dir: Path,
        binary_names: tuple[str, ...],
        plat: str,
        prefer_cuda: bool = False,
    ) -> str:
        api_url = f"https://api.github.com/repos/{repo}/releases/tags/{tag}"
        self._append_log(job_id, f"[installer] Consultando release fijado {tag} en {api_url}...")
        headers = {"Accept": "application/vnd.github+json", "User-Agent": "OmniLLm-Installer"}
        with httpx.Client(follow_redirects=True, timeout=30.0) as client:
            r = client.get(api_url, headers=headers)
            r.raise_for_status()
            rel = r.json()

        assets = rel.get("assets") or []
        self._append_log(job_id, f"[installer] Release encontrado: {tag} ({len(assets)} archivos)")

        arch = platform.machine().lower()
        is_arm = arch in ("arm64", "aarch64")
        allowed = set(expected_hashes.keys())
        ranked = sorted(
            assets,
            key=lambda a: _score_release_asset(a, plat, is_arm, prefer_cuda, allowed_names=allowed),
            reverse=True,
        )
        chosen = (
            ranked[0]
            if ranked and _score_release_asset(ranked[0], plat, is_arm, prefer_cuda, allowed_names=allowed) > 0
            else None
        )
        if chosen is None:
            raise RuntimeError(
                f"No se encontró un paquete precompilado verificado para {plat}/{arch} en {repo} ({tag})."
            )

        dl_url = str(chosen["browser_download_url"])
        asset_name = str(chosen["name"])
        engine_dir.mkdir(parents=True, exist_ok=True)
        archive_path = engine_dir / asset_name
        self._download_verified_file(job_id, dl_url, archive_path, expected_hashes[asset_name])

        self._append_log(job_id, f"[installer] Extrayendo {asset_name} en {engine_dir}...")
        if asset_name.lower().endswith(".zip"):
            with zipfile.ZipFile(archive_path, "r") as zf:
                zf.extractall(engine_dir)
        else:
            with tarfile.open(archive_path, "r:gz") as tf:
                # filter="data" rejects absolute paths, `..` and links that leave engine_dir
                tf.extractall(engine_dir, filter="data")
        try:
            archive_path.unlink()
        except OSError:
            pass

        for target_name in binary_names:
            for candidate in engine_dir.rglob(target_name):
                if candidate.is_file():
                    if os.name != "nt":
                        try:
                            candidate.chmod(candidate.stat().st_mode | 0o755)
                        except OSError:
                            pass
                    return str(candidate)
        raise RuntimeError(f"Archivo extraído en {engine_dir}, pero no se encontró {binary_names[0]}.")

    def _run_job(self, job_id: str, item: EngineInstallCatalogItem, plat: str) -> None:
        engines_root = self._store.data_dir / "engines"
        engines_root.mkdir(parents=True, exist_ok=True)
        downloads_dir = engines_root / "_downloads"
        found_bin = ""

        try:
            if item.engine == "strata":
                if plat == "windows":
                    url, expected_sha = PINNED_STRATA_SCRIPTS["windows"]
                    script_path = self._download_verified_file(
                        job_id,
                        url,
                        downloads_dir / f"strata-{PINNED_STRATA_VERSION}-install.ps1",
                        expected_sha,
                    )
                    rc = self._run_subprocess(
                        job_id,
                        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script_path)],
                    )
                else:
                    url, expected_sha = PINNED_STRATA_SCRIPTS["unix"]
                    script_path = self._download_verified_file(
                        job_id,
                        url,
                        downloads_dir / f"strata-{PINNED_STRATA_VERSION}-install.sh",
                        expected_sha,
                    )
                    rc = self._run_subprocess(job_id, ["sh", str(script_path)])
                if rc != 0:
                    raise RuntimeError(f"El instalador de Strata terminó con código {rc}")

            elif item.engine == "ollama":
                if plat == "windows":
                    rc = self._run_subprocess(
                        job_id,
                        [
                            "winget",
                            "install",
                            "--id",
                            "Ollama.Ollama",
                            "--version",
                            PINNED_OLLAMA_VERSION.lstrip("v"),
                            "--accept-package-agreements",
                            "--accept-source-agreements",
                            "--silent",
                        ],
                    )
                elif plat == "darwin":
                    rc = self._run_subprocess(job_id, ["brew", "install", "ollama"])
                else:
                    url, expected_sha = PINNED_OLLAMA_LINUX_SCRIPT
                    script_path = self._download_verified_file(
                        job_id,
                        url,
                        downloads_dir / f"ollama-{PINNED_OLLAMA_VERSION}-install.sh",
                        expected_sha,
                    )
                    rc = self._run_subprocess(job_id, ["sh", str(script_path)])
                if rc != 0:
                    raise RuntimeError(f"La instalación de Ollama falló con código {rc}")

            elif item.engine == "llamacpp":
                if plat == "darwin":
                    rc = self._run_subprocess(job_id, ["brew", "install", "llama.cpp"])
                    if rc != 0:
                        raise RuntimeError(f"brew install llama.cpp falló con código {rc}")
                else:
                    bins = ("llama-server.exe",) if plat == "windows" else ("llama-server",)
                    found_bin = self._download_github_release_engine(
                        job_id,
                        "ggml-org/llama.cpp",
                        PINNED_LLAMACPP_VERSION,
                        PINNED_LLAMACPP_SHA256,
                        engines_root / "llamacpp",
                        bins,
                        plat,
                        prefer_cuda=_has_nvidia_gpu(),
                    )

            elif item.engine == "basalt":
                bins = ("basalt.exe",) if plat == "windows" else ("basalt",)
                found_bin = self._download_github_release_engine(
                    job_id,
                    "jesdga95/basalt",
                    PINNED_BASALT_VERSION,
                    PINNED_BASALT_SHA256,
                    engines_root / "basalt",
                    bins,
                    plat,
                    prefer_cuda=True,
                )

            elif item.engine == "vllm":
                lock_path = _resolve_vllm_lock_path()
                if plat == "windows":
                    wsl_lock = windows_to_wsl_path(str(lock_path))
                    rc = self._run_subprocess(
                        job_id,
                        ["wsl", "--exec", "sh", "-c", 'python3 -m venv "$HOME/.omnillm-vllm"'],
                    )
                    if rc != 0:
                        raise RuntimeError(f"La creación del entorno vLLM en WSL2 falló con código {rc}")
                    rc = self._run_subprocess(
                        job_id,
                        [
                            "wsl",
                            "--exec",
                            "sh",
                            "-c",
                            f'"$HOME/.omnillm-vllm/bin/pip" install "pip=={PINNED_PIP_VERSION}"',
                        ],
                    )
                    if rc != 0:
                        raise RuntimeError(f"La instalación de pip en WSL2 falló con código {rc}")
                    rc = self._run_subprocess(
                        job_id,
                        [
                            "wsl",
                            "--exec",
                            "sh",
                            "-c",
                            '"$HOME/.omnillm-vllm/bin/pip" install --require-hashes -r "$1"',
                            "--",
                            wsl_lock,
                        ],
                    )
                    if rc != 0:
                        raise RuntimeError(f"La instalación de vLLM en WSL2 falló con código {rc}")
                    s = self._store.get_settings()
                    s.vllm_use_wsl = True
                    s.vllm_wsl_python = "$HOME/.omnillm-vllm/bin/vllm"
                    self._store.save_settings(s)
                    found_bin = "wsl:$HOME/.omnillm-vllm/bin/vllm"
                else:
                    venv_dir = engines_root / "vllm-venv"
                    rc = self._run_subprocess(job_id, [sys.executable, "-m", "venv", str(venv_dir)])
                    if rc != 0:
                        raise RuntimeError(f"No se pudo crear el entorno virtual para vLLM (código {rc})")
                    pip_bin = venv_dir / "bin" / "pip"
                    rc = self._run_subprocess(
                        job_id,
                        [str(pip_bin), "install", f"pip=={PINNED_PIP_VERSION}"],
                    )
                    if rc != 0:
                        raise RuntimeError(f"pip install pip=={PINNED_PIP_VERSION} falló con código {rc}")
                    rc = self._run_subprocess(
                        job_id,
                        [str(pip_bin), "install", "--require-hashes", "-r", str(lock_path)],
                    )
                    if rc != 0:
                        raise RuntimeError(f"pip install vllm (--require-hashes) falló con código {rc}")
                    vllm_bin = venv_dir / "bin" / "vllm"
                    if vllm_bin.exists():
                        found_bin = str(vllm_bin)

            # Auto-discover binary and persist in settings
            detected = detect_default_engine_paths(data_dir=self._store.data_dir)
            resolved = found_bin or detected.get(item.engine, "")
            if resolved and not resolved.startswith("wsl:"):
                settings = self._store.get_settings()
                settings.engine_paths[item.engine] = resolved
                self._store.save_settings(settings)

            self._append_log(
                job_id,
                f"[installer] Instalación completada. Binario: {resolved or 'detectado en PATH'}",
            )
            with self._lock:
                job = self._jobs[job_id]
                job.status = "completed"
                job.binary_path = resolved
                job.finished_at = time.time()
            if self._on_complete is not None:
                try:
                    self._on_complete()
                except Exception:
                    pass
        except Exception as exc:
            err = str(exc)
            self._append_log(job_id, f"[installer] ERROR: {err}")
            with self._lock:
                job = self._jobs[job_id]
                job.status = "failed"
                job.error = err
                job.finished_at = time.time()

    def _run_update_job(self, job_id: str, status: EngineUpdateStatus, plat: str) -> None:
        from backend.engines import ADAPTERS

        engines_root = self._store.data_dir / "engines"
        engines_root.mkdir(parents=True, exist_ok=True)
        found_bin = ""

        try:
            settings = self._store.get_settings()
            eng_status = ADAPTERS[status.engine].detect(settings)

            if status.method == "strata_update":
                from backend.engines.strata import _resolve_strata_prefix, _validate_cmd_safe_argv

                raw_exe = (eng_status.binary_path or settings.engine_paths.get("strata", "")).strip()
                if not raw_exe:
                    raise RuntimeError("No se encontró el binario de Strata.")
                prefix, uses_cmd = _resolve_strata_prefix(Path(raw_exe))
                argv = [*prefix, "update", "--yes"]
                if uses_cmd:
                    _validate_cmd_safe_argv(argv)
                rc = self._run_subprocess(job_id, argv)
                if rc != 0:
                    raise RuntimeError(f"strata update --yes falló con código {rc}")

            elif status.method == "brew_upgrade":
                formula = "llama.cpp" if status.engine == "llamacpp" else "ollama"
                rc = self._run_subprocess(job_id, ["brew", "upgrade", formula])
                if rc != 0:
                    raise RuntimeError(f"brew upgrade {formula} falló con código {rc}")

            elif status.method == "winget_upgrade":
                rc = self._run_subprocess(
                    job_id,
                    [
                        "winget",
                        "upgrade",
                        "--id",
                        "Ollama.Ollama",
                        "--accept-package-agreements",
                        "--accept-source-agreements",
                        "--silent",
                    ],
                )
                if rc != 0:
                    raise RuntimeError(f"winget upgrade Ollama.Ollama falló con código {rc}")

            elif status.method == "github_release":
                if status.engine == "llamacpp":
                    repo = "ggml-org/llama.cpp"
                    bins = ("llama-server.exe",) if plat == "windows" else ("llama-server",)
                    prefer_cuda = _has_nvidia_gpu()
                elif status.engine == "basalt":
                    repo = "jesdga95/basalt"
                    bins = ("basalt.exe",) if plat == "windows" else ("basalt",)
                    prefer_cuda = True
                else:
                    raise RuntimeError(f"Actualización por GitHub Release no soportada para {status.engine}.")

                target_tag = (status.latest_version or "").strip()
                rel = (
                    _fetch_github_release_by_tag(repo, target_tag)
                    if target_tag
                    else _fetch_github_latest_release(repo)
                )
                effective_tag = str(rel.get("tag_name") or target_tag).strip()
                pinned_hashes = _resolve_verified_release_hashes(repo, effective_tag, rel)
                if not pinned_hashes:
                    raise RuntimeError(
                        f"{repo} {effective_tag or '(sin tag)'} no está en la lista de versiones verificadas "
                        "(sin SHA-256 fijado ni manifiesto firmado); actualiza OmniLLm."
                    )

                assets = rel.get("assets") or []
                arch = platform.machine().lower()
                is_arm = arch in ("arm64", "aarch64")
                allowed = set(pinned_hashes.keys())
                ranked = sorted(
                    assets,
                    key=lambda a: _score_release_asset(a, plat, is_arm, prefer_cuda, allowed_names=allowed),
                    reverse=True,
                )
                chosen = (
                    ranked[0]
                    if ranked and _score_release_asset(ranked[0], plat, is_arm, prefer_cuda, allowed_names=allowed) > 0
                    else None
                )
                if chosen is None:
                    raise RuntimeError(
                        f"No se encontró un paquete compatible para {plat}/{arch} en {repo} ({effective_tag})."
                    )
                asset_name = str(chosen["name"])
                expected_sha = _resolve_release_asset_sha256(rel, chosen, pinned_hashes)
                if not expected_sha:
                    raise RuntimeError(
                        f"No se encontró SHA-256 verificado para {asset_name} en {repo}. "
                        "Actualización cancelada por seguridad."
                    )
                engine_dir = engines_root / status.engine
                engine_dir.mkdir(parents=True, exist_ok=True)
                archive_path = engine_dir / asset_name
                self._download_verified_file(job_id, str(chosen["browser_download_url"]), archive_path, expected_sha)
                self._append_log(job_id, f"[updater] Extrayendo {asset_name} en {engine_dir}...")
                if asset_name.lower().endswith(".zip"):
                    with zipfile.ZipFile(archive_path, "r") as zf:
                        zf.extractall(engine_dir)
                else:
                    with tarfile.open(archive_path, "r:gz") as tf:
                        tf.extractall(engine_dir, filter="data")
                try:
                    archive_path.unlink()
                except OSError:
                    pass
                for target_name in bins:
                    for candidate in engine_dir.rglob(target_name):
                        if candidate.is_file():
                            if os.name != "nt":
                                try:
                                    candidate.chmod(candidate.stat().st_mode | 0o755)
                                except OSError:
                                    pass
                            found_bin = str(candidate)
                            break
                    if found_bin:
                        break
                if not found_bin:
                    raise RuntimeError(f"Archivo extraído en {engine_dir}, pero no se encontró {bins[0]}.")

            elif status.method == "pip_upgrade":
                lock_path = _resolve_vllm_lock_path()
                pip_candidates = [engines_root / "vllm-venv" / "bin" / "pip"]
                if eng_status.binary_path:
                    pip_candidates.append(Path(eng_status.binary_path).parent / "pip")
                pip_bin = next((p for p in pip_candidates if p.is_file()), None)
                if pip_bin is None:
                    raise RuntimeError("No se encontró pip en el entorno virtual de vLLM.")
                rc = self._run_subprocess(
                    job_id,
                    [str(pip_bin), "install", "--require-hashes", "--no-deps", "-r", str(lock_path)],
                )
                if rc != 0:
                    raise RuntimeError(f"pip install vllm (--require-hashes) falló con código {rc}")
                vllm_bin = pip_bin.parent / "vllm"
                if vllm_bin.exists():
                    found_bin = str(vllm_bin)

            elif status.method == "wsl_pip_upgrade":
                lock_path = _resolve_vllm_lock_path()
                wsl_lock = windows_to_wsl_path(str(lock_path))
                rc = self._run_subprocess(
                    job_id,
                    [
                        "wsl",
                        "--exec",
                        "sh",
                        "-c",
                        '"$HOME/.omnillm-vllm/bin/pip" install --require-hashes --no-deps -r "$1"',
                        "--",
                        wsl_lock,
                    ],
                )
                if rc != 0:
                    raise RuntimeError(f"Actualización de vLLM en WSL2 falló con código {rc}")
                found_bin = "wsl:$HOME/.omnillm-vllm/bin/vllm"

            else:
                raise RuntimeError(f"Método de actualización desconocido: {status.method}")

            detected = detect_default_engine_paths(data_dir=self._store.data_dir)
            resolved = found_bin or eng_status.binary_path or detected.get(status.engine, "")
            if resolved and not resolved.startswith("wsl:"):
                cur_settings = self._store.get_settings()
                cur_settings.engine_paths[status.engine] = resolved
                self._store.save_settings(cur_settings)

            self._append_log(
                job_id,
                f"[updater] Actualización completada. Binario: {resolved or 'detectado en PATH'}",
            )
            with self._lock:
                job = self._jobs[job_id]
                job.status = "completed"
                job.binary_path = resolved
                job.finished_at = time.time()

            if self._on_complete is not None:
                try:
                    self._on_complete()
                except Exception:
                    pass
            try:
                self.check_updates(status.engine)
            except Exception:
                pass
        except Exception as exc:
            err = str(exc)
            self._append_log(job_id, f"[updater] ERROR: {err}")
            with self._lock:
                job = self._jobs[job_id]
                job.status = "failed"
                job.error = err
                job.finished_at = time.time()
