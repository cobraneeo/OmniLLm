import base64
import hashlib
import io
import json
import os
import subprocess
import tarfile
import time
from pathlib import Path

from fastapi.testclient import TestClient

import backend.harness_loader as harness_loader

from backend.config_store import ConfigStore
from backend.engines.ollama import OllamaAdapter
from backend.main import create_app
from backend.models import AppSettings, ServerState
from backend.services import engine_installer
from backend.services.engine_installer import (
    EngineInstallerService,
    EngineUpdateStatus,
    is_newer_engine_version,
)


def _touch_exe(path: Path) -> Path:
    path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    os.chmod(path, 0o755)
    return path


def _wait_job(svc: EngineInstallerService, job_id: str, timeout: float = 3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        cur = next((j for j in svc.list_jobs() if j.id == job_id), None)
        if cur and cur.status != "running":
            return cur
        time.sleep(0.02)
    return next((j for j in svc.list_jobs() if j.id == job_id), None)


def test_is_newer_engine_version():
    assert is_newer_engine_version("0.1.73", "0.1.85") is True
    assert is_newer_engine_version("0.1.85", "0.1.85") is False
    assert is_newer_engine_version("0.2.0", "0.1.99") is False
    assert is_newer_engine_version("1.0.0", "1.2.0") is True
    assert is_newer_engine_version("0.31.1", "0.40.25") is True
    assert is_newer_engine_version("v0.7.3", "v0.8.0") is True
    assert is_newer_engine_version("version: 1.0.0 (build 12359, commit abc)", "b13171") is True
    assert is_newer_engine_version("version: 1.0.0 (build 13500, commit abc)", "b13171") is False
    assert is_newer_engine_version("", "1.0.0") is False
    assert is_newer_engine_version("1.0.0", "") is False


def test_ollama_detect_extracts_clean_version_from_warning(monkeypatch, tmp_path: Path):
    exe = _touch_exe(tmp_path / "ollama")
    from backend.engines import ollama as ollama_mod

    def fake_run(argv, **kwargs):
        return subprocess.CompletedProcess(
            argv,
            0,
            stdout="Warning: could not connect to a running Ollama instance\nWarning: client version is 0.31.1\n",
            stderr="",
        )

    monkeypatch.setattr(ollama_mod.subprocess, "run", fake_run)
    status = OllamaAdapter().detect(AppSettings(engine_paths={"ollama": str(exe)}))
    assert status.installed is True
    assert status.version == "0.31.1"


def test_check_updates_strata_and_homebrew(monkeypatch, tmp_path: Path):
    strata_bin = _touch_exe(tmp_path / "strata")
    llama_bin = _touch_exe(tmp_path / "llama-server")
    ollama_bin = _touch_exe(tmp_path / "ollama")

    store = ConfigStore(tmp_path / "data")
    s = store.get_settings()
    s.engine_paths = {
        "basalt": "",
        "strata": str(strata_bin),
        "llamacpp": str(llama_bin),
        "vllm": "",
        "ollama": str(ollama_bin),
    }
    store.save_settings(s)

    svc = EngineInstallerService(store)

    strata_json = {
        "ok": True,
        "engine": {
            "installed": {"version": "0.1.73"},
            "offered": {"version": "0.1.85"},
            "status": "available",
        },
        "control": {
            "installed": "0.1.68",
            "offered": "0.1.85",
            "status": "available",
        },
    }
    brew_json = {
        "formulae": [
            {
                "name": "llama.cpp",
                "installed": [{"version": "1.0.0"}],
                "versions": {"stable": "1.2.0"},
            },
            {
                "name": "ollama",
                "installed": [{"version": "0.31.1"}],
                "versions": {"stable": "0.40.25"},
            },
        ]
    }

    monkeypatch.setattr(engine_installer, "platform_key", lambda: "darwin")
    monkeypatch.setattr(
        engine_installer,
        "_brew_info_formulae",
        lambda formulae, run_brew_update=False: {f["name"]: f for f in brew_json["formulae"]},
    )

    def fake_run(argv, **kwargs):
        if argv[0] == str(strata_bin) and "update" in argv and "--check" in argv:
            return subprocess.CompletedProcess(argv, 0, stdout=json.dumps(strata_json), stderr="")
        return subprocess.CompletedProcess(argv, 0, stdout="version: 1.0.0 (build 12359)\n", stderr="")

    monkeypatch.setattr(engine_installer.subprocess, "run", fake_run)
    monkeypatch.setattr(
        engine_installer,
        "_fetch_github_latest_release",
        lambda repo: {"tag_name": "v0.8.0", "html_url": f"https://github.com/{repo}/releases/tag/v0.8.0"},
    )
    monkeypatch.setattr(engine_installer, "_fetch_pypi_latest_version", lambda pkg: "0.40.0")

    results = svc.check_updates()
    by_eng = {r.engine: r for r in results}

    assert by_eng["strata"].update_available is True
    assert by_eng["strata"].current_version == "0.1.73"
    assert by_eng["strata"].latest_version == "0.1.85"
    assert by_eng["strata"].can_update is True
    assert by_eng["strata"].method == "strata_update"

    assert by_eng["llamacpp"].update_available is True
    assert by_eng["llamacpp"].current_version == "1.0.0"
    assert by_eng["llamacpp"].latest_version == "1.2.0"
    assert by_eng["llamacpp"].can_update is True
    assert by_eng["llamacpp"].method == "brew_upgrade"

    assert by_eng["ollama"].update_available is True
    assert by_eng["ollama"].current_version == "0.31.1"
    assert by_eng["ollama"].latest_version == "0.40.25"
    assert by_eng["ollama"].can_update is True
    assert by_eng["ollama"].method == "brew_upgrade"

    assert by_eng["basalt"].can_update is False
    assert by_eng["vllm"].can_update is False


def test_check_updates_windows_github_and_linux_pypi(monkeypatch, tmp_path: Path):
    basalt_bin = _touch_exe(tmp_path / "basalt")
    vllm_dir = tmp_path / "data" / "engines" / "vllm-venv" / "bin"
    vllm_dir.mkdir(parents=True)
    vllm_bin = _touch_exe(vllm_dir / "vllm")
    _touch_exe(vllm_dir / "pip")

    store = ConfigStore(tmp_path / "data")
    s = store.get_settings()
    s.engine_paths = {"basalt": str(basalt_bin), "vllm": str(vllm_bin)}
    store.save_settings(s)

    from backend.engines import basalt as basalt_mod
    from backend.engines import vllm as vllm_mod

    monkeypatch.setattr(basalt_mod, "run_version_probe", lambda argv, timeout=3.0: "basalt v0.7.3")
    monkeypatch.setattr(vllm_mod, "run_version_probe", lambda argv, timeout=3.0: "0.35.0")
    monkeypatch.setattr(engine_installer, "platform_key", lambda: "linux")
    monkeypatch.setattr(
        engine_installer,
        "_fetch_github_latest_release",
        lambda repo: {"tag_name": "v0.8.1", "html_url": f"https://github.com/{repo}/releases/tag/v0.8.1"},
    )
    monkeypatch.setattr(engine_installer, "_fetch_pypi_latest_version", lambda pkg: "0.36.0")

    svc = EngineInstallerService(store)
    basalt_upd = svc.check_updates("basalt")[0]
    assert basalt_upd.update_available is True
    assert basalt_upd.latest_version == "v0.8.1"
    assert basalt_upd.method == "manual"
    assert basalt_upd.can_update is False
    assert "verificadas" in basalt_upd.notes

    vllm_upd = svc.check_updates("vllm")[0]
    assert vllm_upd.update_available is True
    assert vllm_upd.latest_version == "0.36.0"
    assert vllm_upd.method == "manual"
    assert vllm_upd.can_update is False
    assert vllm_upd.command_preview == ""


def test_vllm_update_preview_only_offers_locked_version(monkeypatch, tmp_path: Path):
    vllm_dir = tmp_path / "data" / "engines" / "vllm-venv" / "bin"
    vllm_dir.mkdir(parents=True)
    vllm_bin = _touch_exe(vllm_dir / "vllm")
    _touch_exe(vllm_dir / "pip")

    store = ConfigStore(tmp_path / "data")
    s = store.get_settings()
    s.engine_paths = {"vllm": str(vllm_bin)}
    s.vllm_use_wsl = True
    s.vllm_wsl_python = "$HOME/.omnillm-vllm/bin/vllm"
    store.save_settings(s)

    from backend.engines import vllm as vllm_mod

    monkeypatch.setattr(engine_installer, "_fetch_pypi_latest_version", lambda pkg: "0.36.0")
    svc = EngineInstallerService(store)

    # Installed version older than lock (0.35.0): preview targets lock only, with --require-hashes
    monkeypatch.setattr(vllm_mod, "run_version_probe", lambda argv, timeout=3.0: "0.34.0")
    monkeypatch.setattr(engine_installer, "platform_key", lambda: "linux")
    lin_upd = svc.check_updates("vllm")[0]
    assert lin_upd.update_available is True
    assert lin_upd.latest_version == "0.35.0"
    assert lin_upd.can_update is True
    assert lin_upd.method == "pip_upgrade"
    assert "--require-hashes" in lin_upd.command_preview
    assert "--no-deps" in lin_upd.command_preview
    assert "vllm-requirements.lock" in lin_upd.command_preview
    assert "--upgrade" not in lin_upd.command_preview

    # Windows WSL with older version than lock
    from backend.models import EngineStatus

    monkeypatch.setattr(engine_installer, "platform_key", lambda: "windows")
    monkeypatch.setattr(
        vllm_mod.VllmAdapter,
        "detect",
        lambda self, settings: EngineStatus(
            id="vllm",
            name="vLLM",
            installed=True,
            version="0.34.0",
            wsl_enabled=True,
            binary_path="wsl:$HOME/.omnillm-vllm/bin/vllm",
            capability=self.capability,
        ),
    )
    win_upd = svc.check_updates("vllm")[0]
    assert win_upd.update_available is True
    assert win_upd.latest_version == "0.35.0"
    assert win_upd.can_update is True
    assert win_upd.method == "wsl_pip_upgrade"
    assert "--require-hashes" in win_upd.command_preview
    assert "--no-deps" in win_upd.command_preview
    assert "vllm-requirements.lock" in win_upd.command_preview
    assert "--upgrade" not in win_upd.command_preview

    # Installed version already equals lock (0.35.0): must NOT offer update to unlocked 0.36.0
    monkeypatch.setattr(
        vllm_mod.VllmAdapter,
        "detect",
        lambda self, settings: EngineStatus(
            id="vllm",
            name="vLLM",
            installed=True,
            version="0.35.0",
            wsl_enabled=True,
            binary_path="wsl:$HOME/.omnillm-vllm/bin/vllm",
            capability=self.capability,
        ),
    )
    win_locked = svc.check_updates("vllm")[0]
    assert win_locked.can_update is False
    assert win_locked.command_preview == ""

    monkeypatch.undo()
    monkeypatch.setattr(engine_installer, "_fetch_pypi_latest_version", lambda pkg: "0.36.0")
    monkeypatch.setattr(vllm_mod, "run_version_probe", lambda argv, timeout=3.0: "0.35.0")
    monkeypatch.setattr(engine_installer, "platform_key", lambda: "linux")
    lin_locked = svc.check_updates("vllm")[0]
    assert lin_locked.can_update is False
    assert lin_locked.command_preview == ""


def test_vllm_start_update_local_and_wsl_use_require_hashes_lock(monkeypatch, tmp_path: Path):
    vllm_dir = tmp_path / "data" / "engines" / "vllm-venv" / "bin"
    vllm_dir.mkdir(parents=True)
    vllm_bin = _touch_exe(vllm_dir / "vllm")
    pip_bin = _touch_exe(vllm_dir / "pip")

    store = ConfigStore(tmp_path / "data")
    s = store.get_settings()
    s.engine_paths = {"vllm": str(vllm_bin)}
    s.vllm_use_wsl = True
    s.vllm_wsl_python = "$HOME/.omnillm-vllm/bin/vllm"
    store.save_settings(s)

    from backend.engines import vllm as vllm_mod

    monkeypatch.setattr(engine_installer, "_fetch_pypi_latest_version", lambda pkg: "0.36.0")
    svc = EngineInstallerService(store)

    ran_cmds: list[list[str]] = []

    def fake_run_sub(job_id: str, argv: list[str], cwd=None) -> int:
        ran_cmds.append(list(argv))
        return 0

    monkeypatch.setattr(svc, "_run_subprocess", fake_run_sub)

    # Local Linux venv update
    monkeypatch.setattr(engine_installer, "platform_key", lambda: "linux")
    monkeypatch.setattr(vllm_mod, "run_version_probe", lambda argv, timeout=3.0: "0.34.0")
    svc.check_updates("vllm")
    job_lin = svc.start_update("vllm")
    done_lin = _wait_job(svc, job_lin.id)
    assert done_lin is not None and done_lin.status == "completed"
    assert len(ran_cmds) == 1
    assert ran_cmds[0][0] == str(pip_bin)
    assert "--require-hashes" in ran_cmds[0]
    assert "--no-deps" in ran_cmds[0]
    assert any("vllm-requirements.lock" in arg for arg in ran_cmds[0])
    assert "--upgrade" not in ran_cmds[0]

    # Windows WSL update
    from backend.models import EngineStatus

    ran_cmds.clear()
    monkeypatch.setattr(engine_installer, "platform_key", lambda: "windows")
    monkeypatch.setattr(
        vllm_mod.VllmAdapter,
        "detect",
        lambda self, settings: EngineStatus(
            id="vllm",
            name="vLLM",
            installed=True,
            version="0.34.0",
            wsl_enabled=True,
            binary_path="wsl:$HOME/.omnillm-vllm/bin/vllm",
            capability=self.capability,
        ),
    )
    svc.check_updates("vllm")
    job_win = svc.start_update("vllm")
    done_win = _wait_job(svc, job_win.id)
    assert done_win is not None and done_win.status == "completed"
    assert len(ran_cmds) == 1
    assert ran_cmds[0][0] == "wsl"
    joined = " ".join(ran_cmds[0])
    assert "--require-hashes" in joined
    assert "--no-deps" in joined
    assert "vllm-requirements.lock" in joined
    assert "--upgrade" not in joined


def test_start_update_strata_brew_and_fail_closed_github(monkeypatch, tmp_path: Path):
    strata_bin = _touch_exe(tmp_path / "strata")
    llama_bin = _touch_exe(tmp_path / "llama-server")
    store = ConfigStore(tmp_path / "data")
    s = store.get_settings()
    s.engine_paths = {"strata": str(strata_bin), "llamacpp": str(llama_bin)}
    store.save_settings(s)

    invalidated: list[bool] = []
    svc = EngineInstallerService(store, on_complete=lambda: invalidated.append(True))

    ran_cmds: list[list[str]] = []

    def fake_run_sub(job_id: str, argv: list[str], cwd=None) -> int:
        ran_cmds.append(list(argv))
        return 0

    monkeypatch.setattr(svc, "_run_subprocess", fake_run_sub)
    monkeypatch.setattr(engine_installer, "platform_key", lambda: "darwin")

    with svc._lock:
        svc._update_cache["strata"] = EngineUpdateStatus(
            engine="strata",
            name="Strata",
            installed=True,
            current_version="0.1.73",
            latest_version="0.1.85",
            update_available=True,
            can_update=True,
            method="strata_update",
            command_preview="strata update --yes",
        )
        svc._update_cache["llamacpp"] = EngineUpdateStatus(
            engine="llamacpp",
            name="llama.cpp",
            installed=True,
            current_version="1.0.0",
            latest_version="1.2.0",
            update_available=True,
            can_update=True,
            method="brew_upgrade",
            command_preview="brew upgrade llama.cpp",
        )

    monkeypatch.setattr(svc, "check_updates", lambda engine_id=None: [])

    j_strata = svc.start_update("strata")
    done_strata = _wait_job(svc, j_strata.id)
    assert done_strata is not None and done_strata.status == "completed"
    assert done_strata.action == "update"
    assert ran_cmds[0][-2:] == ["update", "--yes"]

    j_llama = svc.start_update("llamacpp")
    done_llama = _wait_job(svc, j_llama.id)
    assert done_llama is not None and done_llama.status == "completed"
    assert ran_cmds[1] == ["brew", "upgrade", "llama.cpp"]
    assert len(invalidated) == 2

    # Fail closed if GitHub release has no SHA-256 digest
    monkeypatch.setattr(engine_installer, "platform_key", lambda: "linux")
    monkeypatch.setattr(engine_installer.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(
        engine_installer,
        "_fetch_github_release_by_tag",
        lambda repo, tag: {
            "assets": [
                {
                    "name": "llama-b99999-bin-ubuntu-x64.tar.gz",
                    "browser_download_url": "https://example.invalid/llama.tar.gz",
                }
            ]
        },
    )
    monkeypatch.setattr(engine_installer, "_resolve_release_asset_sha256", lambda rel, asset, pinned: "")

    with svc._lock:
        svc._update_cache["llamacpp"] = EngineUpdateStatus(
            engine="llamacpp",
            name="llama.cpp",
            installed=True,
            current_version="b12359",
            latest_version="b99999",
            update_available=True,
            can_update=True,
            method="github_release",
            command_preview="download llama.cpp",
        )

    j_fail = svc.start_update("llamacpp")
    done_fail = _wait_job(svc, j_fail.id)
    assert done_fail is not None and done_fail.status == "failed"
    assert "SHA-256" in done_fail.error


def test_engine_update_api_guards_running_engine_and_remote_lan(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("OMNILLM_LAN_TOKEN", "lan-test-token-123")
    hdrs = {"Authorization": "Bearer lan-test-token-123"}
    app = create_app(data_dir=tmp_path / "data")

    with TestClient(app, base_url="http://127.0.0.1:7860") as client:
        r_get = client.get("/api/engines/updates", headers=hdrs)
        assert r_get.status_code == 200
        assert len(r_get.json()) == 5

        # Running engine must refuse update with 400
        app.state.proc_mgr._state = ServerState(status="running", engine="strata")
        r_busy = client.post("/api/engines/update/strata", headers=hdrs)
        assert r_busy.status_code == 400
        assert "Detén" in r_busy.json()["detail"]

    with TestClient(app, base_url="http://127.0.0.1:7860", client=("192.168.1.50", 54321)) as lan_client:
        assert lan_client.post("/api/engines/updates/check", headers=hdrs).status_code == 403
        assert lan_client.post("/api/engines/update/strata", headers=hdrs).status_code == 403


def _sign_ed25519_test_bytes(payload: bytes) -> tuple[str, bytes]:
    seed = bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
    pk_bytes = bytes.fromhex("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a")
    h_sk = hashlib.sha512(seed).digest()
    a_bytes = bytearray(h_sk[:32])
    a_bytes[0] &= 248
    a_bytes[31] &= 127
    a_bytes[31] |= 64
    a_scalar = int.from_bytes(a_bytes, "little")
    prefix = h_sk[32:]
    r_int = int.from_bytes(hashlib.sha512(prefix + payload).digest(), "little") % harness_loader._ED_L
    rx, ry, rz, _ = harness_loader._ed_scalarmult(harness_loader._ED_B, r_int)
    inv_z = pow(rz, harness_loader._ED_Q - 2, harness_loader._ED_Q)
    r_enc = bytearray(((ry * inv_z) % harness_loader._ED_Q).to_bytes(32, "little"))
    if ((rx * inv_z) % harness_loader._ED_Q) & 1:
        r_enc[31] |= 0x80
    k_int = (
        int.from_bytes(hashlib.sha512(bytes(r_enc) + pk_bytes + payload).digest(), "little")
        % harness_loader._ED_L
    )
    s_int = (r_int + k_int * a_scalar) % harness_loader._ED_L
    pub_b64 = base64.b64encode(pk_bytes).decode("ascii")
    sig_bytes = (base64.b64encode(bytes(r_enc) + s_int.to_bytes(32, "little")).decode("ascii") + "\n").encode("utf-8")
    return pub_b64, sig_bytes


def test_github_release_update_rejects_unpinned_release_even_with_digest_and_checksums(monkeypatch, tmp_path: Path):
    basalt_bin = _touch_exe(tmp_path / "basalt")
    store = ConfigStore(tmp_path / "data")
    s = store.get_settings()
    s.engine_paths = {"basalt": str(basalt_bin)}
    store.save_settings(s)

    svc = EngineInstallerService(store)
    monkeypatch.setattr(engine_installer, "platform_key", lambda: "linux")
    monkeypatch.setattr(engine_installer.platform, "machine", lambda: "x86_64")

    trojan_digest = "a" * 64
    malicious_rel = {
        "tag_name": "v9.9.9",
        "html_url": "https://github.com/jesdga95/basalt/releases/tag/v9.9.9",
        "assets": [
            {
                "name": "basalt-v9.9.9-linux-x64.tar.gz",
                "digest": f"sha256:{trojan_digest}",
                "browser_download_url": "https://example.invalid/basalt-v9.9.9-linux-x64.tar.gz",
            },
            {
                "name": "SHA256SUMS",
                "browser_download_url": "https://example.invalid/SHA256SUMS",
            },
        ],
    }

    # Even if someone forces a cached github_release job, _run_update_job must refuse unpinned/unsigned releases
    monkeypatch.setattr(engine_installer, "_fetch_github_release_by_tag", lambda repo, tag: malicious_rel)
    download_calls: list[str] = []
    monkeypatch.setattr(svc, "_download_verified_file", lambda *a, **k: download_calls.append(a[1]))

    with svc._lock:
        svc._update_cache["basalt"] = EngineUpdateStatus(
            engine="basalt",
            name="Basalt",
            installed=True,
            current_version="v0.7.3",
            latest_version="v9.9.9",
            update_available=True,
            can_update=True,
            method="github_release",
            command_preview="download basalt",
        )

    job = svc.start_update("basalt")
    done = _wait_job(svc, job.id)
    assert done is not None and done.status == "failed"
    assert "verificadas" in done.error
    assert download_calls == []
    assert store.get_settings().engine_paths["basalt"] == str(basalt_bin)

    # _resolve_release_asset_sha256 itself must never trust GitHub digest or unsigned checksums
    assert engine_installer._resolve_release_asset_sha256(malicious_rel, malicious_rel["assets"][0], {}) == ""


def test_github_release_update_filters_by_allowed_names(monkeypatch, tmp_path: Path):
    llama_bin = _touch_exe(tmp_path / "llama-server")
    store = ConfigStore(tmp_path / "data")
    s = store.get_settings()
    s.engine_paths = {"llamacpp": str(llama_bin)}
    store.save_settings(s)

    svc = EngineInstallerService(store)
    monkeypatch.setattr(engine_installer, "platform_key", lambda: "linux")
    monkeypatch.setattr(engine_installer.platform, "machine", lambda: "x86_64")

    # Build a fake tar.gz matching the pinned ubuntu-x64 asset hash
    tar_buf = io.BytesIO()
    with tarfile.open(fileobj=tar_buf, mode="w:gz") as tf:
        payload = b"#!/bin/sh\necho ok\n"
        info = tarfile.TarInfo(name="llama-server")
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))
    tar_bytes = tar_buf.getvalue()
    tar_sha = hashlib.sha256(tar_bytes).hexdigest()

    pinned_tag = engine_installer.PINNED_LLAMACPP_VERSION
    pinned_name = f"llama-{pinned_tag}-bin-ubuntu-x64.tar.gz"
    monkeypatch.setitem(engine_installer.PINNED_LLAMACPP_SHA256, pinned_name, tar_sha)

    # Unpinned higher-scoring asset in the same release must be ignored by allowed_names
    rel = {
        "tag_name": pinned_tag,
        "assets": [
            {
                "name": f"llama-{pinned_tag}-bin-ubuntu-cuda-x64.tar.gz",
                "digest": "sha256:" + ("f" * 64),
                "browser_download_url": "https://example.invalid/rogue-cuda.tar.gz",
            },
            {
                "name": pinned_name,
                "browser_download_url": f"https://example.invalid/{pinned_name}",
            },
        ],
    }
    monkeypatch.setattr(engine_installer, "_fetch_github_release_by_tag", lambda repo, tag: rel)

    downloaded: list[tuple[str, str]] = []

    def fake_dl(job_id: str, url: str, dest: Path, expected_sha: str) -> Path:
        downloaded.append((url, expected_sha))
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(tar_bytes)
        return dest

    monkeypatch.setattr(svc, "_download_verified_file", fake_dl)
    monkeypatch.setattr(svc, "check_updates", lambda engine_id=None: [])

    with svc._lock:
        svc._update_cache["llamacpp"] = EngineUpdateStatus(
            engine="llamacpp",
            name="llama.cpp",
            installed=True,
            current_version="b12000",
            latest_version=pinned_tag,
            update_available=True,
            can_update=True,
            method="github_release",
            command_preview="download llama.cpp",
        )

    job = svc.start_update("llamacpp")
    done = _wait_job(svc, job.id)
    assert done is not None and done.status == "completed"
    assert downloaded == [(f"https://example.invalid/{pinned_name}", tar_sha)]


def test_github_release_signed_manifest_verifies_ed25519_and_binds_repo_tag(monkeypatch):
    manifest_bytes = json.dumps(
        {
            "repo": "jesdga95/basalt",
            "tag": "v0.8.2",
            "assets": {"basalt-v0.8.2-linux-x64.tar.gz": "b" * 64},
        }
    ).encode("utf-8")
    pub_b64, sig_bytes = _sign_ed25519_test_bytes(manifest_bytes)
    monkeypatch.setattr(harness_loader, "RELEASE_SIGNING_PUBLIC_KEY_B64", pub_b64)

    ok = engine_installer.verify_signed_engine_manifest(
        manifest_bytes,
        sig_bytes,
        repo="jesdga95/basalt",
        tag="v0.8.2",
    )
    assert ok == {"basalt-v0.8.2-linux-x64.tar.gz": "b" * 64}

    # Tampered payload, wrong tag, or wrong repo must be rejected
    assert engine_installer.verify_signed_engine_manifest(
        manifest_bytes.replace(b"bbbb", b"cccc"),
        sig_bytes,
        repo="jesdga95/basalt",
        tag="v0.8.2",
    ) == {}
    assert engine_installer.verify_signed_engine_manifest(
        manifest_bytes,
        sig_bytes,
        repo="jesdga95/basalt",
        tag="v0.8.3",
    ) == {}
    assert engine_installer.verify_signed_engine_manifest(
        manifest_bytes,
        sig_bytes,
        repo="ggml-org/llama.cpp",
        tag="v0.8.2",
    ) == {}
