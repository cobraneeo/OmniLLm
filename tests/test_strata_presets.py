import json
import subprocess
from pathlib import Path

import pytest

from backend.engines import get_adapter
from backend.engines import strata
from backend.models import AppSettings, LaunchConfig

PRESETS_JSON = json.dumps(
    {
        "schema_version": 1,
        "ok": True,
        "presets": [
            {
                "name": "Qwen4-LAN",
                "family": "qwen4-35b-a3b",
                "model": "UD-Q4_K_XL",
                "model_path": None,
                "context": 262144,
                "vision": "on",
                "access": "lan",
                "port": 8080,
                "api_key": "set",
                "no_key": False,
                "last_used": "2026-12-13 16:50:22",
            },
            {"name": "Local", "family": "unsloth", "model": "UD-IQ4_XS", "port": 8081, "api_key": None},
            {"family": "sin-nombre"},
        ],
    }
)


def _settings() -> AppSettings:
    s = AppSettings()
    s.engine_paths["strata"] = "/opt/strata/bin/strata"
    return s


def test_parse_presets():
    presets = strata.parse_presets(PRESETS_JSON)
    assert [p.name for p in presets] == ["Qwen4-LAN", "Local"]
    q = presets[0]
    assert (q.family, q.model, q.context, q.port, q.access, q.has_api_key) == (
        "qwen4-35b-a3b", "UD-Q4_K_XL", 262144, 8080, "lan", True,
    )
    assert presets[1].has_api_key is False and presets[1].context is None


def test_preset_launch_uses_only_port_and_unattended_flags(tmp_path: Path):
    cfg = LaunchConfig(
        engine="strata", strata_preset="Qwen4-LAN", port=8080, max_context=4096, vision="off",
        model_path="/ignored.gguf", extra_args="--thinking off",
    )
    argv = get_adapter("strata").build_launch_spec(cfg, _settings(), tmp_path).argv
    assert argv[1:] == [
        "launch", "--preset", "Qwen4-LAN", "--port", "8080", "--yes", "--no-tui", "--restart", "--thinking", "off",
    ]


@pytest.mark.parametrize("name", ["a&calc", "x|y", '"q"', "-flag", "a" * 90])
def test_preset_with_unsafe_name_is_not_passed(tmp_path: Path, name: str):
    spec = get_adapter("strata").build_launch_spec(
        LaunchConfig(engine="strata", strata_preset=name), _settings(), tmp_path
    )
    assert name not in spec.argv and "--preset" not in spec.argv
    assert spec.warnings


def _fake_run(stdout: str, rc: int = 0):
    calls: list[list[str]] = []

    def run(argv, **kwargs):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, rc, stdout=stdout, stderr="")

    return run, calls


def test_resolve_api_key_asks_strata_for_the_preset_key(monkeypatch):
    run, calls = _fake_run("clave-del-preset\n")
    monkeypatch.setattr(strata.subprocess, "run", run)
    key = get_adapter("strata").resolve_api_key(LaunchConfig(engine="strata", strata_preset="Qwen4-LAN"), _settings())
    assert key == "clave-del-preset"
    assert calls[0][1:] == ["launch", "--show-key", "--preset", "Qwen4-LAN"]


@pytest.mark.parametrize(
    "cfg",
    [
        LaunchConfig(engine="strata", model_path="/m.gguf"),
        LaunchConfig(engine="strata", strata_preset="Qwen4-LAN", api_key="ya-puesta"),
    ],
)
def test_resolve_api_key_not_needed(monkeypatch, cfg):
    run, calls = _fake_run("x\n")
    monkeypatch.setattr(strata.subprocess, "run", run)
    assert get_adapter("strata").resolve_api_key(cfg, _settings()) == ""
    assert calls == []


def test_resolve_api_key_ignores_unexpected_output(monkeypatch):
    run, _ = _fake_run("aviso\nclave\n")
    monkeypatch.setattr(strata.subprocess, "run", run)
    assert get_adapter("strata").resolve_api_key(LaunchConfig(engine="strata", strata_preset="P"), _settings()) == ""


def test_list_presets_reports_strata_errors(monkeypatch):
    run, _ = _fake_run("", rc=3)
    monkeypatch.setattr(strata.subprocess, "run", run)
    with pytest.raises(RuntimeError):
        strata.list_presets(_settings())


def test_strata_run_config_launch_spec_and_detach(tmp_path: Path):
    cfg_path = tmp_path / "strata-inkling-2-mini-sq-15.json"
    cfg_path.write_text("{}", encoding="utf-8")

    adapter = get_adapter("strata")
    cfg = LaunchConfig(
        engine="strata",
        model_path=str(cfg_path),
        host="127.0.0.1",
        port=8085,
        parallel=4,
        extra_args="--offline",
    )
    spec = adapter.build_launch_spec(cfg, _settings(), tmp_path)
    assert spec.argv[1:] == [
        "serve",
        "--profile",
        str(cfg_path),
        "--host",
        "127.0.0.1",
        "--port",
        "8085",
        "--offline",
    ]
    assert spec.api_base_url == "http://127.0.0.1:8085"
    assert spec.health_url == "http://127.0.0.1:8085/health"
    assert adapter.detaches_for_config(cfg) is False
    assert adapter.detaches_for_config(LaunchConfig(engine="strata", strata_preset="Qwen4-LAN")) is True
    assert adapter.detaches_for_config(LaunchConfig(engine="strata", model_path="/tmp/m.strata")) is True
    assert adapter.detaches_for_config(None) is True


def test_strata_run_config_warning_for_external_or_api_key(tmp_path: Path):
    cfg_path = tmp_path / "strata-model.json"
    cfg_path.write_text("{}", encoding="utf-8")
    adapter = get_adapter("strata")
    cfg = LaunchConfig(
        engine="strata",
        model_path=str(cfg_path),
        allow_external=True,
        api_key="secret-key",
        port=8080,
    )
    spec = adapter.build_launch_spec(cfg, _settings(), tmp_path)
    assert spec.external_access is True
    assert any("strata serve --profile" in w for w in spec.warnings)


def test_strata_probe_model_uses_serve_plan_for_run_config(monkeypatch, tmp_path: Path):
    from backend.models import LocalModel

    cfg_path = tmp_path / "strata-qwen4.json"
    cfg_path.write_text("{}", encoding="utf-8")

    seen_argv: list[list[str]] = []

    def fake_run(argv, **kwargs):
        seen_argv.append(list(argv))
        return subprocess.CompletedProcess(argv, 0, stdout=b'{"plan":{}}', stderr=b"")

    monkeypatch.setattr(strata.subprocess, "run", fake_run)

    adapter = get_adapter("strata")
    model = LocalModel(
        id="st1",
        name="qwen4",
        path=str(cfg_path),
        folder="Strata",
        format="strata",
        compatible_engines=["strata"],
    )
    ok, reason = adapter.probe_model(model, _settings(), tmp_path)
    assert ok is True
    assert reason == ""
    assert seen_argv[0][1:] == ["serve", "--profile", str(cfg_path), "--plan"]

    missing = model.model_copy(update={"path": str(tmp_path / "does-not-exist.json")})
    ok_miss, reason_miss = adapter.probe_model(missing, _settings(), tmp_path)
    assert ok_miss is False
    assert "no existe" in reason_miss.lower()


def test_strata_run_config_prefers_newer_cwd_control_binary(tmp_path: Path):
    import os

    old_root = tmp_path / "old"
    (old_root / "bin").mkdir(parents=True)
    old_bin = old_root / "bin" / "strata"
    old_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    os.chmod(old_bin, 0o755)
    (old_root / "VERSION").write_text("0.1.68\n", encoding="utf-8")

    cwd_root = tmp_path / "app_control"
    (cwd_root / "bin").mkdir(parents=True)
    cwd_bin = cwd_root / "bin" / "strata"
    cwd_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    os.chmod(cwd_bin, 0o755)
    (cwd_root / "VERSION").write_text("0.1.75.0\n", encoding="utf-8")

    cfg_path = tmp_path / "strata-qwen4-35b-a3b-compact.json"
    cfg_path.write_text(json.dumps({"cwd": str(cwd_root)}), encoding="utf-8")

    adapter = get_adapter("strata")
    settings = AppSettings(engine_paths={"strata": str(old_bin)})
    cfg = LaunchConfig(engine="strata", model_path=str(cfg_path), port=8080)

    # Configured 0.1.68 is older than cwd control 0.1.75.0 -> pick cwd_bin
    spec_newer = adapter.build_launch_spec(cfg, settings, tmp_path)
    assert spec_newer.argv[0] == str(cwd_bin)

    # Configured 0.1.85 is newer than cwd control 0.1.75.0 -> keep configured binary
    (old_root / "VERSION").write_text("0.1.85\n", encoding="utf-8")
    spec_cfg = adapter.build_launch_spec(cfg, settings, tmp_path)
    assert spec_cfg.argv[0] == str(old_bin)
