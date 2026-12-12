import sys
from pathlib import Path

from backend.engines import get_adapter
from backend.engines.vllm import windows_to_wsl_path
from backend.models import AppSettings, LaunchConfig


def _settings(tmp_path: Path) -> AppSettings:
    return AppSettings(
        engine_paths={
            "basalt": str(tmp_path / "basalt.exe"),
            "strata": str(tmp_path / "strata.cmd"),
            "llamacpp": str(tmp_path / "llama-server.exe"),
            "vllm": "",
            "ollama": str(tmp_path / "ollama.exe"),
        },
        vllm_use_wsl=True,
        vllm_wsl_python="vllm",
    )


def test_basalt_build_launch_spec(tmp_path: Path):
    cfg = LaunchConfig(
        engine="basalt",
        model_path="C:/models/Qwen4-35B-A3B-NVFP4.basalt",
        max_context=65536,
        kv_cache_type="int8",
        vision="dynamic",
        vram_reserve_mib=700,
        resident_experts=True,
        ple_io="ram",
        port=8085,
    )
    spec = get_adapter("basalt").build_launch_spec(cfg, _settings(tmp_path), tmp_path)
    assert "serve" in spec.argv
    assert "--config" in spec.argv
    cfg_file = tmp_path / "basalt_active_config.json"
    assert cfg_file.exists()
    generated = spec.generated_files[str(cfg_file)]
    assert generated["models"][0]["max-context"] == 65536
    assert generated["models"][0]["kv"] == "int8"
    assert generated["models"][0]["vision"] == "dynamic"
    assert generated["engine"]["ple-io"] == "ram"
    assert generated["server"]["port"] == 8085
    assert any("ple-io=ram" in w for w in spec.warnings)

    cfg_direct = cfg.model_copy(update={"ple_io": "direct"})
    spec_direct = get_adapter("basalt").build_launch_spec(cfg_direct, _settings(tmp_path), tmp_path)
    assert not any("ple-io=ram" in w for w in spec_direct.warnings)


def test_strata_build_launch_spec(tmp_path: Path):
    cfg = LaunchConfig(
        engine="strata",
        model_path="D:/strata/models/qwen4/model.gguf",
        max_context=131072,
        kv_cache_type="k8v4",
        parallel=2,
        vram_budget_gib=10.5,
        ram_budget_gib=24.0,
        resident_experts=False,
        spec_tokens=512,
        reasoning_effort="high",
    )
    spec = get_adapter("strata").build_launch_spec(cfg, _settings(tmp_path), tmp_path)
    assert "--context" in spec.argv and "131072" in spec.argv
    assert "--kv" in spec.argv and "k8v4" in spec.argv
    # Flags the installed Strata CLI does not accept must never be emitted:
    # `strata` aborts with "'--resident-experts' is not a strata launch option".
    assert not any("resident-experts" in arg for arg in spec.argv)
    for unsupported in ("--vram-budget-gib", "--ram-budget-gib", "--draft-tokens", "--effort"):
        assert unsupported not in spec.argv
    # ...and the user is told what was ignored instead of failing silently.
    joined = " ".join(spec.warnings)
    assert "vram_budget_gib" in joined
    assert "ram_budget_gib" in joined
    assert "spec_tokens" in joined
    assert "razonamiento" in joined
    assert "resident_experts" in joined


def test_strata_drops_invalid_kv_and_drafter(tmp_path: Path):
    cap = get_adapter("strata").capability
    assert cap.supports_budgets is False
    assert cap.supports_resident_experts is False
    assert cap.supports_reasoning_effort is False
    assert "int8" in cap.kv_options
    assert "q8_0" not in cap.kv_options
    assert "nvfp4" not in cap.kv_options

    cfg = LaunchConfig(
        engine="strata",
        model_path="/models/model.gguf",
        kv_cache_type="q8_0",
        drafter="dfly",
    )
    spec = get_adapter("strata").build_launch_spec(cfg, _settings(tmp_path), tmp_path)
    assert "--kv" not in spec.argv
    assert "--drafting" in spec.argv and "auto" in spec.argv
    assert any("q8_0" in w for w in spec.warnings)
    assert any("dfly" in w for w in spec.warnings)


def test_strata_filters_flags_against_installed_binary(monkeypatch, tmp_path: Path):
    from backend.engines import strata as strata_module

    # Simulate a future Strata that dropped --parallel and --gpu.
    monkeypatch.setattr(
        strata_module,
        "_launch_flags_for",
        lambda prefix: frozenset(
            {
                "--model-path",
                "--context",
                "--listen",
                "--port",
                "--yes",
                "--no-tui",
                "--restart",
                "--no-api-key",
            }
        ),
    )
    cfg = LaunchConfig(engine="strata", model_path="/models/model.gguf", parallel=4, gpu="0")
    spec = get_adapter("strata").build_launch_spec(cfg, _settings(tmp_path), tmp_path)
    assert "--parallel" not in spec.argv
    assert "--gpu" not in spec.argv
    assert any("--parallel" in w for w in spec.warnings)
    assert any("--gpu" in w for w in spec.warnings)
    assert "--context" in spec.argv


class _PlanResult:
    def __init__(self, returncode: int, out: str = "", err: str = "") -> None:
        self.returncode = returncode
        self.stdout = out.encode()
        self.stderr = err.encode()


def test_strata_preflight_surfaces_model_error(monkeypatch, tmp_path: Path):
    from backend.engines import strata as strata_module

    cfg = LaunchConfig(engine="strata", model_path="/models/custom.gguf")
    spec = get_adapter("strata").build_launch_spec(cfg, _settings(tmp_path), tmp_path)
    monkeypatch.setattr(
        strata_module.subprocess,
        "run",
        lambda *a, **k: _PlanResult(
            5,
            err=(
                "strata: These files cannot be used as they are (this is not a model size "
                "Strata knows). Choose the matching model in the list.\n"
            ),
        ),
    )
    message = get_adapter("strata").preflight_error(spec)
    assert "not a model size Strata knows" in message
    assert not message.startswith("strata:")


def test_strata_preflight_passes_when_plan_succeeds(monkeypatch, tmp_path: Path):
    from backend.engines import strata as strata_module

    cfg = LaunchConfig(engine="strata", model_path="/models/custom.gguf")
    spec = get_adapter("strata").build_launch_spec(cfg, _settings(tmp_path), tmp_path)
    monkeypatch.setattr(strata_module.subprocess, "run", lambda *a, **k: _PlanResult(0, out="Plan for 'X'\n"))
    assert get_adapter("strata").preflight_error(spec) == ""


def test_process_manager_reports_preflight_error(monkeypatch, tmp_path: Path):
    from backend.engines.strata import StrataAdapter
    from backend.models import AppSettings, LaunchConfig
    from backend.services.process_manager import ProcessManager

    monkeypatch.setattr(StrataAdapter, "preflight_error", lambda self, spec: "modelo no soportado por Strata")
    manager = ProcessManager(tmp_path)
    state = manager.start_engine(
        LaunchConfig(engine="strata", model_path=str(tmp_path / "model.gguf")),
        AppSettings(),
    )
    assert state.status == "error"
    assert state.error == "modelo no soportado por Strata"
    assert any("modelo no soportado por Strata" in line for line in manager.get_logs())


def test_llamacpp_build_launch_spec(tmp_path: Path):
    cfg = LaunchConfig(
        engine="llamacpp",
        model_path="D:/models/model-Q4_K_M.gguf",
        mmproj_path="D:/models/mmproj-F16.gguf",
        vision="gpu",
        max_context=32768,
        max_output_tokens=8192,
        kv_cache_type="q8_0",
        kv_cache_type_v="q4_0",
        gpu_layers=40,
        flash_attention="on",
        mlock=True,
        mmap=False,
    )
    spec = get_adapter("llamacpp").build_launch_spec(cfg, _settings(tmp_path), tmp_path)
    assert "-c" in spec.argv and "32768" in spec.argv
    assert "-n" in spec.argv and "8192" in spec.argv
    assert "--cache-type-k" in spec.argv and "q8_0" in spec.argv
    assert "--cache-type-v" in spec.argv and "q4_0" in spec.argv
    assert "--mmproj" in spec.argv and "D:/models/mmproj-F16.gguf" in spec.argv
    assert "--flash-attn" in spec.argv and "on" in spec.argv
    assert "--mlock" in spec.argv
    assert "--no-mmap" in spec.argv


def test_vllm_wsl_path_translation(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(sys, "platform", "win32")
    assert windows_to_wsl_path(r"D:\models\Qwen3-8B-FP8") == "/mnt/d/models/Qwen3-8B-FP8"
    cfg = LaunchConfig(
        engine="vllm",
        model_path=r"D:\models\Qwen3-8B-FP8",
        max_context=65536,
        gpu_memory_utilization=0.9,
        kv_cache_type="fp8",
        port=8000,
    )
    spec = get_adapter("vllm").build_launch_spec(cfg, _settings(tmp_path), tmp_path)
    assert spec.argv[0] == "wsl"
    assert "/mnt/d/models/Qwen3-8B-FP8" in spec.argv
    assert "--kv-cache-dtype" in spec.argv and "fp8" in spec.argv


def test_ollama_gguf_modelfile(tmp_path: Path):
    cfg = LaunchConfig(
        engine="ollama",
        model_path=r"D:\models\qwen3-Q4_K_M.gguf",
        model_name="qwen3",
        max_context=16384,
        max_output_tokens=2048,
        kv_cache_type="q8_0",
        port=11434,
    )
    spec = get_adapter("ollama").build_launch_spec(cfg, _settings(tmp_path), tmp_path)
    assert spec.env["OLLAMA_HOST"] == "127.0.0.1:11434"
    assert spec.env["OLLAMA_KV_CACHE_TYPE"] == "q8_0"
    modelfiles = [k for k in spec.generated_files if "Modelfile." in k]
    assert len(modelfiles) == 1
    assert "PARAMETER num_ctx 16384" in spec.generated_files[modelfiles[0]]
