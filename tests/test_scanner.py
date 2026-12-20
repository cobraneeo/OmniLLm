import os
import struct
from pathlib import Path

from backend.models import AppSettings, ModelFolder
from backend.services.model_scanner import (
    extract_quantization,
    inspect_gguf_header,
    is_auxiliary_gguf_name,
    scan_local_models,
)


def _write_test_gguf(
    path: Path,
    *,
    architecture: str = "llama",
    general_type: str = "model",
    has_tokenizer: bool = True,
    block_count: int = 16,
    tensor_count: int = 10,
) -> None:
    kvs: list[tuple[str, int, bytes]] = []

    def pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    kvs.append(("general.architecture", 8, pack_str(architecture)))
    if general_type:
        kvs.append(("general.type", 8, pack_str(general_type)))
    if has_tokenizer:
        kvs.append(("tokenizer.ggml.model", 8, pack_str("llama")))
    if block_count is not None:
        kvs.append((f"{architecture}.block_count", 4, struct.pack("<I", block_count)))

    with open(path, "wb") as f:
        f.write(b"GGUF")
        f.write(struct.pack("<IQQ", 3, tensor_count, len(kvs)))
        for k, vtype, raw in kvs:
            f.write(pack_str(k))
            f.write(struct.pack("<I", vtype))
            f.write(raw)


def test_extract_quantization():
    assert extract_quantization("Qwen3-30B-A3B-UD-Q4_K_XL-00001-of-00002.gguf") == "UD-Q4_K_XL"
    assert extract_quantization("Qwen4-35B-A3B-NVFP4.basalt") == "NVFP4"
    assert extract_quantization("Llama-3-8B-Instruct.Q6_K.gguf") == "Q6_K"


def test_auxiliary_gguf_name_filter():
    for aux in (
        "mtp-q2_0.gguf",
        "qwen4-35b-oq4e-mtp.gguf",
        "qwen4-35b-oq4e-ple.gguf",
        "dflash2-qwen3.gguf",
        "model-drafter-q4.gguf",
        "model-lora-f16.gguf",
        "adapter_model.gguf",
        "ggml-vocab-qwen.gguf",
        "imatrix.gguf",
        "imatrix-qwen.gguf",
        "model-projector-f16.gguf",
    ):
        assert is_auxiliary_gguf_name(aux) is True, aux

    for main_model in (
        "qwen4-35b-oq4e-main.gguf",
        "Qwen4-35B-A3B-Uncensored-Target-Q4_K_M.gguf",
        "Llama-3-8B-IQ4_XS-imatrix.gguf",
        "Apple-OpenELM-1B.gguf",
        "simple-chat.gguf",
        "ModelX-UD-Q4_K_XL-00001-of-00002.gguf",
    ):
        assert is_auxiliary_gguf_name(main_model) is False, main_model


def test_scan_excludes_auxiliary_ggufs_and_dedups_symlinks(tmp_path: Path):
    d = tmp_path / "models"
    d.mkdir()

    # Auxiliary files by name -> must be excluded
    for name in (
        "mtp-q2_0.gguf",
        "qwen4-35b-oq4e-mtp.gguf",
        "qwen4-35b-oq4e-ple.gguf",
        "dflash2-qwen3.gguf",
        "model-lora-f16.gguf",
        "imatrix.gguf",
        "ggml-vocab-qwen.gguf",
    ):
        (d / name).write_bytes(b"aux")

    # Innocent filenames whose GGUF headers mark them as auxiliary -> must be excluded
    _write_test_gguf(d / "mystery_mtp.gguf", architecture="mtp", general_type="mtp", has_tokenizer=False, block_count=1)
    _write_test_gguf(d / "mystery_vision.gguf", architecture="clip", general_type="mmproj", has_tokenizer=False, block_count=1)

    # Real models that must NOT be falsely excluded
    _write_test_gguf(d / "qwen4-35b-oq4e-main.gguf")
    _write_test_gguf(d / "Llama-3-8B-IQ4_XS-imatrix.gguf")
    _write_test_gguf(d / "Apple-OpenELM-1B.gguf")

    # Symlink duplicate of a real model
    try:
        os.symlink(d / "Apple-OpenELM-1B.gguf", d / "Apple-OpenELM-1B-alias.gguf")
    except OSError:
        pass

    settings = AppSettings(model_folders=[ModelFolder(path=str(d), label="Test", enabled=True)])
    models = scan_local_models(settings, include_ollama=False)
    names = {m.name for m in models}
    assert names == {"qwen4-35b-oq4e-main", "Llama-3-8B-IQ4_XS-imatrix", "Apple-OpenELM-1B"}

    header = inspect_gguf_header(d / "qwen4-35b-oq4e-main.gguf")
    assert header.valid_magic is True
    assert header.architecture == "llama"
    assert header.has_tokenizer is True
    assert header.block_count == 16


def test_multi_folder_scan_and_shard_grouping(tmp_path: Path):
    f1 = tmp_path / "dir_a"
    f2 = tmp_path / "dir_b"
    f3 = tmp_path / "dir_c" / "Qwen3-8B-FP8"
    f1.mkdir(parents=True)
    f2.mkdir(parents=True)
    f3.mkdir(parents=True)

    # Basalt pack
    (f1 / "Qwen4-NVFP4.basalt").write_bytes(b"1234")

    # Sharded GGUF + mmproj
    (f2 / "ModelX-UD-Q4_K_XL-00001-of-00002.gguf").write_bytes(b"aaaa")
    (f2 / "ModelX-UD-Q4_K_XL-00002-of-00002.gguf").write_bytes(b"bbbbbb")
    (f2 / "mmproj-BF16.gguf").write_bytes(b"mm")

    # Safetensors folder
    (f3 / "config.json").write_text("{}", encoding="utf-8")
    (f3 / "model.safetensors").write_bytes(b"st")

    settings = AppSettings(
        model_folders=[
            ModelFolder(path=str(f1), label="Carpeta A", enabled=True),
            ModelFolder(path=str(f2), label="Carpeta B", enabled=True),
            ModelFolder(path=str(tmp_path / "dir_c"), label="Carpeta C", enabled=True),
        ]
    )

    models = scan_local_models(settings, include_ollama=False)
    assert len(models) == 3

    by_fmt = {m.format: m for m in models}
    assert "basalt" in by_fmt
    assert by_fmt["basalt"].compatible_engines == ["basalt"]

    assert "gguf" in by_fmt
    gg = by_fmt["gguf"]
    assert gg.shard_count == 2
    assert gg.size_bytes == 10
    assert gg.quantization == "UD-Q4_K_XL"
    assert gg.mmproj_path.endswith("mmproj-BF16.gguf")
    assert "llamacpp" in gg.compatible_engines

    assert "safetensors" in by_fmt
    assert by_fmt["safetensors"].compatible_engines == ["vllm"]


def test_scan_strata_installed_models_and_dedup_strata_file(monkeypatch, tmp_path: Path):
    import json
    import subprocess
    from backend.services import model_scanner

    strata_bin = tmp_path / "strata"
    strata_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    os.chmod(strata_bin, 0o755)

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    pack_dir = tmp_path / "pack"
    pack_dir.mkdir()
    (pack_dir / "vocab.json").write_bytes(b"123456")

    native_strata = models_dir / "Inkling-2-Mini-SQ-15.strata"
    native_strata.write_bytes(b"x" * 100)
    mmproj_file = models_dir / "mmproj-BF16.gguf"
    mmproj_file.write_bytes(b"m" * 20)
    ple_file = models_dir / "ple-q4.gguf"
    ple_file.write_bytes(b"p" * 30)
    other_gguf = models_dir / "Standalone-Q4_K_M.gguf"
    _write_test_gguf(other_gguf)

    cfg_path = tmp_path / "strata-inkling-2-mini-sq-15.json"
    cfg_path.write_text(
        json.dumps(
            {
                "model_name": "inkling-2-mini-sq-15",
                "args": [
                    "--pack",
                    str(pack_dir),
                    "--native",
                    str(native_strata),
                    "--native-dense-gguf",
                    str(native_strata),
                    "--ple-gguf",
                    str(ple_file),
                ],
                "vision": {"mmproj": str(mmproj_file)},
            }
        ),
        encoding="utf-8",
    )

    payload = {
        "schema_version": 1,
        "ok": True,
        "models": [
            {
                "id": "inkling-2-mini-sq-15",
                "name": "inkling-2-mini-sq-15",
                "source_config": str(cfg_path),
                "component_status": "present",
            },
            {
                "id": "broken-model",
                "name": "broken-model",
                "source_config": str(tmp_path / "missing.json"),
                "component_status": "missing",
            },
        ],
    }

    def fake_run(argv, **kwargs):
        assert argv[1:] == ["models", "list", "--output", "json"]
        return subprocess.CompletedProcess(argv, 0, stdout=json.dumps(payload), stderr="")

    monkeypatch.setattr(model_scanner.subprocess, "run", fake_run)

    settings = AppSettings(
        model_folders=[ModelFolder(path=str(models_dir), label="Local", enabled=True)],
        engine_paths={"strata": str(strata_bin)},
    )
    models = scan_local_models(settings, include_ollama=False)
    names = [m.name for m in models]
    assert "inkling-2-mini-sq-15" in names
    # The raw .strata file covered by the run config must not appear twice
    assert "Inkling-2-Mini-SQ-15" not in names
    # Standalone .gguf files must still be discovered for llama.cpp / ollama
    assert "Standalone-Q4_K_M" in names

    st_model = next(m for m in models if m.name == "inkling-2-mini-sq-15")
    assert st_model.format == "strata"
    assert st_model.folder == "Strata"
    assert st_model.path == str(cfg_path)
    assert st_model.quantization == "SQ-15"
    assert st_model.mmproj_path == str(mmproj_file)
    assert st_model.compatible_engines == ["strata"]
    # 100 (native, counted once) + 30 (ple) + 6 (pack/vocab.json) = 136
    assert st_model.size_bytes == 136

    # Empty strata engine path must return nothing without calling subprocess
    monkeypatch.setattr(
        model_scanner.subprocess,
        "run",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("should not run strata when path is empty")),
    )
    empty_settings = AppSettings(model_folders=[ModelFolder(path=str(models_dir), label="Local", enabled=True)])
    models_no_strata = scan_local_models(empty_settings, include_ollama=False)
    assert all(m.folder != "Strata" for m in models_no_strata)
