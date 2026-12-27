"""Explicit models, collections and companion files in a shared weights directory."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest

from tests.test_v21_custom_models import BASE, LAYERS, _load, _logits, _split, tiny
from vcap.models import registry
from vcap.models.custom_models import scan_custom_models, scan_model_path
from vcap.models.overrides import classify_model_path, override_settings_problems, resolve_main_override
from vcap.models.vlm_files import IncompleteCheckpoint, inspect_vlm


def test_selected_h3_file_in_mixed_library_loads_the_encoder_and_tail(tiny, tmp_path, monkeypatch):
    folder, reference = tiny
    monkeypatch.setattr(registry, "MODELS_DIR", tmp_path / "models")
    library = tmp_path / "ComfyUI ü" / "text_encoders"
    encoder = _split(folder, library, 3)
    other = library / "qwen3-vl-4b.safetensors"
    shutil.copyfile(folder / "model.safetensors", other)
    shutil.copyfile(folder / "config.json", library / "config.json")
    quoted = f'  "{encoder}"  '
    assert override_settings_problems({"model_key": BASE, "override_video_model_path": quoted}) == []
    chosen = resolve_main_override(BASE, quoted)
    assert chosen.path == encoder and chosen.tail == library / "tiny_generation_tail.safetensors"
    assert inspect_vlm(encoder).files == (encoder, chosen.tail)
    assert [item.path for item in scan_custom_models(quoted)] == [encoder]
    assert {item.path for item in scan_model_path(library) if item.ready} == {encoder, other}
    with pytest.raises(ValueError, match="Choose one"):
        classify_model_path(library)
    # The loader re-inspects the path, so check actual CPU logits as well.
    expected, actual = _logits(reference), _logits(_load(encoder, "bf16").model)
    assert float((actual - expected).norm() / expected.norm()) < 1e-3


@pytest.mark.parametrize("model_type", ["qwen3_omni_moe", "qwen3_vl"])
def test_unrelated_index_never_controls_an_explicit_file(tiny, tmp_path: Path, model_type):
    folder, _ = tiny
    model = tmp_path / "choice.safetensors"
    shutil.copyfile(folder / "model.safetensors", model)
    (tmp_path / "config.json").write_text(json.dumps({"model_type": model_type}))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"x": "missing-00001-of-00002.safetensors"}})
    )
    chosen = classify_model_path(model)
    assert chosen.path == model and chosen.kind == "vlm"
    assert inspect_vlm(model).files == (model,)
    assert [item.path for item in scan_model_path(tmp_path) if item.ready] == [model]


def test_mixed_configured_folder_gguf_and_loose_model(tiny, tmp_path):
    source, _ = tiny
    library = tmp_path / "models"
    shutil.copytree(source, library)
    assert [item.path for item in scan_model_path(library)] == [library]
    hf = library / "model.safetensors"
    extra = library / "loose.safetensors"
    shutil.copyfile(hf, extra)
    gguf = library / "other.gguf"
    gguf.write_bytes(b"GGUF")
    projector = library / "mmproj-other.gguf"
    projector.write_bytes(b"GGUF")
    assert {item.path for item in scan_model_path(library) if item.ready} == {hf, extra, gguf}
    assert inspect_vlm(hf).has_config and not inspect_vlm(extra).has_config
    assert classify_model_path(gguf).mmproj == projector
    with pytest.raises(ValueError, match="Choose one"):
        classify_model_path(library)


def test_incomplete_encoder_can_use_tail_from_custom_root(tiny, tmp_path, monkeypatch):
    folder, _ = tiny
    monkeypatch.setattr(registry, "MODELS_DIR", tmp_path / "models")
    encoder = _split(folder, tmp_path / "outside", 3)
    shutil.copyfile(folder / "config.json", encoder.parent / "config.json")
    assert inspect_vlm(encoder.parent).tail == encoder.parent / "tiny_generation_tail.safetensors"
    tail = tmp_path / "models" / "custom" / "generation_tail.safetensors"
    tail.parent.mkdir(parents=True)
    (encoder.parent / "tiny_generation_tail.safetensors").rename(tail)
    with pytest.raises(IncompleteCheckpoint, match="encoder-only"):
        inspect_vlm(encoder)
    assert classify_model_path(encoder).tail == tail
    assert not scan_model_path(tail)


def test_h3_download_is_explicit_verified_and_reusable(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import huggingface_hub
    from vcap.models import downloads, overrides, vlm_files
    from vcap.ui.tabs import caption_tab

    monkeypatch.setattr(registry, "MODELS_DIR", tmp_path / "models")
    root = registry.MODELS_DIR / "custom"
    encoder = tmp_path / "ComfyUI" / "h3.safetensors"
    tail = root / vlm_files.H3_TAIL_FILE
    received = []

    def classify(path, *args):
        if path != str(encoder):
            return None
        if not tail.exists():
            raise IncompleteCheckpoint("missing", needs_tail=True)
        return SimpleNamespace(tail=tail)

    def fetch(**options):
        received.append(options)
        destination = options["local_dir"] / options["filename"]
        destination.parent.mkdir(exist_ok=True, parents=True)
        destination.write_bytes(b"fake" if len(received) == 1 else b"good")
        return str(destination)

    monkeypatch.setattr(overrides, "classify_model_path", classify)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fetch)
    monkeypatch.setattr(vlm_files, "describe_tail", lambda path: (50, 64, 5120))
    monkeypatch.setattr(downloads, "_H3_BYTES", 4)
    monkeypatch.setattr(downloads, "_H3_SHA256", hashlib.sha256(b"good").hexdigest())
    msg, button = caption_tab._model_status_update(str(encoder), "", "", "", BASE, "none")
    assert button["visible"] and "H3 encoder found" in msg and vlm_files.H3_TAIL_FILE in msg
    assert not caption_tab._model_status_update("", "", "", "", BASE, "none")[1]["visible"]
    progress = lambda *args, **kwargs: None
    with pytest.raises(ValueError, match="Select"):
        downloads.ensure_h3_tail("", progress)
    assert not received
    with pytest.raises(ValueError, match="Verification failed"):
        downloads.ensure_h3_tail(str(encoder), progress)
    assert not tail.exists()
    assert downloads.ensure_h3_tail(str(encoder), progress) == tail
    assert downloads.ensure_h3_tail(str(encoder), progress) == tail
    assert tail.read_bytes() == b"good" and len(received) == 2
    assert received[0]["repo_id"] == vlm_files.H3_TAIL_REPO
    assert received[0]["revision"] == downloads._H3_REVISION


def test_ambiguous_library_is_checked_once(tmp_path, monkeypatch):
    from vcap.models import custom_models

    calls = []

    def classify(path):
        calls.append(path)
        raise ValueError("Choose a single file")

    monkeypatch.setattr(custom_models, "classify_model_path", classify)
    assert custom_models.base_variant_for(tmp_path, BASE) == BASE
    assert calls == [tmp_path]


def test_caption_controls_choose_from_library_and_keep_external_file(tmp_path, monkeypatch):
    from vcap.ui.app import build_app
    from vcap.ui.tabs import caption_tab

    monkeypatch.setattr(registry, "MODELS_DIR", tmp_path / "models")
    saved = {}
    monkeypatch.setattr(caption_tab, "remember_app_setting", saved.__setitem__)
    monkeypatch.setattr(caption_tab, "load_app_settings", lambda: saved.copy())
    folder = tmp_path / "my models"
    folder.mkdir()
    first = folder / "vision.gguf"
    other = folder / "other.gguf"
    external = tmp_path / "another folder" / first.name
    external.parent.mkdir()
    for file in [first, external]:
        file.write_bytes(b"GGUF")
        (file.parent / "mmproj.gguf").write_bytes(b"GGUF")
    app = build_app()
    try:
        handlers = app.vcap_context.states["custom_model_handlers"]
        result = handlers["apply"](str(folder), "", "", BASE, 0, False)
        assert result[4] == str(first) and saved["custom_models_dir"] == str(folder)
        # Refreshing an unchanged library should leave the built-in model active.
        assert handlers["rescan"](str(folder), str(folder), "", BASE, 0, False)[2]["value"] == ""
        other.write_bytes(b"GGUF")
        result = handlers["apply"](str(folder), str(folder), "", BASE, 0, False)
        assert result[2]["value"] is None
        assert {v for _, v in result[2]["choices"]} == {"", str(first), str(other)}
        status = caption_tab.override_status_html(result[4], "", "", "", BASE, "none", result[1])
        assert "Select a model" in status and "vc-err" not in status
        assert override_settings_problems({"model_key": BASE, "override_video_model_path": result[4]})
        assert handlers["pick"](str(other), BASE, 0, False)[:2] == (str(other), "")
        quoted = f' "{external}" '
        result = handlers["save_folder"](quoted, quoted, str(first), BASE, 0, False)
        assert result[0] == str(folder) and result[4] == str(external)
        assert saved["custom_models_dir"] == str(folder)
        refresh = handlers["rescan"](str(folder), str(folder), str(external), BASE, 0, False)
        assert refresh[2]["value"] == str(external)
        assert handlers["pick"]("", BASE, 0, False)[:2] == ("", "")
    finally:
        app.vcap_context.pipeline_client.shutdown()


def test_selecting_either_gguf_part_opens_the_first_and_checks_completeness(tmp_path):
    parts = [tmp_path / f"Big-{index:05d}-of-00002.gguf" for index in (1, 2)]
    (tmp_path / "mmproj.gguf").write_bytes(b"GGUF")
    parts[1].write_bytes(b"second")
    with pytest.raises(IncompleteCheckpoint, match="all 2 parts"):
        classify_model_path(parts[1])
    assert not scan_model_path(tmp_path)[0].ready
    parts[0].write_bytes(b"first")
    for path in [*parts, tmp_path]:
        model = classify_model_path(path)
        assert model.path == parts[0] and model.size_bytes == 11
    assert [item.path for item in scan_model_path(tmp_path)] == [parts[0]]


def test_sharded_safetensors_and_standalone_model_in_same_library(tiny, tmp_path):
    from safetensors.torch import load_file, save_file

    folder, _ = tiny
    weights = load_file(str(folder / "model.safetensors"))
    parts = [tmp_path / f"One-{index:05d}-of-00002.safetensors" for index in (1, 2)]
    for offset, path in enumerate(parts):
        save_file({name: weights[name] for name in list(weights)[offset::2]}, str(path))
    other = tmp_path / "Two.safetensors"
    shutil.copyfile(folder / "model.safetensors", other)
    shutil.copyfile(folder / "config.json", tmp_path / "config.json")
    assert inspect_vlm(parts[1]).files == tuple(parts)
    assert inspect_vlm(parts[1]).layer_total == LAYERS
    assert {item.path for item in scan_model_path(tmp_path) if item.ready} == {other, parts[0]}
