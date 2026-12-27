"""Custom vision-language models: recognition, scanning, decoding, and loading (v2.1)."""

from __future__ import annotations

import json
import shutil
import struct
from pathlib import Path

import pytest

from vcap.models import custom_models, registry
from vcap.models.custom_models import base_variant_for, scan_custom_models
from vcap.models.overrides import classify_model_path, decoder_layer_count, describe_override, resolve_main_override
from vcap.models.vlm_files import (
    ASSETS_DIR,
    IncompleteCheckpoint,
    describe_tail,
    gguf_metadata,
    inspect_vlm,
    supported_model_types,
)

BASE = "qwen3_omni_instruct_int4"
LAYERS = 4


@pytest.fixture(scope="module")
def tiny(tmp_path_factory: pytest.TempPathFactory):
    """A random Qwen3-VL model small enough for the CPU, saved as a Transformers folder."""

    torch = pytest.importorskip("torch")
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

    config = json.loads((ASSETS_DIR / "qwen3_vl" / "config.json").read_text(encoding="utf-8"))
    config["text_config"].update(
        hidden_size=256, intermediate_size=512, num_hidden_layers=LAYERS, num_attention_heads=4,
        num_key_value_heads=2, head_dim=64, vocab_size=512, tie_word_embeddings=False,
    )
    config["vision_config"].update(
        depth=4, hidden_size=64, intermediate_size=128, num_heads=4, out_hidden_size=256,
        num_position_embeddings=2304, deepstack_visual_indexes=[0, 1, 2],
    )
    config["tie_word_embeddings"] = False
    torch.manual_seed(7)
    model = Qwen3VLForConditionalGeneration(Qwen3VLConfig(**config)).to(torch.bfloat16).eval()
    folder = tmp_path_factory.mktemp("tiny") / "Tiny-Qwen3-VL"
    model.save_pretrained(folder)
    for item in (ASSETS_DIR / "qwen3_vl").iterdir():
        if item.name not in {"config.json", "generation_config.json"}:
            shutil.copyfile(item, folder / item.name)
    model = Qwen3VLForConditionalGeneration.from_pretrained(folder, dtype=torch.bfloat16, attn_implementation="sdpa")
    return folder, model.eval()


def _tensors(folder: Path) -> dict:
    from safetensors.torch import load_file

    return load_file(str(folder / "model.safetensors"))


def _logits(model):
    import torch

    with torch.no_grad():
        # The app only computes the logits of the last position, so compare that one.
        return model(input_ids=torch.arange(3, 40).unsqueeze(0)).logits[:, -1].float()


def _load(path: Path, precision: str):
    from vcap.models.loader import load_model
    from vcap.models.offload import OffloadPlan

    override = resolve_main_override(BASE, str(path), precision=precision)
    return load_model(BASE, device="cpu", gpu_index=0, override=override, offload=OffloadPlan(), attention="sdpa")


def _split(folder: Path, target: Path, first: int, *, tail_name: str = "tiny_generation_tail.safetensors") -> Path:
    """Cut a model into an encoder without output layer and the tail that completes it."""

    from safetensors.torch import save_file

    encoder, tail = {}, {}
    for name, value in _tensors(folder).items():
        if ".layers." in name and "visual" not in name:
            index = int(name.split(".layers.")[1].split(".")[0])
            (encoder if index < first else tail)[name] = value
        elif name.endswith("lm_head.weight") or name.endswith("language_model.norm.weight"):
            tail[name] = value
        else:
            encoder[name] = value
    target.mkdir(parents=True, exist_ok=True)
    path = target / "tiny_encoder.safetensors"
    save_file(encoder, str(path))
    save_file(tail, str(target / tail_name))
    return path


# --------------------------------------------------------------------------- loading


@pytest.mark.parametrize(("precision", "tolerance"), [("bf16", 1e-3), ("int8", 0.05), ("int4", 0.6)])
def test_folder_loads_in_every_precision_like_the_original(tiny, precision: str, tolerance: float) -> None:
    folder, original = tiny
    loaded = _load(folder, precision)
    expected, actual = _logits(original), _logits(loaded.model)
    assert float((actual - expected).norm() / expected.norm()) < tolerance
    assert loaded.load_report.block_swap["precision"] == precision


def test_encoder_with_generation_tail_equals_the_complete_model(tiny, tmp_path: Path) -> None:
    folder, original = tiny
    encoder = _split(folder, tmp_path / "split", 3)
    bundle = inspect_vlm(encoder)
    assert bundle.layer_total == LAYERS and bundle.tail is not None
    assert describe_tail(bundle.tail) == (3, LAYERS, 256)
    assert decoder_layer_count(BASE, str(encoder)) == LAYERS
    expected, actual = _logits(original), _logits(_load(encoder, "bf16").model)
    assert float((actual - expected).norm() / expected.norm()) < 1e-3


def test_renamed_tail_is_found_and_a_wrong_tail_is_refused(tiny, tmp_path: Path) -> None:
    folder, _ = tiny
    renamed = _split(folder, tmp_path / "renamed", 3, tail_name="last_part.safetensors")
    assert inspect_vlm(renamed).tail.name == "last_part.safetensors"
    other = _split(folder, tmp_path / "other", 2)
    (tmp_path / "renamed" / "last_part.safetensors").rename(tmp_path / "wrong.safetensors")
    with pytest.raises(IncompleteCheckpoint):
        inspect_vlm(renamed)
    with pytest.raises(ValueError, match="starts at layer 3"):
        inspect_vlm(other, tail=tmp_path / "wrong.safetensors")
    with pytest.raises(IncompleteCheckpoint, match="generation tail"):
        inspect_vlm(tmp_path / "wrong.safetensors")


# --------------------------------------------------------------------------- decoding


def test_quantizer_round_trip_and_rotation_are_accurate() -> None:
    torch = pytest.importorskip("torch")
    from vcap.models.quant.vlm_checkpoint import quantize_rows, rotate

    torch.manual_seed(1)
    weight = torch.randn(32, 512) * 0.05
    assert torch.allclose(rotate(rotate(weight, 256), 256), weight, atol=1e-6)
    for qmax, limit in ((127, 0.02), (7, 0.2)):
        values, scales = quantize_rows(rotate(weight, 256), qmax)
        restored = rotate(values.float() * scales, 256)
        assert int(values.abs().max()) <= qmax
        assert float((restored - weight).norm() / weight.norm()) < limit


def test_fp8_block_scales_expand_over_the_weight() -> None:
    torch = pytest.importorskip("torch")
    from vcap.models.quant.vlm_checkpoint import expand_block_scale

    assert expand_block_scale(torch.tensor([2.0]), (4, 6)).shape == (1, 1)
    scale = torch.arange(6.0).reshape(2, 3)
    expanded = expand_block_scale(scale, (200, 300))
    assert expanded.shape == (200, 300)
    assert expanded[0, 0] == 0 and expanded[199, 299] == 5 and expanded[127, 128] == 1
    with pytest.raises(ValueError, match="does not fit"):
        expand_block_scale(torch.ones(5, 3), (200, 300))


def test_swapped_layers_stay_in_ram_whatever_the_architecture_calls_them() -> None:
    torch = pytest.importorskip("torch")
    from vcap.models.quant.vlm_checkpoint import _move_buffers

    class Leaf(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("weight", torch.ones(1))

    def tree(path: str) -> torch.nn.Module:
        root = node = torch.nn.Module()
        *parents, last = path.split(".")
        for name in parents:
            node.add_module(name, torch.nn.Module())
            node = getattr(node, name)
        node.add_module(last, Leaf())
        return root

    # SmolVLM: model.text_model.layers; its vision tower also has "layers" but is never swapped.
    for path, device in (
        ("model.text_model.layers.5.self_attn.q_proj.shared", "cpu"),
        ("model.language_model.layers.5.mlp.up_proj", "cpu"),
        ("model.language_model.layers.1.mlp.up_proj", "meta"),
        ("model.vision_model.encoder.layers.5.self_attn.q_proj", "meta"),
    ):
        model = tree(path)
        _move_buffers(model, torch.device("meta"), lambda index: "cpu" if index >= 3 else "meta")
        assert model.get_submodule(path).weight.device.type == device, path


def test_nvfp4_high_nibble_comes_first() -> None:
    torch = pytest.importorskip("torch")
    from vcap.models.quant.vlm_checkpoint import decode_nvfp4

    packed = torch.zeros(128, 32, dtype=torch.uint8)
    packed[0, 0] = 0x2F  # 1.0 then -6.0
    scales = torch.ones(128 * 4)
    decoded = decode_nvfp4(packed, torch.tensor(0.5), scales)
    assert decoded.shape == (128, 64)
    assert decoded[0, :3].tolist() == [0.5, -3.0, 0.0]


# --------------------------------------------------------------------------- scanning and choosing


def _gguf(path: Path, fields: dict[str, object]) -> Path:
    """Write a GGUF header with scalar, string, and string-array fields."""

    def text(value: str) -> bytes:
        raw = value.encode()
        return struct.pack("<Q", len(raw)) + raw

    body = b""
    for key, value in fields.items():
        body += text(key)
        if isinstance(value, bool):
            body += struct.pack("<I?", 7, value)
        elif isinstance(value, list):
            body += struct.pack("<IIQ", 9, 8, len(value)) + b"".join(text(item) for item in value)
        else:
            body += struct.pack("<I", 8) + text(str(value))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, len(fields)) + body + b"\0" * 64)
    return path


def test_scan_lists_ready_and_incomplete_models(tiny, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder, _ = tiny
    models = tmp_path / "models"
    monkeypatch.setattr(registry, "MODELS_DIR", models)
    assert scan_custom_models() == []
    root = custom_models.ensure_custom_root()
    assert root == models / "custom" and root.is_dir()

    shutil.copytree(folder, root / "My Fine-tune")
    encoder = _split(folder, root / "cut", 3)
    (root / "cut" / "tiny_generation_tail.safetensors").unlink()
    _gguf(root / "gguf" / "Vision-Q4_K_M.gguf", {"general.architecture": "qwen3vl"})
    _gguf(root / "gguf" / "mmproj-F16.gguf", {"general.tags": ["a", "b"], "clip.has_vision_encoder": True})
    _gguf(root / "blind" / "NoProjector-Q4_K_M.gguf", {"general.architecture": "qwen3vl"})
    extra = tmp_path / "elsewhere"
    shutil.copytree(folder, extra / "Outside")

    found = {item.title: item for item in scan_custom_models(str(extra))}
    assert found["My Fine-tune"].ready and "vision" in found["My Fine-tune"].detail
    assert found["Outside"].ready
    assert found["Vision-Q4_K_M"].ready and "audio" not in found["Vision-Q4_K_M"].detail
    assert not found["tiny_encoder"].ready and encoder.is_file()
    assert not found["NoProjector-Q4_K_M"].ready and "mmproj" in found["NoProjector-Q4_K_M"].detail
    assert not any("mmproj" in title for title in found)


def test_gguf_metadata_reads_past_string_arrays(tmp_path: Path) -> None:
    path = _gguf(tmp_path / "x.gguf", {"general.tags": ["one", "two"], "clip.has_audio_encoder": False})
    assert gguf_metadata(path)["clip.has_audio_encoder"] is False


def test_vision_model_gets_a_compatible_base_and_never_audio(tiny) -> None:
    folder, _ = tiny
    assert base_variant_for(str(folder), "qwen3_omni_thinking_int4") == "qwen3_omni_thinking_int4"
    assert base_variant_for(str(folder), "timechat_int4") == BASE
    assert base_variant_for("", "timechat_int4") == "timechat_int4"
    override = classify_model_path(str(folder))
    assert override is not None and override.kind == "vlm" and not override.hears_audio
    assert describe_override("main", str(folder), "", BASE)["state"] == "ok"
    # A preset written by hand with an unknown value falls back to the automatic choice.
    assert resolve_main_override(BASE, str(folder), precision="fp3").precision == "auto"


def test_text_only_and_unknown_weights_are_explained(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file

    path = tmp_path / "llama.safetensors"
    save_file({"model.layers.0.self_attn.q_proj.weight": torch.zeros(4, 4), "model.norm.weight": torch.zeros(4)}, str(path))
    with pytest.raises(ValueError, match="without a vision encoder"):
        inspect_vlm(path)


def test_many_architectures_are_supported_without_importing_them() -> None:
    kinds = supported_model_types()
    assert {"qwen3_vl", "qwen2_5_vl", "internvl", "llava_onevision", "smolvlm", "gemma3"} <= kinds


# --------------------------------------------------------------------------- pipeline and UI


def test_job_switches_sound_off_for_a_vision_only_model(tiny, tmp_path: Path) -> None:
    from vcap.pipeline.job import InputItem, JobSpec, OutputSpec
    from vcap.pipeline.runner import _main_override, _same_model_choice, _without_unheard_audio

    folder, _ = tiny
    settings = {
        "model_key": BASE,
        "use_audio_in_video": True,
        "override_video_model_path": str(folder),
        "custom_model_precision": "int8",
        "block_swap_auto": False,
        "blocks_to_swap": 1,
    }
    output = OutputSpec(kind="single", outputs_root=str(tmp_path))
    spec = JobSpec.from_settings(settings, [InputItem("a.mp4")], output)
    assert spec.preprocess.use_audio_in_video and not _without_unheard_audio(spec).preprocess.use_audio_in_video
    assert spec.model.offload.gpu_layers == LAYERS - 1
    assert _main_override(spec.model).precision == "int8"
    assert JobSpec.from_json(spec.to_json()).model.override_precision == "int8"
    other = JobSpec.from_settings({**settings, "custom_model_precision": "int4"}, [InputItem("a.mp4")], output)
    assert not _same_model_choice(spec.model, other.model)
    regular = JobSpec.from_settings({"model_key": BASE, "use_audio_in_video": True}, [InputItem("a.mp4")], output)
    assert _without_unheard_audio(regular) is regular

    from vcap.pipeline.runner import _model_prompt

    def video_prompt(job: JobSpec) -> str:
        return _model_prompt(job, model_family="qwen3_omni_instruct", modality="video").user_prompt

    asked = {**settings, "prompt_preset_id": "qwen3_video_dense"}
    vision = JobSpec.from_settings(asked, [InputItem("a.mp4")], output)
    assert "only about what is visible" in video_prompt(vision)
    builtin = JobSpec.from_settings({**asked, "override_video_model_path": ""}, [InputItem("a.mp4")], output)
    assert "only about what is visible" not in video_prompt(builtin)


def test_picker_choices_keep_a_path_outside_the_scanned_folders(tiny, tmp_path: Path, monkeypatch) -> None:
    from vcap.ui.tabs.caption_tab import custom_model_choices, custom_model_hears_audio

    folder, _ = tiny
    monkeypatch.setattr(registry, "MODELS_DIR", tmp_path / "models")
    choices, summary = custom_model_choices("", str(folder))
    assert choices[0][1] == "" and choices[-1][1] == str(folder)
    assert "Selected path" in summary and folder.name in summary
    assert "No models" not in summary
    assert custom_model_hears_audio("") and not custom_model_hears_audio(str(folder))


@pytest.mark.parametrize("group", [0, 256])
def test_int8_output_head_decodes_in_blocks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, group: int) -> None:

    import torch
    from safetensors.torch import save_file

    from vcap.models.quant import vlm_checkpoint as checkpoint

    weight = torch.randn(37, 512)
    stored = checkpoint.rotate(weight, group) if group else weight
    values, scales = checkpoint.quantize_rows(stored, 127)
    note = json.dumps({"format": "int8_tensorwise", "convrot": bool(group), "convrot_groupsize": group or 256})
    path = tmp_path / "head.safetensors"
    save_file(
        {
            "lm_head.weight": values,
            "lm_head.weight_scale": scales,
            "lm_head.comfy_quant": torch.tensor(list(note.encode()), dtype=torch.uint8),
        },
        path,
    )
    monkeypatch.setattr(checkpoint, "_CHUNK_ELEMENTS", 512 * 5)
    with checkpoint._Source(path, torch.device("cpu")) as source:
        decoded = source.plain("lm_head.weight")
    assert decoded.dtype == torch.bfloat16
    assert (decoded.float() - weight).norm() / weight.norm() < 0.02


def test_prompt_follows_what_the_picked_model_can_hear() -> None:
    from vcap.ui.tabs.caption_tab import custom_model_prompt

    family = "qwen3_omni_instruct"
    assert custom_model_prompt(family, "qwen3_video_dense", False).id == "qwen3_video_visual"
    assert custom_model_prompt(family, "qwen3_video_visual", True).id == "qwen3_video_dense"
    for kept in ("wan22_t2v_dense", "qwen3_image_describe", "custom"):
        assert custom_model_prompt(family, kept, False) is None
    assert custom_model_prompt(family, "qwen3_video_dense", True) is None


def test_extra_folder_survives_a_global_settings_save(tmp_path: Path) -> None:
    from vcap.core.app_settings import load_app_settings, remember_app_setting, save_app_settings

    target = tmp_path / "app_settings.json"
    base = {key: str(tmp_path / key) for key in ("outputs_dir", "temp_dir", "models_dir", "logs_dir")}
    save_app_settings(base, target)
    remember_app_setting("custom_models_dir", str(tmp_path / "mine"), target)
    save_app_settings({**base, "ffmpeg_path": ""}, target)
    assert Path(load_app_settings(target)["custom_models_dir"]).name == "mine"
    with pytest.raises(KeyError):
        remember_app_setting("outputs_dir", "x", target)
