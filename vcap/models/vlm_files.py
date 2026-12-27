"""Recognize vision-language checkpoints on disk without importing Torch.

Three layouts are understood:

* a Transformers folder: ``config.json`` plus one or more safetensors files;
* bare safetensors weights without a config, as ComfyUI text-encoder folders
  hold them. The Qwen2.5-VL and Qwen3-VL architecture is read from the tensor
  shapes and the matching tokenizer and processor files ship with the app;
* a Qwen3-VL encoder that was cut after some decoder layers (MiniMax H3 uses
  layers 0-49 of the 64-layer 32B model) together with a *generation tail*
  file holding the remaining layers, the final norm, and the output head.

Only safetensors headers are read here, so the UI can scan folders with
hundreds of gigabytes of weights in milliseconds.
"""

from __future__ import annotations

import copy
import json
import math
import os
import re
import struct
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Mapping

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
PRECISIONS = ("auto", "bf16", "int8", "int4")
PRECISION_LABELS = {"bf16": "BF16", "int8": "INT8 ConvRot", "int4": "INT4 ConvRot"}
CONVROT_GROUPS = (256, 64, 16)

H3_TAIL_REPO = "ethanfel/Qwen3-VL-32B-H3-ComfyUI-Generation-Tails"
H3_TAIL_FILE = "qwen3vl_32b_h3_instruct_generation_tail_50_63_int8_convrot.safetensors"

_DTYPE_BYTES = {
    "BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1,
    "I16": 2, "U16": 2, "F16": 2, "BF16": 2,
    "I32": 4, "U32": 4, "F32": 4, "I64": 8, "U64": 8, "F64": 8,
}
# Tensors stored beside a quantized ``weight``; they never exist in the model itself.
COMPANION_SUFFIXES = (
    "weight_scale_2", "weight_scale_inv", "weight_scale", "comfy_quant", "input_scale", "pre_quant_scale", "scale_weight", "scale_input",
)
SUPPORTED_QUANT_FORMATS = frozenset({"int8_tensorwise", "float8_e4m3fn", "float8_e5m2", "nvfp4"})
_SHARD_RE = re.compile(r"^(?P<stem>.+)-(?P<index>\d{5})-of-(?P<total>\d{5})\.safetensors$", re.IGNORECASE)
_LAYER_RE = re.compile(r"^(?P<prefix>(?:[A-Za-z_]\w*\.)*)layers\.(?P<index>\d+)\.(?P<rest>.+)$")
_NON_TEXT = re.compile(r"visual|vision|audio|image|encoder|resampler|connector|projector|talker|mtp", re.IGNORECASE)
_NORM_RE = re.compile(r"^(?:model\.)?(?:language_model\.)?(?:model\.)?norm\.weight$")
_HEAD_RE = re.compile(r"^(?:model\.)?(?:language_model\.)?lm_head\.weight$")
_EMBED_RE = re.compile(r"^(?:model\.)?(?:language_model\.)?(?:model\.)?embed_tokens\.weight$")
_VISUAL_RE = re.compile(r"^(?:model\.)?visual\.")
_DEEPSTACK = {24: [5, 11, 17], 27: [8, 16, 24]}


class IncompleteCheckpoint(ValueError):
    """The weights are recognized but some of the model is missing."""

    def __init__(self, message: str, *, needs_tail: bool = False) -> None:
        super().__init__(message)
        self.needs_tail = needs_tail


@dataclass(frozen=True)
class TensorInfo:
    dtype: str
    shape: tuple[int, ...]
    offset: int = 0
    nbytes: int = 0


@dataclass(frozen=True)
class WeightHeader:
    path: Path
    metadata: Mapping[str, str]
    tensors: Mapping[str, TensorInfo]


def read_header(path: str | Path) -> WeightHeader:
    """Return the parsed safetensors header; cached while size and mtime match."""

    target = Path(path)
    stat = target.stat()
    return _read_header(str(target), int(stat.st_size), int(stat.st_mtime_ns))


@lru_cache(maxsize=256)
def _read_header(path: str, size: int, mtime_ns: int) -> WeightHeader:
    del mtime_ns
    target = Path(path)
    with target.open("rb") as handle:
        prefix = handle.read(8)
        length = struct.unpack("<Q", prefix)[0] if len(prefix) == 8 else 0
        if not 2 <= length <= min(100_000_000, max(0, size - 8)):
            raise ValueError(f"{target.name} is not a valid safetensors file (the download may be incomplete)")
        raw = handle.read(length)
    try:
        payload = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{target.name} has a damaged safetensors header") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{target.name} has a damaged safetensors header")
    metadata = payload.pop("__metadata__", None) or {}
    data_start = 8 + length
    tensors: dict[str, TensorInfo] = {}
    end = 0
    for name, entry in payload.items():
        try:
            begin, stop = (int(value) for value in entry["data_offsets"])
            tensors[name] = TensorInfo(
                str(entry["dtype"]).upper(), tuple(int(v) for v in entry["shape"]), data_start + begin, stop - begin
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{target.name} has a damaged entry for tensor {name}") from exc
        end = max(end, stop)
    if data_start + end > size:
        missing = (data_start + end - size) / 1e9
        raise IncompleteCheckpoint(f"{target.name} is not completely downloaded: {missing:.1f} GB is missing.")
    return WeightHeader(target, metadata if isinstance(metadata, dict) else {}, tensors)


def read_quant_config(header: WeightHeader, base: str) -> dict[str, Any] | None:
    """Return a ComfyUI ``comfy_quant`` entry for one module, when present."""

    info = header.tensors.get(f"{base}.comfy_quant")
    if info is None or info.nbytes > 65_536:
        return None
    with header.path.open("rb") as handle:
        handle.seek(info.offset)
        raw = handle.read(info.nbytes)
    try:
        value = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def split_companion(name: str) -> tuple[str, str]:
    """Split ``module.weight_scale`` into ``("module", "weight_scale")``; empty suffix otherwise."""

    base, _, leaf = name.rpartition(".")
    return (base, leaf) if leaf in COMPANION_SUFFIXES else (name, "")


def is_ignorable_tensor(name: str) -> bool:
    leaf = name.rpartition(".")[2]
    return leaf in COMPANION_SUFFIXES or leaf in {"scaled_fp8", "inv_freq", "__spacer"} or name == "spiece_model"


def text_layer(name: str) -> tuple[int, str] | None:
    """Return ``(index, remainder)`` when a tensor belongs to a text decoder layer."""

    match = _LAYER_RE.match(name)
    if match is None or _NON_TEXT.search(match.group("prefix")):
        return None
    return int(match.group("index")), match.group("rest")


def convrot_group(in_features: int) -> int:
    """Return the largest ConvRot group that divides a layer's input width, or 0."""

    return next((group for group in CONVROT_GROUPS if in_features and in_features % group == 0), 0)


def quantizable(rest: str, shape: tuple[int, ...]) -> bool:
    """Whether a decoder-layer tensor can be stored as an INT8/INT4 linear weight."""

    if not rest.endswith(".weight") or len(shape) != 2 or min(shape) < 64:
        return False
    if "norm" in rest or ".experts." in rest or re.search(r"(?:^|\.)mlp\.gate\.weight$", rest):
        return False
    return convrot_group(shape[1]) > 0


# --------------------------------------------------------------------------- bundles


@dataclass(frozen=True)
class VlmBundle:
    """Everything the loader needs to build one vision-language model."""

    path: Path
    files: tuple[Path, ...]
    config: Mapping[str, Any]
    model_type: str
    processor_dir: Path
    title: str
    tail: Path | None = None
    source_precision: str = "bf16"
    prequantized: str = ""
    layer_total: int = 0
    notes: tuple[str, ...] = field(default=())

    @property
    def size_bytes(self) -> int:
        return sum(item.stat().st_size for item in self.files if item.is_file())

    @property
    def has_config(self) -> bool:
        return self.path.is_dir() and (self.path / "config.json").is_file()

    def text_config(self) -> Mapping[str, Any]:
        inner = self.config.get("text_config")
        return inner if isinstance(inner, Mapping) else self.config


def load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


@lru_cache(maxsize=1)
def supported_model_types() -> frozenset[str]:
    """Model types the installed Transformers maps to image-text-to-text generation.

    The mapping is read from the package source so a folder scan does not have
    to import Transformers and Torch into the UI process.
    """

    try:
        from importlib.util import find_spec

        spec = find_spec("transformers")
        root = Path(next(iter(spec.submodule_search_locations)))  # type: ignore[union-attr,arg-type]
        source = (root / "models" / "auto" / "modeling_auto.py").read_text(encoding="utf-8")
        start = source.index("MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES = ")
        block = source[start : source.index("\n)", start)]
        names = frozenset(re.findall(r'\(\s*"([^"]+)"\s*,', block))
        if names:
            return names
    except (ImportError, OSError, StopIteration, TypeError, ValueError):
        pass
    return frozenset({"qwen2_vl", "qwen2_5_vl", "qwen3_vl", "qwen3_vl_moe", "gemma3", "llava", "mistral3", "internvl"})


def weight_files(folder: Path, *, selected: Path | None = None) -> tuple[Path, ...]:
    """Find a folder checkpoint, optionally only if it owns the selected file.

    A shared weights directory may also contain an unrelated Transformers
    checkpoint. Its index (including missing shards) must never affect an
    explicit choice outside that checkpoint.
    """

    index = load_json(folder / "model.safetensors.index.json").get("weight_map")
    if isinstance(index, dict) and index:
        names = sorted({str(value) for value in index.values()})
        if selected is not None and all(folder / name != selected for name in names):
            return ()
        missing = [name for name in names if not (folder / name).is_file()]
        if missing:
            raise IncompleteCheckpoint(
                f"{folder.name} is not completely downloaded: {len(missing)} of {len(names)} weight files are missing "
                f"(for example {missing[0]})."
            )
        return tuple(folder / name for name in names)
    single = folder / "model.safetensors"
    if single.is_file():
        return (single,) if selected is None or selected == single else ()
    groups = group_weight_files(folder)
    if selected is not None:
        # No explicit association with the config. Never open unrelated
        # headers to decide whether to honor a file selection in a library.
        return groups[0] if len(groups) == 1 and selected in groups[0] else ()
    models = [group for group in groups if len(groups) == 1 or describe_tail(group[0]) is None]
    if len(models) == 1:
        return models[0]
    if len(models) > 1:
        raise ValueError(f"Found {len(models)} models in {folder.name}. Choose one model from the list or select its file.")
    return ()


def group_weight_files(folder: Path) -> list[tuple[Path, ...]]:
    """Group a folder's safetensors files into models, joining numbered shards."""

    try:
        files = sorted(
            (item for item in folder.iterdir() if item.suffix.casefold() == ".safetensors" and item.is_file()),
            key=lambda item: item.name.casefold(),
        )
    except OSError:
        return []
    groups: dict[str, list[Path]] = {}
    for item in files:
        match = _SHARD_RE.match(item.name)
        key = f"{match.group('stem')}|{match.group('total')}" if match else item.name
        groups.setdefault(os.path.normcase(key), []).append(item)
    return [tuple(value) for value in groups.values()]


def _check_shards(files: tuple[Path, ...]) -> None:
    match = _SHARD_RE.match(files[0].name)
    if match is None:
        return
    total = int(match.group("total"))
    if len(files) != total or any(
        not (part := _SHARD_RE.match(path.name)) or int(part.group("index")) != index
        for index, path in enumerate(files, 1)
    ):
        raise IncompleteCheckpoint(f"Keep all {total} parts of {match.group('stem')} together in this folder.")


def _source_precision(headers: Iterable[WeightHeader]) -> str:
    """Return the precision of the least precise decoder weights: bf16, fp8, int8, or nvfp4."""

    order = {"bf16": 0, "fp8": 1, "int8": 2, "nvfp4": 3}
    found = "bf16"
    for header in headers:
        for name, info in header.tensors.items():
            if text_layer(name) is None or not name.endswith(".weight") or len(info.shape) != 2:
                continue
            kind = "bf16"
            if info.dtype.startswith("F8"):
                kind = "fp8"
            elif info.dtype in {"I8", "U8"}:
                config = read_quant_config(header, name[: -len(".weight")]) or {}
                quant = str(config.get("format") or _metadata_format(header, name[: -len(".weight")]) or "int8_tensorwise")
                if quant not in SUPPORTED_QUANT_FORMATS:
                    raise ValueError(
                        f"{header.path.name} uses the '{quant}' weight format, which cannot be converted here. "
                        "Use the BF16, FP8, INT8 ConvRot, NVFP4, or GGUF version of this model."
                    )
                kind = "nvfp4" if quant == "nvfp4" else "fp8" if quant.startswith("float8") else "int8"
            if order[kind] > order[found]:
                found = kind
            break  # Every decoder layer of one file uses the same format.
    return found


@lru_cache(maxsize=16)
def _metadata_layers(raw: str) -> Mapping[str, Any]:
    try:
        layers = json.loads(raw).get("layers", {})
    except (AttributeError, json.JSONDecodeError):
        return {}
    return layers if isinstance(layers, dict) else {}


def metadata_quant_config(header: WeightHeader, base: str) -> dict[str, Any] | None:
    raw = header.metadata.get("_quantization_metadata")
    value = _metadata_layers(raw).get(base) if raw else None
    return dict(value) if isinstance(value, dict) else None


def _metadata_format(header: WeightHeader, base: str) -> str:
    return str((metadata_quant_config(header, base) or {}).get("format") or "")


def _merged(headers: Iterable[WeightHeader]) -> dict[str, TensorInfo]:
    merged: dict[str, TensorInfo] = {}
    for header in headers:
        merged.update(header.tensors)
    return {name.removeprefix("thinker."): info for name, info in merged.items()}


def _find(tensors: Mapping[str, TensorInfo], suffix: str) -> TensorInfo | None:
    return next((info for name, info in tensors.items() if name.endswith(suffix)), None)


def _infer_qwen_config(tensors: Mapping[str, TensorInfo], layer_total: int) -> tuple[str, dict[str, Any]] | None:
    """Rebuild a Qwen2.5-VL or Qwen3-VL config from tensor shapes."""

    visual = {name.split("visual.", 1)[1]: info for name, info in tensors.items() if _VISUAL_RE.match(name)}
    embed = next((info for name, info in tensors.items() if _EMBED_RE.match(name)), None)
    q_proj = _find(tensors, "layers.0.self_attn.q_proj.weight")
    k_proj = _find(tensors, "layers.0.self_attn.k_proj.weight")
    gate = _find(tensors, "layers.0.mlp.gate_proj.weight")
    if not visual or embed is None or q_proj is None or k_proj is None or gate is None:
        return None
    vocab, hidden = embed.shape
    depth = 1 + max((int(m.group(1)) for m in (re.match(r"blocks\.(\d+)\.", name) for name in visual) if m), default=-1)
    patch = visual.get("patch_embed.proj.weight")
    if patch is None or depth <= 0:
        return None
    tied = not any(_HEAD_RE.match(name) for name in tensors) and not any(
        name.endswith("lm_head.weight") for name in tensors
    )
    q_norm = _find(tensors, "layers.0.self_attn.q_norm.weight")
    if "deepstack_merger_list.0.linear_fc1.weight" in visual and q_norm is not None:
        config = load_json(ASSETS_DIR / "qwen3_vl" / "config.json")
        head_dim = q_norm.shape[0]
        config["text_config"].update(head_dim=head_dim)
        config["vision_config"].update(
            depth=depth,
            hidden_size=patch.shape[0],
            intermediate_size=visual["blocks.0.mlp.linear_fc1.weight"].shape[0],
            num_position_embeddings=visual["pos_embed.weight"].shape[0],
            out_hidden_size=hidden,
            deepstack_visual_indexes=_DEEPSTACK.get(depth, [round(depth * k / 4) - 1 for k in (1, 2, 3)]),
        )
        text, model_type = config["text_config"], "qwen3_vl"
    elif "merger.mlp.0.weight" in visual and "blocks.0.mlp.gate_proj.weight" in visual:
        config = load_json(ASSETS_DIR / "qwen2_5_vl" / "config.json")
        head_dim = 128
        config["vision_config"].update(
            depth=depth,
            hidden_size=patch.shape[0],
            intermediate_size=visual["blocks.0.mlp.gate_proj.weight"].shape[0],
            out_hidden_size=hidden,
        )
        text, model_type = config, "qwen2_5_vl"
    else:
        return None
    text.update(
        hidden_size=hidden,
        intermediate_size=gate.shape[0],
        num_attention_heads=q_proj.shape[0] // head_dim,
        num_key_value_heads=k_proj.shape[0] // head_dim,
        num_hidden_layers=layer_total,
        vocab_size=vocab,
    )
    if model_type == "qwen2_5_vl" and "max_window_layers" in text:
        text["max_window_layers"] = layer_total
    config["tie_word_embeddings"] = tied
    if model_type == "qwen3_vl":
        text["tie_word_embeddings"] = tied
    return model_type, config


def _parameter_label(tensors: Mapping[str, TensorInfo], hidden: int, layers: int) -> str:
    known = {(2048, 28): "2B", (2560, 36): "4B", (4096, 36): "8B", (5120, 64): "32B",
             (2048, 36): "3B", (3584, 28): "7B", (8192, 80): "72B"}
    del tensors
    return known.get((hidden, layers), f"{layers} layers")


def describe_tail(path: Path) -> tuple[int, int, int] | None:
    """Return ``(first layer, layer total, hidden size)`` when a file is a generation tail."""

    try:
        header = read_header(path)
    except (OSError, ValueError):
        return None
    indexes = [item[0] for item in map(text_layer, header.tensors) if item is not None]
    norm = next((info for name, info in header.tensors.items() if _NORM_RE.match(name)), None)
    has_head = any(name.endswith("lm_head.weight") for name in header.tensors)
    if not indexes or min(indexes) == 0 or norm is None or not norm.shape or not has_head or _SHARD_RE.match(path.name):
        return None
    if set(indexes) != set(range(min(indexes), max(indexes) + 1)):
        return None
    return min(indexes), max(indexes) + 1, norm.shape[0]


def find_tail(folders: Iterable[Path], first_layer: int, hidden: int, precision: str = "") -> Path | None:
    """Find a generation tail that continues an encoder, preferring the encoder's own format."""

    seen: set[Path] = set()
    matches: list[tuple[int, int, Path]] = []
    for order, folder in enumerate(folders):
        try:
            # Any file name is accepted beside the encoder; elsewhere the name must say "tail".
            candidates = [*folder.glob("*.safetensors" if order == 0 else "*tail*.safetensors")]
            candidates += folder.glob("*/*tail*.safetensors")
        except OSError:
            continue
        for item in candidates:
            if item in seen:
                continue
            seen.add(item)
            described = describe_tail(item)
            if described is None or described[0] != first_layer or described[2] != hidden:
                continue
            if (first_layer, hidden) == (50, 5120) and described[1] != 64:
                continue
            name = item.name.casefold()
            kind = "int8" if "int8" in name else "nvfp4" if "nvfp4" in name else "bf16"
            rank = 0 if kind == precision else {"int8": 1, "bf16": 2, "nvfp4": 3}[kind]
            matches.append((rank, order, item))
    return min(matches, key=lambda item: (item[0], item[1], item[2].name))[2] if matches else None


def _bare_bundle(
    path: Path,
    files: tuple[Path, ...],
    tail: Path | None,
    tail_folders: Iterable[Path],
) -> VlmBundle:
    """Describe weights that have no ``config.json``."""

    _check_shards(files)
    name = files[0].name if len(files) == 1 else files[0].parent.name
    if len(files) == 1 and describe_tail(files[0]) is not None:
        raise IncompleteCheckpoint(
            f"{name} is a generation tail (only the last layers of a model). Select the matching encoder file; "
            "the tail is joined to it automatically."
        )
    headers = [read_header(item) for item in files]
    tensors = _merged(headers)
    indexes = {item[0] for item in map(text_layer, tensors) if item is not None}
    if not indexes:
        raise ValueError(f"{name} does not contain a language model.")
    if not any(_VISUAL_RE.match(item) or _NON_TEXT.search(item) for item in tensors):
        raise ValueError(f"{name} is a text-only model without a vision encoder, so it cannot look at images or video.")
    layer_count = max(indexes) + 1
    try:
        inferred = _infer_qwen_config(tensors, layer_count)
    except (IndexError, KeyError, ZeroDivisionError) as exc:
        raise ValueError(f"{name} has incomplete vision or language weights. Choose a complete model.") from exc
    if inferred is None:
        raise ValueError(
            f"{name} has no config.json beside it and is not a Qwen2.5-VL or Qwen3-VL model. Put it in its own folder "
            "together with the config.json, tokenizer, and preprocessor files of the original model."
        )
    model_type, config = inferred
    text = config.get("text_config", config)
    hidden = int(text["hidden_size"])
    has_norm = any(_NORM_RE.match(item) for item in tensors)
    notes: list[str] = []
    precision = _source_precision(headers)
    used_tail: Path | None = None
    if not has_norm:
        wanted = tail
        if wanted is None:
            wanted = find_tail([files[0].parent, *tail_folders], layer_count, hidden, precision)
        if wanted is None:
            is_h3 = layer_count == 50 and hidden == 5120
            if is_h3:
                raise IncompleteCheckpoint(
                    "H3 encoder found. It needs a 7.6 GB generation tail to write captions. "
                    "Keep your encoder where it is. In Caption → Model, select Download generation tail. "
                    f"Or save {H3_TAIL_FILE} from {H3_TAIL_REPO} beside the encoder or in models/custom and scan again.",
                    needs_tail=True,
                )
            raise IncompleteCheckpoint(
                f"{name} is an encoder-only file. It stops after layer {layer_count - 1} and has no output "
                "layer, so it cannot write text by itself. Use the complete model instead."
            )
        described = describe_tail(wanted)
        if described is None:
            raise ValueError(f"{wanted.name} is not a generation tail.")
        if described[0] != layer_count or described[2] != hidden:
            raise ValueError(
                f"{wanted.name} starts at layer {described[0]} (width {described[2]}), but {name} ends at layer "
                f"{layer_count - 1} (width {hidden}). Use the tail made for this encoder."
            )
        used_tail = wanted
        tail_header = read_header(wanted)
        tail_precision = _source_precision([tail_header])
        order = ("bf16", "fp8", "int8", "nvfp4")
        precision = max(precision, tail_precision, key=order.index)
        layer_count = described[1]
        text["num_hidden_layers"] = layer_count
        config["tie_word_embeddings"] = False
        text["tie_word_embeddings"] = False
        notes.append(f"Joined with the generation tail {wanted.name}.")
    family = {"qwen3_vl": "Qwen3-VL", "qwen2_5_vl": "Qwen2.5-VL"}[model_type]
    title = f"{family} {_parameter_label(tensors, hidden, layer_count)}" + (" + generation tail" if used_tail else "")
    return VlmBundle(
        path=path,
        files=files + ((used_tail,) if used_tail else ()),
        config=config,
        model_type=model_type,
        processor_dir=ASSETS_DIR / model_type,
        title=title,
        tail=used_tail,
        source_precision=precision,
        layer_total=layer_count,
        notes=tuple(notes),
    )


def looks_like_vlm_config(config: Mapping[str, Any]) -> bool:
    model_type = str(config.get("model_type") or "")
    if model_type in supported_model_types():
        return True
    return any(key in config for key in ("vision_config", "visual", "vision_tower", "mm_vision_tower"))


def _folder_bundle(folder: Path, config: dict[str, Any], files: tuple[Path, ...]) -> VlmBundle:
    model_type = str(config.get("model_type") or "")
    if model_type not in supported_model_types():
        remote = " It ships its own Python code, which this app does not run." if config.get("auto_map") else ""
        raise ValueError(
            f"{folder.name} is a '{model_type or 'unknown'}' model, which the installed Transformers cannot load as a "
            f"vision-language model.{remote} A GGUF version with its mmproj file can run through llama.cpp."
        )
    _check_shards(files)
    quantization = config.get("quantization_config")
    method = ""
    if isinstance(quantization, Mapping):
        method = str(quantization.get("quant_method") or "unknown").casefold()
    if method == "fp8" and str(quantization.get("activation_scheme") or "dynamic") == "dynamic":
        method = ""  # Block-scaled FP8 weights are decoded like the other formats.
    if method:
        package = {"bitsandbytes": "bitsandbytes", "compressed-tensors": "compressed_tensors"}.get(method)
        from importlib.util import find_spec

        if package is None or find_spec(package) is None:
            raise ValueError(
                f"{folder.name} is stored in the '{method}' quantized format, which this app cannot run. Use the "
                "original BF16 weights (they are converted to INT8 or INT4 while loading) or a GGUF version."
            )
    headers = [read_header(item) for item in files]
    tensors = _merged(headers)
    indexes = {item[0] for item in map(text_layer, tensors) if item is not None}
    text = config.get("text_config") if isinstance(config.get("text_config"), Mapping) else config
    layer_total = int(text.get("num_hidden_layers") or 0) if text else 0
    if layer_total and indexes and max(indexes) + 1 < layer_total and not method:
        raise IncompleteCheckpoint(
            f"{folder.name} contains {max(indexes) + 1} of the {layer_total} decoder layers named in its config.json."
        )
    has_processor = any(
        (folder / name).is_file()
        for name in ("tokenizer.json", "tokenizer.model", "vocab.json", "tokenizer_config.json")
    ) and any((folder / name).is_file() for name in ("preprocessor_config.json", "processor_config.json"))
    processor_dir = folder
    notes: list[str] = []
    if not has_processor:
        bundled = ASSETS_DIR / model_type
        if not (bundled / "tokenizer.json").is_file():
            raise IncompleteCheckpoint(
                f"{folder.name} has no tokenizer or preprocessor files. Download them from the original model page into "
                "this folder (tokenizer.json, tokenizer_config.json, preprocessor_config.json)."
            )
        processor_dir = bundled
        notes.append("The folder has no tokenizer or preprocessor files; the built-in ones are used.")
    architecture = next(iter(config.get("architectures") or ()), "") or model_type
    return VlmBundle(
        path=folder,
        files=files,
        config=config,
        model_type=model_type,
        processor_dir=processor_dir,
        title=re.sub(r"(ForConditionalGeneration|ForCausalLM|Model)$", "", str(architecture)) or model_type,
        source_precision="bf16" if method else _source_precision(headers),
        prequantized=method,
        layer_total=layer_total or (max(indexes) + 1 if indexes else 0),
        notes=tuple(notes),
    )


def inspect_vlm(
    path: str | Path,
    *,
    tail: str | Path | None = None,
    tail_folders: Iterable[Path] = (),
) -> VlmBundle:
    """Describe the vision-language model stored at a file or folder.

    Raises :class:`IncompleteCheckpoint` when parts are missing and
    :class:`ValueError` when the weights are not usable.
    """

    target = Path(path)
    explicit_tail = Path(tail) if tail else None
    if explicit_tail is not None and not explicit_tail.is_file():
        raise ValueError(f"The generation tail file does not exist: {explicit_tail}")
    folder = target if target.is_dir() else target.parent
    config = load_json(folder / "config.json")
    if target == folder:
        files = weight_files(folder)
        if not files:
            raise IncompleteCheckpoint(f"No safetensors weights were found in {folder}.")
    else:
        files = weight_files(folder, selected=target) if looks_like_vlm_config(config) else ()
        if not files:
            group = (target,)
            if _SHARD_RE.match(target.name):
                group = next((item for item in group_weight_files(folder) if target in item), group)
            return _bare_bundle(target, group, explicit_tail, tail_folders)
    if config:
        # A cut Qwen encoder still needs its generation tail, even if someone
        # placed the full model's config alongside it in a shared library.
        if len(files) == 1 and config.get("model_type") == "qwen3_vl":
            tensors = read_header(files[0]).tensors
            if any(_VISUAL_RE.match(key) for key in tensors) and not any(_NORM_RE.match(key) for key in tensors):
                return _bare_bundle(files[0], files, explicit_tail, tail_folders)
        return _folder_bundle(folder, config, files)
    return _bare_bundle(target, files, explicit_tail, tail_folders)


# --------------------------------------------------------------------------- planning


def _weight_shape(header: WeightHeader, name: str, info: TensorInfo) -> tuple[int, ...]:
    """Return the unpacked matrix shape (NVFP4 stores two values per byte)."""

    if info.dtype == "U8" and len(info.shape) == 2 and f"{name}_scale_2" in header.tensors:
        return info.shape[0], info.shape[1] * 2
    return info.shape


@lru_cache(maxsize=64)
def _layer_elements(files: tuple[str, ...], signature: tuple[int, ...]) -> tuple[dict[int, list[int]], int, int]:
    """Return per-layer ``[linear elements, linear rows, other bytes]``, non-layer bytes, tower bytes."""

    del signature
    layers: dict[int, list[int]] = {}
    outside = towers = 0
    for path in files:
        header = read_header(path)
        for name, info in header.tensors.items():
            if is_ignorable_tensor(name):
                continue
            shape = _weight_shape(header, name, info)
            count = math.prod(shape)
            position = text_layer(name.removeprefix("thinker."))
            if position is None:
                size = count * 2
                outside += size
                if _VISUAL_RE.match(name):
                    towers += size  # The loader can stage this tower through system RAM.
                continue
            entry = layers.setdefault(position[0], [0, 0, 0])
            if quantizable(position[1], shape):
                entry[0] += count
                entry[1] += shape[0]
            else:
                entry[2] += count * 2
    return layers, outside, towers


def bundle_layout(bundle: VlmBundle, precision: str) -> Any:
    """Return per-layer byte sizes for a bundle converted to ``precision``."""

    from .offload import CheckpointLayout

    signature = tuple(int(item.stat().st_mtime_ns) for item in bundle.files)
    layers, outside, towers = _layer_elements(tuple(str(item) for item in bundle.files), signature)
    count = max(layers, default=-1) + 1
    per_layer = []
    for index in range(count):
        elements, rows, other = layers.get(index, [0, 0, 0])
        weights = elements * 2 if precision == "bf16" else elements + rows * 4 if precision == "int8" else elements // 2 + rows * 4
        per_layer.append(weights + other)
    return CheckpointLayout(
        path=bundle.files[0],
        layer_count=count,
        layer_bytes=tuple(per_layer),
        non_layer_bytes=outside,
        total_bytes=outside + sum(per_layer),
        tower_bytes=towers,
    )


def plan_bundle(
    bundle: VlmBundle,
    precision: str,
    plan: Any,
    hint: Any,
    *,
    family: str = "qwen3_omni_instruct",
    observed_ratio: float = 1.0,
    **memory: Any,
) -> tuple[str, Any, int]:
    """Resolve ``(precision, block-swap budget, activation bytes)`` for one load.

    ``auto`` keeps the best precision whose weights stay completely on the GPU.
    When none does, INT4 is used because it leaves the fewest layers to stream
    from system RAM.
    """

    from .offload import estimate_activation_bytes, plan_block_swap

    requested = str(precision or "auto").casefold()
    if requested not in PRECISIONS:
        raise ValueError(f"Unknown custom model precision: {precision!r}")
    activation = int(estimate_activation_bytes(family, bundle.config, hint, observed_ratio=observed_ratio))
    if requested != "auto":
        candidates = [requested]
    elif bundle.source_precision == "bf16":
        candidates = ["bf16", "int8", "int4"]
    else:
        candidates = ["int8", "int4"]
    chosen = None
    for candidate in candidates:
        chosen = (
            candidate,
            plan_block_swap(plan, bundle_layout(bundle, candidate), activation_bytes=activation, **memory),
            activation,
        )
        if chosen[1].mode == "resident":
            break
    assert chosen is not None
    return chosen


def config_copy(bundle: VlmBundle) -> dict[str, Any]:
    return copy.deepcopy(dict(bundle.config))


# --------------------------------------------------------------------------- GGUF


_GGUF_SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def gguf_metadata(path: str | Path, *, limit: int = 64) -> dict[str, Any]:
    """Read the scalar and string GGUF fields that precede the tokenizer arrays."""

    values: dict[str, Any] = {}
    try:
        with Path(path).open("rb") as handle:

            def unpack(fmt: str) -> Any:
                return struct.unpack(fmt, handle.read(struct.calcsize(fmt)))[0]

            def text() -> str:
                size = unpack("<Q")
                if size > 1_000_000:
                    raise ValueError("oversized GGUF string")
                return handle.read(size).decode("utf-8", errors="replace")

            if handle.read(4) != b"GGUF":
                return {}
            unpack("<I")
            unpack("<Q")
            for _ in range(min(limit, unpack("<Q"))):
                key = text()
                kind = unpack("<I")
                if kind == 8:
                    values[key] = text()
                elif kind == 9:
                    item, count = unpack("<I"), unpack("<Q")
                    if count > 4096 or (item != 8 and item not in _GGUF_SCALARS):
                        break  # The tokenizer tables follow the fields of interest.
                    if item == 8:
                        for _ in range(count):
                            text()
                    else:
                        handle.seek(struct.calcsize(_GGUF_SCALARS[item]) * count, 1)
                else:
                    values[key] = unpack(_GGUF_SCALARS[kind])
    except (KeyError, OSError, struct.error, ValueError):
        pass
    return values


__all__ = [
    "ASSETS_DIR",
    "H3_TAIL_FILE",
    "H3_TAIL_REPO",
    "IncompleteCheckpoint",
    "PRECISIONS",
    "PRECISION_LABELS",
    "VlmBundle",
    "bundle_layout",
    "convrot_group",
    "describe_tail",
    "find_tail",
    "gguf_metadata",
    "group_weight_files",
    "inspect_vlm",
    "looks_like_vlm_config",
    "metadata_quant_config",
    "plan_bundle",
    "quantizable",
    "read_header",
    "read_quant_config",
    "supported_model_types",
    "text_layer",
]
