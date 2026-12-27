"""Stream a custom vision-language checkpoint into BF16, INT8, or INT4 weights.

The registered models are published already quantized. Custom models arrive in
whatever format their author chose, so every tensor is decoded here (BF16/FP16,
FP8, INT8 with or without ConvRot, NVFP4) and the decoder's linear layers are
converted to the requested precision on the GPU while the file is being read.
Vision towers, embeddings, norms, and the output head stay BF16.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable, Mapping

import torch
from torch import nn

from ..vlm_files import (
    VlmBundle,
    convrot_group,
    is_ignorable_tensor,
    metadata_quant_config,
    quantizable,
    read_header,
    read_quant_config,
    text_layer,
)
from .convrot import (
    ConvRotInt4W4A8Linear,
    ConvRotInt8Linear,
    LoadReport,
    _assign_tensor,
    _fuse_quantized_qkv,
    _offload_prefill_towers_if_needed,
    _open_checkpoint,
    _parent_and_leaf,
    _regular_hadamard,
    _replace_child,
    _warm_fused_decode,
)

LayerDevice = Callable[[int], "torch.device | str"]
_CHUNK_ELEMENTS = 32_000_000
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


class NeedsTransformersLoader(RuntimeError):
    """The checkpoint must be restructured by Transformers before it fits the model."""


# --------------------------------------------------------------------------- decoding


def rotate(weight: torch.Tensor, group: int) -> torch.Tensor:
    """Apply the (symmetric, self-inverse) ConvRot rotation along the input axis."""

    matrix = _regular_hadamard(group, weight.device, weight.dtype)
    return weight.reshape(weight.shape[0], -1, group).matmul(matrix).reshape(weight.shape)


def decode_nvfp4(packed: torch.Tensor, tensor_scale: torch.Tensor, block_scales: torch.Tensor) -> torch.Tensor:
    """Decode NVFP4: high nibble first, one FP8 scale per 16 values in the cuBLAS tiled order."""

    rows, columns = packed.shape[0], packed.shape[1] * 2
    blocks = columns // 16
    tiles_down, tiles_across = -(-rows // 128), -(-blocks // 4)
    scales = (
        block_scales.reshape(-1, 32, 4, 4)
        .transpose(1, 2)
        .reshape(tiles_down, tiles_across, 128, 4)
        .permute(0, 2, 1, 3)
        .reshape(tiles_down * 128, tiles_across * 4)[:rows, :blocks]
    )
    table = torch.tensor(_E2M1, device=packed.device, dtype=torch.float32)
    nibbles = torch.stack((packed >> 4, packed & 0x0F), dim=-1).reshape(rows, columns)
    values = table[nibbles.int()].reshape(rows, blocks, 16)
    return (values * (scales.float() * tensor_scale.float()).unsqueeze(-1)).reshape(rows, columns)


def expand_block_scale(scale: torch.Tensor, shape: tuple[int, ...]) -> torch.Tensor:
    """Expand a scalar, per-row, or 128-block FP8 scale so it broadcasts over ``shape``."""

    if scale.numel() == 1 or len(shape) != 2:
        return scale.reshape(-1, *([1] * (len(shape) - 1)))
    scale = scale.reshape(scale.shape[0], -1)
    for axis, size in enumerate(shape):
        count = scale.shape[axis]
        if count in (1, size):
            continue
        if count != -(-size // 128):
            raise ValueError(f"FP8 scale of shape {tuple(scale.shape)} does not fit a weight of shape {shape}")
        scale = scale.repeat_interleave(128, dim=axis).narrow(axis, 0, size)
    return scale


def quantize_rows(rotated: torch.Tensor, qmax: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(int8 values, row scales)`` using a short per-row clipping search."""

    coarse = (1.0, 0.95, 0.9, 0.85, 0.8) if qmax > 7 else (1.0, 0.94, 0.88, 0.82, 0.76, 0.7, 0.64, 0.58)
    fine = () if qmax > 7 else (-0.04, -0.02, 0.02, 0.04)
    values = torch.empty(rotated.shape, dtype=torch.int8, device=rotated.device)
    scales = torch.empty((rotated.shape[0], 1), dtype=torch.float32, device=rotated.device)
    step = max(1, _CHUNK_ELEMENTS // max(1, rotated.shape[1]))
    for start in range(0, rotated.shape[0], step):
        rows = rotated[start : start + step].float()
        peak = rows.abs().amax(dim=1, keepdim=True).clamp_min(1e-30)
        best_alpha = torch.ones_like(peak)
        best_error = torch.full_like(peak, float("inf"))

        def consider(alpha: torch.Tensor) -> None:
            nonlocal best_alpha, best_error
            scale = peak * alpha / qmax
            error = (rows / scale).round_().clamp_(-qmax, qmax).mul_(scale).sub_(rows).square_().sum(1, keepdim=True)
            better = error < best_error
            best_error = torch.where(better, error, best_error)
            best_alpha = torch.where(better, alpha, best_alpha)

        for value in coarse:
            consider(torch.full_like(peak, value))
        center = best_alpha.clone()
        for delta in fine:
            consider((center + delta).clamp(0.4, 1.0))
        scale = peak * best_alpha / qmax
        values[start : start + step] = (rows / scale).round_().clamp_(-qmax, qmax).to(torch.int8)
        scales[start : start + step] = scale
    return values, scales


def pack_int4(values: torch.Tensor) -> torch.Tensor:
    low = values[..., 0::2].to(torch.uint8) & 0x0F
    high = values[..., 1::2].to(torch.uint8) & 0x0F
    return (low | (high << 4)).view(torch.int8).contiguous()


class _Source:
    """Decode the tensors of one safetensors file."""

    def __init__(self, path: Path, device: torch.device) -> None:
        self.header = read_header(path)
        self.handle = _open_checkpoint(path)
        self.device = device

    def __enter__(self) -> "_Source":
        self.handle.__enter__()
        return self

    def __exit__(self, *exc: object) -> None:
        self.handle.__exit__(*exc)

    def raw(self, name: str) -> torch.Tensor:
        return self.handle.get_tensor(name)

    def companion(self, base: str, *leaves: str) -> torch.Tensor | None:
        for leaf in leaves:
            if f"{base}.{leaf}" in self.header.tensors:
                return self.raw(f"{base}.{leaf}").to(self.device)
        return None

    def _int8_layout(self, base: str) -> int:
        """Return the ConvRot group of an INT8 weight, or 0 when it is not rotated."""

        config = read_quant_config(self.header, base) or metadata_quant_config(self.header, base) or {}
        params = config.get("params")
        merged = {**params, **config} if isinstance(params, Mapping) else config
        return int(merged.get("convrot_groupsize") or 256) if merged.get("convrot") else 0

    def int8_rows(self, name: str) -> tuple[torch.Tensor, torch.Tensor, int] | None:
        """Return stored INT8 values, row scales, and rotation group; ``None`` for other formats."""

        base = name.removesuffix(".weight")
        info = self.header.tensors[name]
        if info.dtype != "I8" or f"{base}.pre_quant_scale" in self.header.tensors:
            return None
        scale = self.companion(base, "weight_scale", "scale_weight")
        if scale is None:
            raise ValueError(f"INT8 tensor {name} has no weight_scale")
        values = self.raw(name).to(self.device)
        return values, scale.float().reshape(-1, 1).expand(values.shape[0], 1).contiguous(), self._int8_layout(base)

    def _int8_blocks(self, name: str, scale: torch.Tensor, group: int) -> torch.Tensor:
        """Decode a two-dimensional INT8 weight to BF16 block by block.

        An output head has over 600 million values; expanding it at once needs 5 GiB
        on top of the finished model.
        """

        stored = self.raw(name)
        result = torch.empty(stored.shape, dtype=torch.bfloat16, device=self.device)
        scale = scale.float().reshape(-1, 1).expand(stored.shape[0], 1)
        step = max(1, _CHUNK_ELEMENTS // stored.shape[1])
        for start in range(0, stored.shape[0], step):
            rows = stored[start : start + step].to(self.device).float().mul_(scale[start : start + step])
            result[start : start + step] = rotate(rows, group) if group else rows
        return result

    def plain(self, name: str, *, rotated_group: int = 0) -> torch.Tensor:
        """Return a floating-point tensor, optionally in the ConvRot-rotated basis."""

        info = self.header.tensors[name]
        base = name.removesuffix(".weight") if name.endswith(".weight") else ""
        group = 0
        if base and info.dtype == "I8":
            scale = self.companion(base, "weight_scale", "scale_weight")
            if scale is None:
                raise ValueError(f"INT8 tensor {name} has no weight_scale")
            if not rotated_group and len(info.shape) == 2 and f"{base}.pre_quant_scale" not in self.header.tensors:
                return self._int8_blocks(name, scale, self._int8_layout(base))
            value = self.raw(name).to(self.device).float() * scale.float().reshape(-1, *([1] * (len(info.shape) - 1)))
            group = self._int8_layout(base)
        elif base and info.dtype == "U8" and f"{base}.weight_scale_2" in self.header.tensors:
            value = decode_nvfp4(
                self.raw(name).to(self.device), self.companion(base, "weight_scale_2"), self.companion(base, "weight_scale")
            )
        else:
            value = self.raw(name).to(self.device)
            if info.dtype.startswith("F8"):
                value = value.float()
                # Every one of these names stores the factor that restores the weight.
                scale = self.companion(base, "weight_scale", "scale_weight", "weight_scale_inv") if base else None
                if scale is not None:
                    value = value.mul_(expand_block_scale(scale.float(), tuple(value.shape)))
        pre_scale = self.companion(base, "pre_quant_scale") if base else None
        if group and (group != rotated_group or pre_scale is not None):
            value, group = rotate(value, group), 0
        if pre_scale is not None:
            # The layer multiplies its input by this vector; folding it into the
            # weight columns gives the same product without a second operation.
            value = value.float() * pre_scale.float().reshape(1, -1)
        if rotated_group and group != rotated_group:
            value = rotate(value.float(), rotated_group)
        return value


# --------------------------------------------------------------------------- name mapping


def _target_shapes(model: nn.Module) -> dict[str, tuple[int, ...]]:
    return {name: tuple(value.shape) for name, value in model.state_dict(keep_vars=True).items()}


def map_names(model: nn.Module, bundle: VlmBundle) -> dict[Path, dict[str, str]]:
    """Map every stored tensor to its place in the instantiated model.

    Transformers' own renaming rules run first, so old and new exports of the
    same architecture both work. A checkpoint that needs tensors merged or
    split raises :class:`NeedsTransformersLoader`.
    """

    from transformers.conversion_mapping import get_model_conversion_mapping
    from transformers.core_model_loading import WeightConverter, rename_source_key

    from ..layout import thinker_layout

    targets = _target_shapes(model)
    layout = thinker_layout(model)
    transforms = get_model_conversion_mapping(model) or []
    converters = [item for item in transforms if isinstance(item, WeightConverter)]
    renamings = [item for item in transforms if not isinstance(item, WeightConverter)]
    prefix = getattr(model, "base_model_prefix", None)
    result: dict[Path, dict[str, str]] = {}
    used: set[str] = set()
    unmatched: list[str] = []
    for path in bundle.files:
        mapping: dict[str, str] = {}
        for name in read_header(path).tensors:
            if is_ignorable_tensor(name):
                continue
            source = name.replace("model.lm_head.", "lm_head.", 1) if name.startswith("model.lm_head.") else name
            renamed, pattern = rename_source_key(source, renamings, converters, prefix, targets)
            choices = [renamed] if pattern is None else []
            choices += [source, layout.checkpoint_name(source)]
            target = next((item for item in choices if item in targets), None)
            if target is None:
                if pattern is not None:
                    raise NeedsTransformersLoader(name)
                unmatched.append(name)
                continue
            if target in used:
                raise ValueError(f"Two stored tensors belong to {target}; the files do not fit together.")
            used.add(target)
            mapping[name] = target
        result[path] = mapping
    tied = set(getattr(model, "all_tied_weights_keys", None) or ())
    missing = sorted(name for name in targets if name not in used and name not in tied)
    if missing:
        if bundle.has_config:
            raise NeedsTransformersLoader(missing[0])
        raise ValueError(
            f"{bundle.path.name} does not contain {len(missing)} tensors of a {bundle.title} model "
            f"(for example {missing[0]})."
        )
    decoder_leftovers = [name for name in unmatched if text_layer(name) is not None]
    if decoder_leftovers:
        if bundle.has_config:
            raise NeedsTransformersLoader(decoder_leftovers[0])
        raise ValueError(f"{bundle.path.name} has unknown decoder tensors (for example {decoder_leftovers[0]}).")
    return result


# --------------------------------------------------------------------------- loading


def _place(name: str, device: torch.device, layer_device: LayerDevice | None) -> torch.device:
    position = text_layer(name)
    return torch.device(layer_device(position[0])) if position is not None and layer_device is not None else device


def _quant_module(linear: nn.Linear, precision: str) -> nn.Module:
    kind = ConvRotInt8Linear if precision == "int8" else ConvRotInt4W4A8Linear
    return kind(
        linear.in_features,
        linear.out_features,
        group_size=convrot_group(linear.in_features),
        bias=linear.bias is not None,
        device="meta",
    )


def _store_quantized(module: nn.Module, values: torch.Tensor, scales: torch.Tensor, device: torch.device) -> None:
    packed = pack_int4(values) if isinstance(module, ConvRotInt4W4A8Linear) else values
    module._buffers["weight"] = packed.to(device)
    module._buffers["weight_scale"] = scales.to(device)


def _is_decoder_linear(name: str, module: nn.Module) -> bool:
    position = text_layer(f"{name}.weight")
    return (
        position is not None
        and type(module) is nn.Linear
        and quantizable(position[1], (module.out_features, module.in_features))
    )


def _move_buffers(model: nn.Module, device: torch.device, layer_device: LayerDevice | None) -> None:
    """Move every loaded buffer to its layer's device, whatever the architecture calls its layers."""

    for module_name, module in model.named_modules():
        for leaf, value in list(module._buffers.items()):
            if value is None or value.is_meta:
                continue
            place = _place(f"{module_name}.{leaf}", device, layer_device)
            if value.device != place:
                module._buffers[leaf] = value.to(place)


def _finish(
    model: nn.Module,
    bundle: VlmBundle,
    precision: str,
    device: torch.device,
    layer_device: LayerDevice | None,
    tower_offload: bool,
) -> None:
    if precision != "bf16":
        _fuse_quantized_qkv(model)
    _move_buffers(model, device, layer_device)
    if precision != "bf16":
        _warm_fused_decode(model)
    if tower_offload:
        _offload_prefill_towers_if_needed(model, bundle.files[0], device, force=True)
    left = [name for name, value in model.named_parameters() if value.is_meta]
    left += [name for name, value in model.named_buffers() if value.is_meta]
    if left:
        raise RuntimeError(f"Weights are missing after loading {bundle.path.name}: {', '.join(left[:6])}")
    model.eval()
    if device.type == "cuda":
        torch.cuda.empty_cache()


class _TightPlacement:
    """Move converted tensors to the GPU in groups, after the memory used to convert them is released.

    Written directly, the finished tensors would settle inside the large blocks of the
    conversion and keep them reserved: 4 GiB for a 32B model.
    """

    GROUP_BYTES = 512 * 2**20

    def __init__(self, active: bool) -> None:
        self.active = active
        self._waiting: list[tuple[dict[str, Any], str, torch.device]] = []
        self._bytes = 0

    def staging(self, place: torch.device) -> torch.device:
        return torch.device("cpu") if self.active and place.type == "cuda" else place

    def add(self, holder: dict[str, Any], key: str, place: torch.device) -> None:
        if self.staging(place) != place:
            self._waiting.append((holder, key, place))
            self._bytes += holder[key].nbytes

    def settle(self, *, force: bool = False) -> None:
        if not self._waiting or (self._bytes < self.GROUP_BYTES and not force):
            return
        torch.cuda.empty_cache()
        for holder, key, place in self._waiting:
            value = holder[key]
            if isinstance(value, nn.Parameter):
                value.data = value.data.to(place)
            else:
                holder[key] = value.to(place)
        self._waiting.clear()
        self._bytes = 0


def stream_bundle(
    model: nn.Module,
    bundle: VlmBundle,
    precision: str,
    *,
    device: torch.device | str,
    dtype: torch.dtype = torch.bfloat16,
    layer_device: LayerDevice | None = None,
    tower_offload: bool = False,
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> LoadReport:
    """Fill a meta-initialized model from the bundle's files at ``precision``."""

    started = time.perf_counter()
    target_device = torch.device(device)
    names = map_names(model, bundle)
    qmax = 127 if precision == "int8" else 7
    quantized = plain = done = 0
    total = sum(item.nbytes for path in bundle.files for item in read_header(path).tensors.values())
    with torch.inference_mode(False), torch.no_grad():
        modules = dict(model.named_modules())
        tight = _TightPlacement(precision != "bf16" or bundle.source_precision != "bf16")
        for path, mapping in names.items():
            with _Source(path, target_device) as source:
                # File order keeps the disk reads sequential.
                for name in sorted(mapping, key=lambda item: source.header.tensors[item].offset):
                    stored = values = scales = value = None  # Nothing may hold conversion memory while placing.
                    tight.settle()
                    target = mapping[name]
                    place = _place(target, target_device, layer_device)
                    owner = target.removesuffix(".weight")
                    module = modules.get(owner) if target.endswith(".weight") else None
                    if precision != "bf16" and module is not None and _is_decoder_linear(owner, module):
                        replacement = _quant_module(module, precision)
                        group = replacement.group_size
                        stored = source.int8_rows(name) if precision == "int8" else None
                        if stored is not None and stored[2] == group:
                            values, scales = stored[0], stored[1]
                        else:
                            stored = None
                            values, scales = quantize_rows(source.plain(name, rotated_group=group), qmax)
                        if tuple(values.shape) != (module.out_features, module.in_features):
                            raise ValueError(f"{name} has shape {tuple(values.shape)}, which does not fit {target}")
                        if module.bias is not None and not module.bias.is_meta:
                            replacement._parameters["bias"] = module.bias
                        _store_quantized(replacement, values, scales, tight.staging(place))
                        for leaf in ("weight", "weight_scale"):
                            tight.add(replacement._buffers, leaf, place)
                        _replace_child(model, owner, replacement)
                        modules[owner] = replacement
                        quantized += 1
                    else:
                        value = source.plain(name)
                        current = model.get_parameter_or_buffer(target) if hasattr(
                            model, "get_parameter_or_buffer"
                        ) else model.state_dict(keep_vars=True)[target]
                        if tuple(value.shape) != tuple(current.shape):
                            raise ValueError(
                                f"{name} has shape {tuple(value.shape)}, but {bundle.title} expects {tuple(current.shape)}"
                            )
                        wanted = dtype if current.is_floating_point() else current.dtype
                        _assign_tensor(model, target, value.to(tight.staging(place), dtype=wanted))
                        parent, leaf = _parent_and_leaf(model, target)
                        tight.add(parent._parameters if leaf in parent._parameters else parent._buffers, leaf, place)
                        plain += int(value.ndim == 2)
                    done += source.header.tensors[name].nbytes
                    if progress_cb:
                        progress_cb(done, total, name)
        stored = values = scales = value = None
        tight.settle(force=True)
        model.tie_weights()
        _finish(model, bundle, precision, target_device, layer_device, tower_offload)
    return LoadReport(quantized, plain, done, time.perf_counter() - started)


def convert_loaded(
    model: nn.Module,
    bundle: VlmBundle,
    precision: str,
    *,
    device: torch.device | str,
    layer_device: LayerDevice | None = None,
    tower_offload: bool = False,
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> LoadReport:
    """Quantize and place a model that Transformers already loaded into system RAM."""

    started = time.perf_counter()
    target_device = torch.device(device)
    qmax = 127 if precision == "int8" else 7
    quantized = 0
    with torch.inference_mode(False), torch.no_grad():
        tight = _TightPlacement(True)
        linears = [(name, item) for name, item in model.named_modules() if _is_decoder_linear(name, item)]
        for index, (name, module) in enumerate(linears if precision != "bf16" else ()):
            place = _place(f"{name}.weight", target_device, layer_device)
            replacement = _quant_module(module, precision)
            values, scales = quantize_rows(
                rotate(module.weight.to(target_device).float(), replacement.group_size), qmax
            )
            _store_quantized(replacement, values, scales, tight.staging(place))
            values = scales = None
            for leaf in ("weight", "weight_scale"):
                tight.add(replacement._buffers, leaf, place)
            tight.settle()
            if module.bias is not None:
                replacement._parameters["bias"] = nn.Parameter(module.bias.to(place), requires_grad=False)
            _replace_child(model, name, replacement)
            quantized += 1
            if progress_cb:
                progress_cb(index + 1, len(linears), name)
        tight.settle(force=True)
        del linears
        moved: dict[int, nn.Parameter] = {}
        for module_name, module in model.named_modules():
            for leaf, value in list(module._parameters.items()):
                if value is None:
                    continue
                place = _place(f"{module_name}.{leaf}", target_device, layer_device)
                if value.device == place:
                    continue
                # Tied weights are one Parameter object and must stay one.
                if id(value) not in moved:
                    moved[id(value)] = nn.Parameter(value.to(place), requires_grad=False)
                module._parameters[leaf] = moved[id(value)]
        _finish(model, bundle, precision, target_device, layer_device, tower_offload)
    return LoadReport(quantized, 0, bundle.size_bytes, time.perf_counter() - started)


__all__ = [
    "NeedsTransformersLoader",
    "convert_loaded",
    "decode_nvfp4",
    "map_names",
    "pack_int4",
    "quantize_rows",
    "rotate",
    "stream_bundle",
]
