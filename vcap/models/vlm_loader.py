"""Load any supported custom vision-language model for the shared caption flow.

Weights are streamed from disk and converted on the GPU to the precision that
fits the card (see :mod:`vcap.models.quant.vlm_checkpoint`). Architectures
whose files must be restructured first go through Transformers in system RAM
and are converted afterwards. Decoder layers that do not fit are block-swapped
exactly like those of the registered models.
"""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any

from vcap.core.logs import get_log

from .block_swap import BlockSwapManager
from .offload import BudgetHint, OffloadPlan, observed_activation_ratio, pinned_ram_budget_bytes
from .vlm_files import PRECISION_LABELS, VlmBundle, config_copy, inspect_vlm, plan_bundle


def _host_memory() -> tuple[int | None, int | None]:
    try:
        import psutil

        memory = psutil.virtual_memory()
        return int(memory.available), int(memory.total)
    except Exception:
        return None, None


def _config(bundle: VlmBundle) -> Any:
    from transformers import AutoConfig

    if bundle.has_config:
        config = AutoConfig.from_pretrained(bundle.path, local_files_only=True, trust_remote_code=False)
        if not bundle.prequantized and getattr(config, "quantization_config", None) is not None:
            del config.quantization_config  # The weights are decoded while streaming.
        return config
    values = config_copy(bundle)
    return AutoConfig.for_model(values.pop("model_type"), **values)


def _empty_model(config: Any, attention: str, dtype: Any) -> tuple[Any, str]:
    """Create the model without weights; fall back to SDPA for unsupported attention."""

    from accelerate import init_empty_weights
    from transformers import AutoModelForImageTextToText

    # Buffers are computed normally: they are small and not part of the files.
    for choice in dict.fromkeys((attention, "sdpa", "eager")):
        try:
            with init_empty_weights(include_buffers=False):
                return AutoModelForImageTextToText.from_config(
                    config, dtype=dtype, attn_implementation=choice, trust_remote_code=False
                ), choice
        except (ImportError, ValueError) as exc:
            if choice == "eager":
                raise
            get_log().warn(f"{type(config).__name__} cannot use {choice} attention ({exc}).", scope="attention")
    raise AssertionError("unreachable")


def decoder_layers(model: Any, count: int) -> Any:
    """Return the text decoder's layer list."""

    import torch

    from .layout import language_model

    layers = getattr(language_model(model), "layers", None)
    if isinstance(layers, torch.nn.ModuleList) and len(layers) == count:
        return layers
    for name, module in model.named_modules():
        if (
            isinstance(module, torch.nn.ModuleList)
            and name.rpartition(".")[2] == "layers"
            and len(module) == count
            and not any(word in name for word in ("vis", "audio", "encoder"))
        ):
            return module
    raise RuntimeError(f"Block swap could not find the {count} text decoder layers of {type(model).__name__}")


def _processor(bundle: VlmBundle) -> Any:
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(bundle.processor_dir, local_files_only=True, trust_remote_code=False)
    if getattr(processor, "tokenizer", None) is None:
        raise ValueError(f"{bundle.processor_dir} has no usable processor files for a vision-language model")
    return processor


def _generation_config(model: Any, bundle: VlmBundle, processor: Any) -> None:
    """Keep the model's own stop tokens; the UI supplies every sampling value."""

    from transformers import GenerationConfig

    config = None
    for folder in (bundle.path if bundle.has_config else None, bundle.processor_dir):
        if folder is not None and (Path(folder) / "generation_config.json").is_file():
            try:
                config = GenerationConfig.from_pretrained(folder, local_files_only=True)
                break
            except Exception as exc:
                get_log().warn(f"Could not read generation_config.json: {exc}", scope="models")
    if config is None:
        config = getattr(model, "generation_config", None) or GenerationConfig.from_model_config(model.config)
    tokenizer = processor.tokenizer
    stops = config.eos_token_id
    stop_ids = [stops] if isinstance(stops, int) else [int(value) for value in stops or ()]
    if isinstance(tokenizer.eos_token_id, int) and tokenizer.eos_token_id not in stop_ids:
        stop_ids.append(tokenizer.eos_token_id)
    known = tokenizer.get_vocab()
    for token in ("<|im_end|>", "<end_of_turn>", "<|eot_id|>", "<end_of_utterance>"):
        if token in known and known[token] not in stop_ids:
            stop_ids.append(int(known[token]))
    if not stop_ids:
        raise ValueError(f"{bundle.path.name} defines no end-of-text token")
    pad = tokenizer.pad_token_id if isinstance(tokenizer.pad_token_id, int) else config.pad_token_id
    config.eos_token_id = stop_ids
    config.pad_token_id = int(pad) if isinstance(pad, int) and pad >= 0 else stop_ids[0]
    model.generation_config = config


def load_vlm_model(
    variant: Any,
    override: Any,
    *,
    spec: Any,
    device: str,
    gpu_index: int,
    attention: str = "auto",
    offload: OffloadPlan | None = None,
    dtype: Any = None,
    progress_cb: Any = None,
    budget_hint: BudgetHint | None = None,
    last_token_logits: bool = True,
    runtime: Any = None,
    compile_model: bool = False,
) -> Any:
    """Load a ``vlm`` override and return the common :class:`LoadedModel`."""

    import torch

    from . import loader
    from .attention import resolve as resolve_attention
    from .custom_models import tail_folders
    from .overrides import override_variant
    from .quant.convrot import _regular_hadamard
    from .quant.vlm_checkpoint import NeedsTransformersLoader, convert_loaded, stream_bundle

    started = time.perf_counter()
    bundle = inspect_vlm(override.path, tail=override.tail, tail_folders=tail_folders())
    plan = offload or OffloadPlan()
    if plan.uses_legacy_offload:
        loader._emit(progress_cb, "Custom models use block swap instead of Accelerate offload.")
        plan = OffloadPlan(vram_reserve_gb=plan.vram_reserve_gb, pin_cpu=plan.pin_cpu)
    dtype = torch.bfloat16 if dtype is None else dtype
    resolved_attention, _ = resolve_attention(attention, spec.family, dtype)
    torch_device = torch.device(device)
    cuda = bool(torch.cuda.is_available() and torch_device.type == "cuda")
    free = total = others = cap = 0
    if cuda:
        free, total, others = loader._measure_vram(torch, torch_device, gpu_index)
        cap = loader._apply_vram_hard_cap(
            torch,
            torch_device,
            total_vram_bytes=total,
            other_vram_bytes=others,
            enabled=bool(getattr(runtime, "vram_hard_cap", True)),
        )
    ram_available, ram_total = _host_memory()
    activation_key = f"custom:{override.path}"
    precision, budget, activation = plan_bundle(
        bundle,
        "bf16" if bundle.prequantized else override.precision,
        plan if cuda else OffloadPlan(gpu_layers="all"),
        budget_hint,
        family=spec.family,
        observed_ratio=observed_activation_ratio(activation_key),
        free_vram_bytes=free,
        total_vram_bytes=total,
        ram_available_bytes=ram_available,
        ram_total_bytes=ram_total,
    )
    loader._emit(
        progress_cb, f"Loading {override.name} ({bundle.title}) as {PRECISION_LABELS[precision]}", 0.0
    )
    for note in (*bundle.notes, *budget.notes):
        loader._emit(progress_cb, note)

    def layer_device(index: int) -> str:
        return "cpu" if index >= budget.resident_layers else str(device)

    last = [-1.0]

    def on_tensor(done: int, count: int, name: str) -> None:
        fraction = done / max(count, 1)
        if fraction >= last[0] + 0.02 or done >= count:
            last[0] = fraction
            loader._emit(progress_cb, f"Loading model {int(fraction * 100):3d}% - {name}", fraction)

    placement = {
        "device": torch_device,
        "layer_device": layer_device if budget.swapped_layers else None,
        "tower_offload": bool(cuda and budget.stage_towers),
        "progress_cb": on_tensor,
    }
    config = _config(bundle)
    try:
        # Built first in every case: it also settles which attention the model supports.
        model, resolved_attention = _empty_model(config, resolved_attention, dtype)
        if bundle.prequantized:
            raise NeedsTransformersLoader(bundle.prequantized)
        report = stream_bundle(model, bundle, precision, dtype=dtype, **placement)
    except NeedsTransformersLoader as exc:
        from transformers import AutoModelForImageTextToText

        get_log().log(f"Transformers restructures this checkpoint while loading ({exc}).", scope="models")
        model = None
        gc.collect()
        direct = bool(bundle.prequantized) or (precision == "bf16" and budget.swapped_layers == 0)
        model = AutoModelForImageTextToText.from_pretrained(
            bundle.path,
            config=config,
            dtype=dtype,
            device_map={"": str(device) if direct else "cpu"},
            attn_implementation=resolved_attention,
            local_files_only=True,
            trust_remote_code=False,
        )
        if bundle.prequantized:
            report = None
            model.eval()
        else:
            report = convert_loaded(model, bundle, precision, **placement)
    manager = None
    if budget.swapped_layers > 0 and not bundle.prequantized:
        manager = BlockSwapManager.install(
            model,
            decoder_layers(model, budget.layer_count),
            resident=budget.resident_layers,
            slots=budget.slots,
            device=torch_device,
            pin=plan.pin_cpu,
            pin_budget_bytes=pinned_ram_budget_bytes(plan, ram_total or ram_available or 0) if ram_total else None,
            log=lambda message: loader._emit(progress_cb, message),
        )
    if precision != "bf16":
        _regular_hadamard(256, torch_device, dtype)
    gc.collect()
    loader._trim_host_working_set()
    if last_token_logits:
        loader._install_last_token_logits_hook(model, True)
    processor = _processor(bundle)
    _generation_config(model, bundle, processor)
    warnings: list[str] = []
    if compile_model:
        warnings.append("torch.compile is not used for custom vision models.")
        loader._emit(progress_cb, warnings[0])
    summary = {**budget.summary(), **(manager.summary() if manager is not None else {}), "precision": precision}
    peak = torch.cuda.max_memory_allocated(torch_device) / 1024**3 if cuda else 0.0
    load_report = loader.LoadReport(
        seconds=time.perf_counter() - started,
        peak_vram_gb=float(peak),
        checkpoint_bytes=bundle.size_bytes,
        attention=resolved_attention,
        device_map={"": str(device)},
        quantized_layers=int(getattr(report, "quantized_layers", 0) or 0),
        bf16_layers=int(getattr(report, "bf16_layers", 0) or 0),
        warnings=tuple(warnings),
        block_swap=summary,
        resident_bytes=int(torch.cuda.memory_allocated(torch_device)) if cuda else 0,
        activation_estimate_bytes=activation,
        vram_cap_bytes=cap,
    )
    loaded = loader.LoadedModel(
        model,
        processor,
        spec,
        override_variant(variant, override),
        load_report,
        str(device),
        dtype,
        resolved_attention,
        plan,
        override.path if override.path.is_dir() else override.path.parent,
        gpu_index,
        override={**override.to_dict(), "precision": precision},
        activation_key=activation_key,
    )
    loader._emit(
        progress_cb,
        f"Model ready on GPU {gpu_index} in {load_report.seconds:.1f}s as {PRECISION_LABELS[precision]}; "
        f"peak VRAM {load_report.peak_vram_gb:.2f} GiB",
        1.0,
    )
    return loaded


__all__ = ["PRECISION_LABELS", "decoder_layers", "load_vlm_model"]
