"""Find the user's own models on disk and describe each one in a line.

Models belong in ``models/custom``: one folder per model, or a single
``.gguf`` / ``.safetensors`` file. Other folders inside ``models`` that the
app did not create, and one optional extra folder, are scanned too. Only file
headers are read, so a scan stays fast with any amount of weights.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .overrides import (
    _check_family_compatibility,
    _clean_path,
    _gguf_files,
    _gguf_groups,
    _is_ctranslate2_folder,
    classify_model_path,
    format_bytes,
)
from .vlm_files import (
    IncompleteCheckpoint,
    describe_tail,
    group_weight_files,
    load_json,
    looks_like_vlm_config,
    weight_files,
)

CUSTOM_FOLDER = "custom"
DEFAULT_BASE_VARIANT = "qwen3_omni_instruct_int4"
MAX_DEPTH = 4
MAX_FOLDERS = 2_000
_SKIPPED = {"hub", "xet", "whisper", "blobs", "snapshots", "refs", "onnx", "original", "__pycache__"}


@dataclass(frozen=True)
class CustomModel:
    """One model found by a scan. ``state`` is ``ready`` or ``incomplete``."""

    path: Path
    title: str
    state: str
    detail: str
    size_bytes: int = 0
    kind: str = ""
    needs_tail: bool = False

    @property
    def ready(self) -> bool:
        return self.state == "ready"

    @property
    def label(self) -> str:
        if self.needs_tail:
            return f"⚠ Needs generation tail · {self.title}"
        return f"{self.title} — {self.detail}" if self.ready else f"⚠ {self.title} — incomplete"


def custom_root() -> Path:
    """Return the folder users put their models into."""

    from . import registry

    return Path(registry.MODELS_DIR) / CUSTOM_FOLDER


def ensure_custom_root() -> Path:
    root = custom_root()
    try:
        root.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    return root


def tail_folders() -> list[Path]:
    """Return the folders searched for a generation tail besides the encoder's own."""

    return [custom_root()]


def _registered_folders() -> set[str]:
    from .registry import MODEL_SPECS

    return {variant.folder_name.casefold() for spec in MODEL_SPECS.values() for variant in spec.variants}


def scan_roots(extra: Any = "") -> list[tuple[Path, bool]]:
    """Return ``(path, recurse)`` pairs in display order."""

    root = custom_root()
    roots: list[tuple[Path, bool]] = [(root, True)]
    skipped = _registered_folders() | _SKIPPED | {CUSTOM_FOLDER}
    try:
        others = sorted((item for item in root.parent.iterdir() if item.is_dir()), key=lambda item: item.name.casefold())
    except OSError:
        others = []
    roots += [(item, True) for item in others if item.name.casefold() not in skipped and not item.name.startswith(".")]
    try:
        loose = any(item.suffix.casefold() in {".gguf", ".safetensors"} for item in root.parent.iterdir())
    except OSError:
        loose = False
    if loose:
        roots.append((root.parent, False))
    library = _clean_path(extra)
    if library is not None:
        roots.append((library, True))
    return roots


def _candidates(folder: Path) -> list[Path]:
    """Return the model paths directly inside one folder."""

    if _is_ctranslate2_folder(folder):
        return []
    found = [group[0] for group in _gguf_groups(_gguf_files(folder))]
    groups = group_weight_files(folder)
    # A config belongs to one checkpoint. In a library each entry must
    # identify its own weights, even next to an unrelated config.json.
    if not found and len(groups) == 1 and (folder / "config.json").is_file():
        if (folder / "model.safetensors.index.json").is_file():
            # An unrelated incomplete index must not hide the only loose file.
            try:
                return [folder] if weight_files(folder, selected=groups[0][0]) else [groups[0][0]]
            except IncompleteCheckpoint:
                return [folder]
        if (folder / "model.safetensors").is_file() or looks_like_vlm_config(load_json(folder / "config.json")):
            return [folder]
    return [*found, *(group[0] for group in groups)]


def _walk(root: Path, recurse: bool) -> list[Path]:
    if root.is_file():
        return [root]
    if not root.is_dir():
        return []
    result: list[Path] = []
    pending: list[tuple[Path, int]] = [(root, 0)]
    visited: set[Path] = set()
    while pending and len(visited) < MAX_FOLDERS:
        folder, depth = pending.pop(0)
        try:
            canonical = folder.resolve(strict=True)
            if canonical in visited:
                continue
            visited.add(canonical)
            result.extend(_candidates(folder))
        except (OSError, RuntimeError):
            continue
        if not recurse or depth >= MAX_DEPTH:
            continue
        try:
            with os.scandir(folder) as entries:
                children = sorted(
                    (
                        Path(entry.path)
                        for entry in entries
                        if entry.is_dir(follow_symlinks=True)
                        and not entry.name.startswith(".")
                        and entry.name.casefold() not in _SKIPPED
                    ),
                    key=lambda item: item.name.casefold(),
                )
        except OSError:
            continue
        pending.extend((child, depth + 1) for child in children)
    return result


def _describe(path: Path) -> CustomModel | None:
    """Return a list entry, or ``None`` for files that are not caption models."""

    title = path.stem if path.is_file() else path.name
    if path.is_file() and path.suffix.casefold() == ".safetensors" and describe_tail(path) is not None:
        return None  # Listed through the encoder it completes.
    try:
        override = classify_model_path(str(path))
    except IncompleteCheckpoint as exc:
        return CustomModel(path, title, "incomplete", str(exc), needs_tail=exc.needs_tail)
    except ValueError:
        return None
    if override is None or override.kind == "ctranslate2":
        return None
    size = override.size_bytes
    if override.kind == "gguf":
        parts = ["GGUF"]
        if override.mmproj is None:
            return CustomModel(
                path,
                title,
                "incomplete",
                f"{path.name} has no mmproj file beside it, so it cannot see images or video. Download the mmproj "
                ".gguf from the same model page into the same folder and scan again.",
                size,
                override.kind,
            )
        size += override.mmproj.stat().st_size
        parts.append("vision + audio" if override.hears_audio else "vision")
    else:
        parts = [override.title or override.model_type or "Transformers"]
        parts.append("vision + audio" if override.hears_audio else "vision")
    return CustomModel(path, title, "ready", " · ".join([*parts, format_bytes(size)]), size, override.kind)


def _scan(roots: list[tuple[Path, bool]]) -> list[CustomModel]:
    seen: set[str] = set()
    models: list[CustomModel] = []
    for root, recurse in roots:
        for path in _walk(root, recurse):
            try:
                key = os.path.normcase(str(path.resolve(strict=False)))
                if key in seen:
                    continue
                seen.add(key)
                entry = _describe(path)
            except (OSError, RuntimeError):
                continue
            if entry is not None:
                models.append(entry)
    models.sort(key=lambda item: (not item.ready, item.title.casefold()))
    return models


def scan_model_path(raw: Any) -> list[CustomModel]:
    """List just the chosen model or the models inside one selected library."""

    path = _clean_path(raw)
    return _scan([(path, True)]) if path is not None else []


def scan_custom_models(extra: Any = "") -> list[CustomModel]:
    """Return every usable or incomplete model in the default and extra locations."""

    return _scan(scan_roots(extra))


def base_variant_for(path: Any, current: str) -> str:
    """Return the registered variant whose prompts and limits suit a custom model.

    The current variant is kept whenever it already works with the model.
    """

    try:
        override = classify_model_path(path)
    except (OSError, ValueError):
        return current
    if override is None:
        return current
    from .registry import MODEL_SPECS

    known = [variant.key for spec in MODEL_SPECS.values() for variant in spec.variants]
    preferred = [DEFAULT_BASE_VARIANT, "timechat_int4", "avocado_int4"]
    for key in dict.fromkeys([current, *preferred, *known]):
        if key not in known:
            continue
        try:
            _check_family_compatibility(override, key, "main")
            return key
        except (KeyError, ValueError):
            continue
    return current


__all__ = [
    "CustomModel",
    "base_variant_for",
    "custom_root",
    "ensure_custom_root",
    "scan_custom_models",
    "scan_model_path",
    "scan_roots",
    "tail_folders",
]
