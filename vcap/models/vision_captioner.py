"""Caption and chat wrapper for custom vision-language models.

The selected Qwen3-Omni variant keeps supplying prompts, limits, and
generation defaults, while the loaded model can be any image-text-to-text
architecture. Such a model has no audio encoder. When its processor does not
accept video, the sampled frames are sent as a sequence of images.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Iterable, Mapping

from PIL import Image

from vcap.core.logs import get_log

from .base import GenParams, MediaPart, PreprocessParams
from .omni_common import OmniCaptionerBase, _Prepared

MAX_IMAGE_FRAMES = 32
NO_AUDIO_MESSAGE = "This custom model only sees images and video frames; the sound of the video is not used."


def _attribute(source: Any, name: str) -> int:
    value = getattr(source, name, None)
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def _template_text(processor: Any) -> str:
    template = getattr(processor, "chat_template", None) or getattr(
        getattr(processor, "tokenizer", None), "chat_template", None
    )
    if isinstance(template, Mapping):
        return "\n".join(str(value) for value in template.values())
    return str(template or "")


def _fold_system(conversation: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Move the system text to the start of the first user message."""

    system = [entry for item in conversation if item["role"] == "system" for entry in item["content"]]
    rest = [dict(item) for item in conversation if item["role"] != "system"]
    for item in rest:
        if item["role"] == "user":
            item["content"] = [*system, *item["content"]]
            break
    return rest


# Options with which processors cut one image into several detail tiles.
_TILING_OPTIONS = ("do_image_splitting", "crop_to_patches", "do_pan_and_scan")


class VisionCaptioner(OmniCaptionerBase):
    """Run a custom Transformers vision-language model through the shared caption flow."""

    thinking_mode = True  # Splits <think> blocks when a model writes them; harmless otherwise.

    def __init__(self, loaded: Any) -> None:
        super().__init__(loaded.spec.family, loaded)
        processor = loaded.processor
        images = getattr(processor, "image_processor", None)
        self._pixel_grid = _attribute(images, "patch_size") * _attribute(images, "merge_size")
        self.size_multiple = self._pixel_grid or 28
        self.native_video = getattr(processor, "video_processor", None) is not None and "video" in _template_text(processor)
        self._frame_counts: list[int] = []
        self.model_name = str((loaded.override or {}).get("name") or "The custom model")

    def _validate_capabilities(self, parts: Iterable[MediaPart]) -> None:
        if any(part.type == "audio" for part in parts):
            raise ValueError(
                f"{self.model_name} is a vision model and cannot listen to audio. Caption the video frames or an image, "
                "or select a Qwen3-Omni model for audio."
            )

    def _prepare_media(self, parts: list[MediaPart], pre: PreprocessParams) -> _Prepared:
        has_video = any(part.type in {"video", "video_audio"} for part in parts)
        silent = replace(pre, use_audio_in_video=False)
        self._frame_counts = []
        if has_video and not self.native_video and pre.max_frames > MAX_IMAGE_FRAMES:
            silent = replace(silent, max_frames=MAX_IMAGE_FRAMES, sampling_strategy="uniform")
        prepared = super()._prepare_media(parts, silent)
        if pre.use_audio_in_video and has_video:
            prepared.warnings.append(NO_AUDIO_MESSAGE)
            get_log().log(NO_AUDIO_MESSAGE, scope="caption")
        if not self.native_video and prepared.videos:
            self._videos_to_images(prepared)
        return prepared

    def _videos_to_images(self, prepared: _Prepared) -> None:
        """Replace each video entry by its frames; the order of all media is kept."""

        self._frame_counts = [len(frames) for frames in prepared.videos]
        videos, stills = iter(zip(prepared.videos, prepared.fps_values)), iter(prepared.images)
        content: list[dict[str, Any]] = []
        images: list[Image.Image] = []
        for entry in prepared.content:
            if entry.get("type") == "image":
                images.append(next(stills))
                content.append(entry)
                continue
            if entry.get("type") != "video":
                content.append(entry)
                continue
            frames, fps = next(videos)
            content.append(
                {"type": "text", "text": f"The next {len(frames)} images are frames of one video in time order."}
            )
            for index, frame in enumerate(frames):
                content.append({"type": "text", "text": f"<{index / max(fps, 1e-6):.1f} seconds>"})
                content.append({"type": "image"})
                images.append(Image.fromarray(frame))
        prepared.content, prepared.images = content, images
        prepared.videos, prepared.fps_values = [], []

    def _render_chat(self, history: Any, media_content: Any, system_prompt: Any, gen: GenParams, turn_media: Any = None) -> Any:
        if self.native_video:
            return super()._render_chat(history, media_content, system_prompt, gen, turn_media)

        # Chat places media by turn before decoding it, so the frames of each
        # video are looked up from the decoded material once it is available.
        def expand(entries: Any) -> list[dict[str, Any]]:
            result: list[dict[str, Any]] = []
            for entry in entries:
                if entry.get("type") == "video":
                    count = next(counts, MAX_IMAGE_FRAMES)
                    result.append({"type": "text", "text": f"The next {count} images are frames of one video in time order."})
                    result.extend({"type": "image"} for _ in range(count))
                else:
                    result.append(dict(entry))
            return result

        counts = iter(self._frame_counts)
        wrapped = None if turn_media is None else (lambda index, message: expand(turn_media(index, message)))
        return super()._render_chat(history, expand(media_content), system_prompt, gen, wrapped)

    def _processor_inputs(self, prepared: _Prepared, text: str, pre: PreprocessParams) -> Any:
        kwargs: dict[str, Any] = {"text": [text], "return_tensors": "pt", "padding": True}
        if prepared.images:
            kwargs["images"] = prepared.images
            options: dict[str, Any] = {}
            if self._pixel_grid:
                options["size"] = {
                    "shortest_edge": int(pre.min_pixels or self.spec.limits.min_pixels),
                    "longest_edge": int(pre.max_pixels),
                }
            if self._frame_counts:
                # Tiles suit a single photo; for every frame of a video they would fill the context.
                image_processor = getattr(self.loaded.processor, "image_processor", None)
                options.update({name: False for name in _TILING_OPTIONS if getattr(image_processor, name, None)})
            if options:
                kwargs["images_kwargs"] = options
        if prepared.videos:
            kwargs["videos"] = prepared.videos
            options = {
                "do_sample_frames": False,
                "video_metadata": [
                    {
                        "total_num_frames": len(frames),
                        "fps": float(fps),
                        "frames_indices": list(range(len(frames))),
                        "duration": len(frames) / max(float(fps), 1e-6),
                    }
                    for frames, fps in zip(prepared.videos, prepared.fps_values)
                ],
            }
            if self._pixel_grid:
                # The frames were already scaled to the pixel limit and patch grid.
                options["do_resize"] = False
            kwargs["videos_kwargs"] = options
        inputs = self.loaded.processor(**kwargs)
        self._check_context(int(inputs["input_ids"].shape[-1]))
        return inputs

    def _check_context(self, tokens: int) -> None:
        """Refuse an input the model cannot hold; it would answer with nonsense."""

        config = getattr(self.loaded.model, "config", None)
        text = config.get_text_config() if hasattr(config, "get_text_config") else config
        limit = getattr(text, "max_position_embeddings", None)
        if isinstance(limit, int) and 0 < limit <= tokens:
            raise ValueError(
                f"This input needs {tokens:,} tokens, but {self.model_name} can only read {limit:,}. Lower Max frames "
                "or Max pixels, or split the video into shorter clips."
            )

    def _apply_template(self, conversation: list[dict[str, Any]], **kwargs: Any) -> str:
        if not _template_text(self.loaded.processor):
            raise ValueError(
                f"{self.model_name} has no chat template. Add chat_template.jinja or chat_template.json from the original "
                "model page to its folder."
            )
        try:
            return super()._apply_template(conversation, **kwargs)
        except Exception:
            if not any(item["role"] == "system" for item in conversation):
                raise
            return super()._apply_template(_fold_system(conversation), **kwargs)

    def _generate_extras(self, prepared: _Prepared) -> dict[str, Any]:
        del prepared
        return {}


__all__ = ["MAX_IMAGE_FRAMES", "NO_AUDIO_MESSAGE", "VisionCaptioner"]
