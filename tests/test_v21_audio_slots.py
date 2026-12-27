"""Sound of a video reaches the processor of older and newer Transformers releases."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from vcap.models.base import PreprocessParams
from vcap.models.omni_common import OmniCaptionerBase, _Prepared


class _Recorder:
    def __call__(self, text=None, audio=None, videos=None, **kwargs):
        self.seen = kwargs
        return kwargs


class _NewMixin:
    def __call__(self, text=None, audio=None, videos=None, audio_from_video_indices=None, **kwargs):
        self.seen = {**kwargs, "audio_from_video_indices": audio_from_video_indices}
        return self.seen


class _NewProcessor(_NewMixin):
    def __call__(self, text=None, audio=None, videos=None, **kwargs):
        return super().__call__(text=text, audio=audio, videos=videos, **kwargs)


def _inputs(processor, with_sound: bool):
    captioner = OmniCaptionerBase.__new__(OmniCaptionerBase)
    captioner.loaded = SimpleNamespace(processor=processor)
    captioner.size_multiple = 28
    prepared = _Prepared()
    prepared.videos = [np.zeros((2, 28, 28, 3), dtype=np.uint8)]
    prepared.fps_values = [2.0]
    prepared.use_audio_in_video = with_sound
    if with_sound:
        prepared.audio = [np.zeros(16_000, dtype=np.float32), np.zeros(8_000, dtype=np.float32)]
        prepared.audio_videos = [0, None]
    return captioner._processor_inputs(prepared, "text", PreprocessParams())


def test_new_processors_learn_which_audio_belongs_to_a_video() -> None:
    seen = _inputs(_NewProcessor(), True)
    assert seen["load_audio_from_video"] is True
    assert seen["audio_from_video_indices"] == [0, None]
    assert "use_audio_in_video" not in seen


def test_older_processors_keep_the_previous_call() -> None:
    seen = _inputs(_Recorder(), True)
    assert seen["use_audio_in_video"] is True
    assert "audio_from_video_indices" not in seen


def test_silent_videos_need_no_assignment() -> None:
    seen = _inputs(_NewProcessor(), False)
    assert seen["audio_from_video_indices"] is None
    assert "load_audio_from_video" not in seen
