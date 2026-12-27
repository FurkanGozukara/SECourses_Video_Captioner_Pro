"""Qwen3-Omni Instruct captions must not circle around one sentence with the default settings."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from vcap.models.registry import MODEL_SPECS, variant_to_family
from vcap.pipeline.job import InputItem, JobSpec, OutputSpec
from vcap.prompts.presets import PRESETS, get_preset

VERBATIM = {
    "asr_clean",
    "asr_clean_punctuated",
    "asr_timestamped_srt",
    "asr_translate",
    "lyrics",
    "closed_captions_sdh",
    "speaker_diarized_transcript",
    "qwen3_ocr",
}
INSTRUCT = "qwen3_omni_instruct"


def _family_default(family: str) -> float:
    return next(p.default for p in MODEL_SPECS[family].param_schema if p.name == "repetition_penalty")


def _job_penalty(variant: str, prompt: str, **settings) -> float:
    values = {"model_key": variant, "prompt_preset_id": prompt, **settings}
    return JobSpec.from_settings(values, [InputItem("clip.mp4")], OutputSpec()).generation.repetition_penalty


def test_only_instruct_has_a_default_penalty():
    assert {family: _family_default(family) for family in MODEL_SPECS} == {
        family: 1.05 if family == INSTRUCT else 1.0 for family in MODEL_SPECS
    }


@pytest.mark.parametrize("variant", ["qwen3_omni_instruct_int4", "qwen3_omni_instruct_gguf_q4"])
def test_instruct_prompts_use_the_default_except_word_for_word_tasks(variant):
    prompts = [preset.id for preset in PRESETS if INSTRUCT in preset.applies_to_models]
    assert VERBATIM < set(prompts)
    for prompt in prompts:
        assert _job_penalty(variant, prompt) == (1.0 if prompt in VERBATIM else 1.05), prompt


def test_shared_prompts_leave_other_models_unchanged():
    for family in ("avocado", "timechat"):
        for preset in PRESETS:
            if family in preset.applies_to_models:
                assert _job_penalty(f"{family}_int4", preset.id) == 1.0, preset.id


def test_an_explicit_value_still_wins():
    assert _job_penalty("qwen3_omni_instruct_int4", "qwen3_video_dense", repetition_penalty=1.0) == 1.0


def test_shipped_presets_match_the_defaults():
    folder = Path(__file__).resolve().parents[1] / "presets_default"
    for path in folder.glob("*.json"):
        values = json.loads(path.read_text(encoding="utf-8"))["settings"]
        default = _family_default(variant_to_family(values["model_key"]))
        wanted = get_preset(values["prompt_preset_id"]).generation_overrides.get("repetition_penalty", default)
        assert values["repetition_penalty"] == wanted, path.name
