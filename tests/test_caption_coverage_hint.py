from pathlib import Path
from types import SimpleNamespace

from vcap.pipeline.job import JobSpec, OutputSpec
from vcap.pipeline.runner import _apply_batch_skip
from vcap.ui.components import _folder_scan


def test_caption_scan_explains_incomplete_audio_pass(tmp_path: Path) -> None:
    clip = tmp_path / "clip.mp4"
    clip.touch()
    clip.with_suffix(".txt").write_text("Visual caption", encoding="utf-8")
    spec = JobSpec.from_settings(
        {
            "audio_caption_source": "whisper",
            "video_caption_source": "existing",
            "caption_write_merged": True,
            "caption_txt_only": False,
        },
        [],
        OutputSpec(kind="batch", batch_output_dir=tmp_path, overwrite=False),
    )
    entry = SimpleNamespace(status="pending", path=clip, stem=clip.stem, out_dir=tmp_path)

    _, summary = _folder_scan(
        str(tmp_path), False, save_next_to_source=True, include_caption_coverage=True
    )
    _apply_batch_skip(spec, [entry])
    assert entry.status == "pending"
    assert "1 already captioned" in summary and "0 with audio captions" in summary
    assert "all required caption files" in summary
    assert "missing audio captions" in summary and "merged .txt" in summary
    assert "existing captions will be skipped" not in summary

    (tmp_path / "audio_caption").mkdir()
    (tmp_path / "audio_caption" / "clip.txt").write_text("Speech", encoding="utf-8")
    _apply_batch_skip(spec, [entry])
    assert entry.status == "skipped"


def test_other_folder_hints_are_unchanged(tmp_path: Path) -> None:
    _, captions = _folder_scan(str(tmp_path), False, overwrite=True, include_caption_coverage=True)
    _, transcripts = _folder_scan(
        str(tmp_path), False, existing_item_noun="transcribed", existing_files_label="transcripts"
    )
    assert "existing captions will be replaced" in captions
    assert "existing transcripts will be skipped" in transcripts
