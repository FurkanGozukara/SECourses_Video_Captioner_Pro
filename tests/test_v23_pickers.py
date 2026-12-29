"""Picker behavior and the handoff from UI selections to the real app handlers."""
from __future__ import annotations

import os
import zipfile
from pathlib import Path
from types import SimpleNamespace

import gradio as gr
import pytest

from vcap.ui import components, model_browser as browser
from vcap.ui.app import build_app
from vcap.ui.tabs import chat_tab, dataset_tab, editor_tab, transcribe_tab


@pytest.mark.parametrize(("kind", "expected"), [
    ("directory", []),
    ("destination", []),
    ("archive", ["Inputs.ZIP"]),
    ("metadata", ["metadata.json"]),
    ("ffmpeg", ["ffmpeg", "ffmpeg.exe"]),
    ("toml", ["my dataset.TOML"]),
    ("attachment", ["clip2.mp4", "clip10.mp4"]),
])
def test_picker_filters_and_expands_host_paths(tmp_path, monkeypatch, kind, expected):
    folder = tmp_path / "video jobs Türkçe 日本語"
    (folder / "nested").mkdir(parents=True)
    for filename in ("Inputs.ZIP", "metadata.json", "ffmpeg", "ffmpeg.exe", "ffmpeg.txt",
                     "my dataset.TOML", "clip10.mp4", "clip2.mp4", "notes.txt", "weights.gguf"):
        (folder / filename).touch()
    monkeypatch.setenv("VCAP_PICKER_TEST", str(folder))
    result = browser._list_models(kind, {"path": '"%VCAP_PICKER_TEST%"'}, ("video",))
    assert result["path"] == str(folder)
    assert result["items"][0] == (True, "nested", str(folder / "nested"))
    assert [name for directory, name, path in result["items"] if not directory] == expected
    assert "Models" not in dict(result["locations"])


def test_first_open_finds_parent_and_preserves_output_filename(tmp_path):
    new_path = tmp_path / "future output" / "ad edit.toml"
    request = {"path": new_path.as_uri(), "initial": True}
    assert browser._list_models("toml", request)["path"] == str(tmp_path)
    assert "error" in browser._list_models("toml", dict(request, initial=False))
    assert browser._selected_path("toml", str(tmp_path), str(new_path)) == str(tmp_path / new_path.name)
    assert browser._selected_path("toml", str(tmp_path), "") == str(tmp_path / "dataset_config.toml")
    assert not new_path.parent.exists()


def test_paths_keep_their_parent_and_chat_attachments_accumulate(tmp_path):
    first = tmp_path / "clip.mp4"
    second = tmp_path / "alternate" / "clip.mp4"
    second.parent.mkdir()
    first.touch()
    second.touch()
    wrapped = SimpleNamespace(name=str(first))
    paths = [str(first), str(second)]
    assert components._paths([wrapped, second]) == paths
    assert transcribe_tab._path_values([{"path": first}, second]) == paths
    assert chat_tab._uploaded_paths([wrapped, second]) == paths
    added = browser._selected_path("attachment", str(second), str(first))
    assert added.splitlines() == paths
    assert browser._selected_path("attachment", str(second), added) == added
    initial = browser._list_models("attachment", {"path": added, "initial": True}, ("video",))
    assert initial["path"] == str(second.parent)


def test_split_rerun_ignores_previous_outputs(tmp_path):
    original = tmp_path / "original.mp4"
    original.touch()
    output = tmp_path / "sub_split"
    (output / "original").mkdir(parents=True)
    (output / "original" / "clip_0001.mp4").touch()
    assert dataset_tab._split_sources(tmp_path, output) == [original]
    assert dataset_tab._split_sources(output, tmp_path) == [output / "original" / "clip_0001.mp4"]
    with pytest.raises(ValueError, match="separate"):
        dataset_tab._split_sources(tmp_path, tmp_path)


def test_editor_uses_host_case_for_caption_matching(tmp_path):
    for stem in ("Clip", "clip"):
        (tmp_path / f"{stem}.mp4").touch()
        (tmp_path / f"{stem}.txt").write_text(stem, encoding="utf-8")
    items = editor_tab.scan_folder(tmp_path)
    if os.path.normcase("Clip") == os.path.normcase("clip"):
        assert len(items) == 1
    else:
        assert {Path(item["media_path"]).stem: item["caption"] for item in items} == {
            "Clip": "Clip", "clip": "clip",
        }


def test_shared_host_keeps_the_field_without_a_browse_route():
    ctx = SimpleNamespace(states={"model_browser_access": False})
    with gr.Blocks(analytics_enabled=False) as demo:
        field = browser.path_field(ctx, "directory", elem_id="source", label="Source")
    assert field.elem_id == "source"
    assert not any(isinstance(block, gr.HTML) for block in demo.blocks.values())


@pytest.fixture(scope="module")
def app():
    demo = build_app()
    try:
        yield demo
    finally:
        demo.vcap_context.pipeline_client.shutdown()


def test_all_pickers_update_the_intended_textbox(app):
    blocks = {getattr(block, "elem_id", None): block for block in app.blocks.values()}
    dependencies = app.get_config_file()["dependencies"]
    for name in (
        "vc-input-tabs-output-path", "vc-transcribe-input-tabs-output-path", "vc-input-tabs-zip-path",
        "vc_editor_folder", "vc_recover_metadata", "vc_chat_media_path", "vc_fitness_source",
        "vc_fitness_output", "vc_dataset_root", "vc_dataset_toml", "vc_split_source", "vc_split_output",
        "vc_outputs_dir", "vc_temp_dir", "vc_models_dir", "vc_logs_dir", "vc_ffmpeg_path",
    ):
        field, picker = blocks[name], blocks[f"{name}-browse"]
        assert picker.props["start_id"] == name
        assert isinstance(field, gr.Textbox) and picker.server_fns
        assert any(
            (picker._id, "input") in map(tuple, event["targets"]) and event["outputs"] == [field._id]
            for event in dependencies
        ), name
    for handles in (app.vcap_context.caption_handles, app.vcap_context.transcribe_handles):
        media = handles.media
        picker_id = blocks[f"{media.output_folder.elem_id}-browse"]._id
        toggle = next(
            event for event in dependencies
            if (media.save_next_to_source._id, "change") in map(tuple, event["targets"])
            and event["outputs"] == [picker_id]
        )
        handler = app.fns[toggle["id"]].fn
        assert not handler(True)["visible"] and handler(False)["visible"]


def test_missing_path_clears_preview_and_recovery_rejects_stale_selection(app, tmp_path):
    states = app.vcap_context.states
    result = states["media_mode_handlers"]["path"](str(tmp_path / "missing.mp4"))
    assert not result[-1] and "vc-err" in result[3]
    binding = states["recover_wire_binding"]
    previous = tmp_path / "previous.json"
    selected = tmp_path / "selected.json"
    selected.write_text(
        '{"_meta": {"format": "secourses_vcap_metadata", "version": 1}, "settings": {},'
        '"model_info": {}, "app_version": "test", "items_results": [], "timings": {}}',
        encoding="utf-8",
    )
    values = [entry.default for entry in app.vcap_context.registry.entries()]
    loaded = binding["load_handler"](previous, str(selected), "", *values)
    assert loaded[2]["path"] == str(selected), loaded[1]
    applied = binding["apply_handler"](loaded[2], False, False, str(previous))
    assert all(value == gr.skip() for value in applied[:-1])
    assert "Load the selected metadata" in applied[-1]


def test_local_zip_uses_the_existing_extraction_and_scan(app, tmp_path, monkeypatch):
    monkeypatch.setattr(app.vcap_context, "outputs_dir", tmp_path / "output")
    monkeypatch.setattr(components, "_preview_updates", lambda paths: (None,) * 7)
    archive = tmp_path / "delivery 日本語.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("source/garage.mp4", b"clip")
    blocks = {getattr(block, "elem_id", None): block for block in app.blocks.values()}
    button = blocks["vc-input-tabs-extract"]
    dependency = next(
        event for event in app.get_config_file()["dependencies"]
        if (button._id, "click") in map(tuple, event["targets"])
    )
    assert dependency["inputs"][0] == blocks["vc-input-tabs-zip-path"]._id
    result = app.fns[dependency["id"]].fn(archive, False, "", False, 0, ["video"], "", False)
    assert Path(result[0]).name == "source", result[-1]
    assert [Path(path).name for path in result[-3]] == ["garage.mp4"]
