"""Regression coverage for authoritative inputs and the caption workspace."""

import pytest

from vcap.core.progress import ProgressEvent
from vcap.pipeline.job import ItemResult, JobResult
from vcap.ui.app import build_app
from vcap.ui.tabs.caption_tab import _caption_label, resolve_caption_inputs_at_start
from vcap.ui.tabs.transcribe_tab import resolve_transcribe_inputs_at_start


@pytest.fixture(scope="module")
def app():
    demo = build_app()
    try:
        yield demo
    finally:
        demo.vcap_context.pipeline_client.shutdown()


def test_caption_options_scroll_with_page_until_compact_mode_selected(app):
    from vcap.ui.theme import build_css

    config = app.get_config_file()
    box = next(c for c in config["components"] if c["props"].get("elem_id") == "vc_compact_options")
    assert box["type"] == "checkbox"
    assert box["props"]["value"] is False
    css = build_css()
    page = css.split("#vc_caption_settings {", 1)[1].split("}", 1)[0]
    assert "overflow: visible" in page and "max-height: none" in page
    compact = css.split(":has(#vc_compact_options input:checked) #vc_caption_settings {", 1)[1].split("}", 1)[0]
    assert "overflow-y: auto" in compact and "max-height: clamp(" in compact


def test_upload_accepts_the_same_text_extensions_as_file_path_only_for_caption(app):
    from vcap.core.paths import MEDIA_EXTENSIONS

    caption = set(app.vcap_context.caption_handles.media.files.file_types)
    transcribe = set(app.vcap_context.transcribe_handles.media.files.file_types)
    assert {".txt", ".md"} <= MEDIA_EXTENSIONS["text"] <= caption
    assert {"image", "video", "audio"} <= caption
    assert transcribe == {"video", "audio"}


def test_previews_cannot_upload_clear_or_write_input_state(app):
    """A rendered/cached preview must never participate in source selection."""
    config = app.get_config_file()
    for handles in (app.vcap_context.caption_handles, app.vcap_context.transcribe_handles):
        media = handles.media
        preview_ids = {media.image._id, media.video._id, media.audio._id}
        for component in config["components"]:
            if component["id"] in preview_ids:
                assert component["props"]["interactive"] is False
        for dependency in config["dependencies"]:
            assert preview_ids.isdisjoint(dependency["inputs"])
            assert all(target not in preview_ids for target, _event in dependency["targets"])


@pytest.mark.parametrize("mode,key,empty", [
    ("upload", "input_files", []),
    ("upload", "input_files", None),
    ("path", "input_path", ""),
    ("path", "input_path", "  "),
    ("folder", "batch_input_folder", ""),
])
@pytest.mark.parametrize("transcribe", [False, True])
def test_cleared_source_never_resurrects_pending_preview(tmp_path, mode, key, empty, transcribe):
    previous = tmp_path / "previous.wav"
    previous.write_bytes(b"previous media")
    resolver = resolve_transcribe_inputs_at_start if transcribe else resolve_caption_inputs_at_start
    if transcribe:
        key = "whisper_" + key
    assert resolver({key: empty}, mode, [str(previous)]) == []


@pytest.mark.parametrize("mode,key", [("upload", "input_files"), ("path", "input_path")])
@pytest.mark.parametrize("transcribe", [False, True])
def test_replaced_source_wins_over_pending_preview(tmp_path, mode, key, transcribe):
    selected = tmp_path / "selected.wav"
    previous = tmp_path / "previous.wav"
    for path in (selected, previous):
        path.write_bytes(b"media")
    resolver = resolve_transcribe_inputs_at_start if transcribe else resolve_caption_inputs_at_start
    if transcribe:
        key = "whisper_" + key
    value = [str(selected)] if mode == "upload" else str(selected)
    assert resolver({key: value}, mode, [str(previous)]) == [str(selected.resolve())]


@pytest.mark.parametrize("source,display", [
    (r"C:\Users\private\Broadcast\Launch.mp4", "Broadcast/Launch.mp4"),
    ("/home/private/Field/Launch.mp4", "Field/Launch.mp4"),
    (r"\\server\share\Launch.mp4", "Launch.mp4"),
    (r"C:\Users\private\Launch.mp4", "Launch.mp4"),
    ("/home/private/Launch.mp4", "Launch.mp4"),
    ("/tmp/gradio/17a6bd96/Launch.mp4", "Launch.mp4"),
    ("/tmp/" + "a" * 64 + "/Launch.mp4", "Launch.mp4"),
    ("<b>/[clip](target)\n.mp4", "＜b＞/［clip］(target) .mp4"),
    ("Launch.mp4", "Launch.mp4"),
    ("", "Text prompt"),
])
def test_caption_label_uses_only_a_short_source(source, display):
    assert _caption_label(source) == f"Output caption · {display}"


def test_caption_label_tracks_displayed_result_across_runs(app, monkeypatch, tmp_path):
    ctx = app.vcap_context
    handles = ctx.caption_handles
    events = app.get_config_file()["dependencies"]
    outputs = next(event["outputs"] for event in events if event.get("api_name") == "caption")
    caption_index = outputs.index(handles.caption._id)
    copy_index = outputs.index(handles.copy_caption._id)
    # Only the job handlers may write this field. A delayed preview cannot relabel a result.
    assert all(
        event["outputs"] == outputs for event in events if handles.caption._id in event["outputs"]
    )
    caption_file = tmp_path / "caption.txt"
    caption_file.write_text("Only the caption.", encoding="utf-8")
    sources = []
    for folder in ("Broadcast", "Field"):
        clip = tmp_path / folder / "Launch.mp4"
        clip.parent.mkdir()
        clip.touch()
        sources.append(str(clip))

    def run_job(spec, sink, token):
        sink.on_item(ProgressEvent(message="Working", item_index=0, status="running"))
        items = [ItemResult(0, spec.inputs[0].path, "video", "done", outputs={"txt": str(caption_file)})]
        if len(spec.inputs) > 1:
            items.append(ItemResult(1, spec.inputs[1].path, "video", "failed"))
        return JobResult(items, {"done": 1, "failed": len(items) - 1}, str(tmp_path), "", 0.1)

    monkeypatch.setattr(ctx.pipeline_client, "run_job", run_job)
    monkeypatch.setattr("vcap.ui.tabs.caption_tab._modality_for_inputs", lambda paths, fallback: fallback)

    def run(files):
        values = ctx.registry.dict_to_values({
            **ctx.registry.defaults(), "input_files": files, "open_output_folder_on_single_finish": False,
        })
        # Simulate a preview that still holds the first source.
        return list(ctx.states["caption_run_handler"](*values, sources[:1], "upload", "video", {}))

    for files, folder in [(sources, "Broadcast"), (sources[1:], "Field")]:
        start, progress, final = run(files)
        assert start[caption_index]["value"] == ""
        assert start[caption_index]["label"] == "Output caption"
        assert "value" not in progress[caption_index] and "label" not in progress[caption_index]
        assert final[caption_index]["label"] == f"Output caption · {folder}/Launch.mp4"
        assert final[caption_index]["value"] == "Only the caption."
        assert final[copy_index]["interactive"] is True

    monkeypatch.setattr(ctx.pipeline_client, "run_job", lambda *_: JobResult(
        [ItemResult(0, sources[0], "video", "failed")], {"failed": 1}, str(tmp_path), "", 0.1,
    ))
    final = run(sources[:1])[-1]
    assert final[caption_index]["label"] == "Output caption"
    assert final[caption_index]["value"] == ""
    assert final[copy_index]["interactive"] is False


def test_caption_actions_output_and_options_share_column_beside_media(app):
    config = app.get_config_file()
    ids = {
        item["props"].get("elem_id"): item["id"]
        for item in config["components"]
    }
    parents = {}
    order = []

    def visit(node, ancestry=()):
        parents[node["id"]] = ancestry
        order.append(node["id"])
        for child in node.get("children", []):
            visit(child, (*ancestry, node["id"]))

    visit(config["layout"])
    handles = app.vcap_context.caption_handles
    workspace = ids["vc_caption_workspace"]
    media = ids["vc_caption_media"]
    results = ids["vc_caption_results"]
    assert parents[media][-1] == parents[results][-1] == workspace
    assert media in parents[handles.media.files._id]
    assert media in parents[handles.media.image._id]
    assert results in parents[handles.caption._id]
    assert results in parents[handles.start._id]
    options = ids["vc_caption_options"]
    assert results in parents[options]
    for button in ("vc_caption_start", "vc_caption_cancel", "vc_copy_caption"):
        assert ids["vc_caption_actions"] in parents[ids[button]]
        assert order.index(ids[button]) < order.index(handles.caption._id)
    assert order.index(handles.caption._id) < order.index(options)
    assert options in parents[ids["vc_caption_settings"]]
    entries = {entry.key: entry.component._id for entry in app.vcap_context.registry.entries()}
    for key in ("model_key", "user_prompt", "system_prompt", "max_new_tokens"):
        assert ids["vc_caption_settings"] in parents[entries[key]]
    assert order.index(entries["user_prompt"]) < order.index(entries["system_prompt"])
    # Both prompts are immediately available when Caption options is open.
    accordions = {item["id"] for item in config["components"] if item["type"] == "accordion"}
    for key in ("user_prompt", "system_prompt"):
        assert accordions.intersection(parents[entries[key]]) == {options}
