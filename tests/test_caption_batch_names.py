"""The Items table distinguishes repeated filenames without changing job inputs."""

import pytest

from vcap.core.progress import ProgressEvent
from vcap.pipeline.job import InputItem, ItemResult, JobResult
from vcap.ui.app import build_app
from vcap.ui.tabs.caption_tab import _item_display_names, retry_failed_inputs


def test_only_colliding_suffixes_expand():
    items = [
        InputItem(r"C:\Media\Broadcast\Day 1\Launch.mp4"),
        InputItem("/media/Field/Day 1/Launch.mp4"),
        InputItem("/media/Field/Day 2/Launch.mp4"),
        InputItem(r"C:\Media\Broadcast\Day 1\Intro.mp4"),
        InputItem(text_prompt_only=True),
    ]
    assert _item_display_names(items) == [
        "Broadcast/Day 1/Launch.mp4", "Field/Day 1/Launch.mp4", "Day 2/Launch.mp4",
        "Intro.mp4", "Text prompt",
    ]


def test_root_file_and_nested_duplicate_stop_at_selected_folder():
    items = [InputItem("/media/Project/Launch.mp4"), InputItem("/media/Project/Field/Launch.mp4")]
    assert _item_display_names(items, "/media/Project") == ["Launch.mp4", "Field/Launch.mp4"]


@pytest.mark.parametrize("folder", [
    r"C:\Users\private", "/home/private", "/tmp/gradio/17a6bd96", "/tmp/" + "a" * 64,
    r"\\server\share", "/tmp/ab125607-e095-464b-bdf5-43ef39ee48ee",
])
def test_private_parents_never_become_labels(folder):
    items = [InputItem(f"{folder}/Launch.mp4"), InputItem("/media/Field/Launch.mp4")]
    assert _item_display_names(items) == ["Launch.mp4", "Field/Launch.mp4"]


def test_folder_run_keeps_names_through_progress_and_original_retry_paths(monkeypatch, tmp_path):
    root = tmp_path / "input"
    names = ["Broadcast/Launch.mp4", "Field/Launch.mp4"]
    paths = [root / name for name in names]
    for path in paths:
        path.parent.mkdir(parents=True)
        path.touch()
    caption = tmp_path / "caption.txt"
    caption.write_text("Caption to copy.", encoding="utf-8")

    def run_job(spec, sink, token):
        assert [item.path for item in spec.inputs] == list(map(str, paths))
        sink.on_progress(ProgressEvent(message="Working", item_index=0))
        sink.on_item(ProgressEvent(message="Saved", item_index=0, status="done"))
        sink.on_item(ProgressEvent(message="Failed", item_index=1, status="failed"))
        return JobResult([
            ItemResult(0, str(paths[0]), "video", "done", outputs={"txt": str(caption)}),
            ItemResult(1, str(paths[1]), "video", "failed"),
        ], {"done": 1, "failed": 1}, str(tmp_path), "", 0.1)

    monkeypatch.setattr("vcap.core.gpu.list_gpus", lambda: [])
    monkeypatch.setattr("vcap.ui.app.list_gpus", lambda: [])
    monkeypatch.setattr("vcap.ui.tabs.caption_tab._probe_compile_in_child", lambda: "")
    monkeypatch.setattr("vcap.ui.tabs.caption_tab._modality_for_inputs", lambda paths, fallback: fallback)
    app = build_app()
    ctx = app.vcap_context
    try:
        monkeypatch.setattr(ctx.pipeline_client, "run_job", run_job)
        handles = ctx.caption_handles
        outputs = next(event["outputs"] for event in app.get_config_file()["dependencies"]
                       if event.get("api_name") == "caption")
        values = ctx.registry.dict_to_values({
            **ctx.registry.defaults(), "batch_input_folder": str(root), "batch_recursive": True,
            "batch_output_folder": str(tmp_path / "out"),
        })
        statuses = []
        for update in ctx.states["caption_run_handler"](*values, [], "folder", "video", {}):
            rows = update[outputs.index(handles.item_table._id)]
            assert [row[1] for row in rows] == names
            statuses.append([row[2] for row in rows])
        assert statuses[0] == ["queued", "queued"]
        assert ["running", "queued"] in statuses
        assert statuses[-1] == ["done", "failed"]
        state = update[outputs.index(handles.last_outputs_state._id)]
        assert retry_failed_inputs(state)[0] == [str(paths[1])]
        assert update[outputs.index(handles.caption._id)]["value"] == "Caption to copy."
        assert update[outputs.index(handles.copy_caption._id)]["interactive"] is True
    finally:
        ctx.pipeline_client.shutdown()
