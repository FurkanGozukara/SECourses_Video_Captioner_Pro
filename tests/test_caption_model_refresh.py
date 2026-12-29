"""Caption jobs refresh the selected checkpoint after on-demand downloads."""

import pytest

from vcap.core.progress import ProgressEvent
from vcap.core.subprocess_runner import CancelledError
from vcap.models import registry
from vcap.pipeline.job import ItemResult, JobResult
from vcap.ui.app import build_app
from vcap.ui.tabs import caption_tab


@pytest.fixture(scope="module")
def app():
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("vcap.core.gpu.list_gpus", lambda: [])
        patch.setattr("vcap.ui.app.list_gpus", lambda: [])
        patch.setattr("vcap.core.gpu.resource_snapshot", lambda *_: {})
        patch.setattr(caption_tab, "resource_snapshot", lambda *_: {})
        patch.setattr(caption_tab, "_probe_compile_in_child", lambda: "")
        patch.setattr(caption_tab, "_modality_for_inputs", lambda paths, fallback: fallback)
        patch.setattr("vcap.ui.tabs.health_tab._runtime_report", lambda: "")
        patch.setattr("vcap.ui.tabs.health_tab._compile_report", lambda: "")
        demo = build_app()
        try:
            yield demo
        finally:
            demo.vcap_context.pipeline_client.shutdown()


@pytest.mark.parametrize("mode", ["upload", "folder", "retry"])
def test_caption_model_refresh(app, monkeypatch, tmp_path, mode):
    ctx = app.vcap_context
    handles = ctx.caption_handles
    button = {"upload": handles.start, "folder": handles.hotkey_start, "retry": handles.retry_failed}[mode]
    run = next(e for e in app.fns.values() if (button._id, "click") in e.targets)
    index = run.outputs.index(handles.ready_refresh)
    refresh = next(e for e in app.fns.values() if (handles.ready_refresh._id, "change") in e.targets)
    assert refresh.inputs == [handles.controls["model_key"]]
    assert refresh.queue is False
    assert any(
        (handles.controls["model_key"]._id, "change") in event.targets and refresh.outputs[0] in event.outputs
        for event in app.fns.values()
    )
    status = refresh.fn
    key = "qwen3_omni_captioner_int4"
    monkeypatch.setattr(registry, "MODELS_DIR", tmp_path / "models")
    assert "model folder is missing" in status(key)

    source = tmp_path / "clip.mp4"
    source.touch()
    if mode == "folder":
        (tmp_path / "second.mp4").touch()

    def run_job(spec, sink, token):
        sink.on_progress(ProgressEvent("Downloading", data={"phase": "model_download"}))
        folder = registry.resolve_model_dir(spec.model.variant_key)
        folder.mkdir(parents=True)
        for name in ("model.safetensors", "config.json", "preprocessor_config.json", "tokenizer.json"):
            (folder / name).write_bytes(b"{}")
        (folder / "vcap_model_info.json").write_text('{"total_bytes": 2}')
        # A job can also end without a load event, e.g. on a cache hit.
        if mode != "retry":
            for step in range(3):
                event = ProgressEvent(f"Loading {step}", status="running", data={"phase": "model_load"})
                sink.on_progress(event)
                sink.on_item(event)
        items = [ItemResult(i, item.path, "video", "done") for i, item in enumerate(spec.inputs)]
        return JobResult(items, {"done": len(items)}, str(tmp_path), "", 0.1)

    monkeypatch.setattr(ctx.pipeline_client, "run_job", run_job)
    values = ctx.registry.dict_to_values({
        **ctx.registry.defaults(), "input_files": [str(source)], "batch_input_folder": str(tmp_path),
        "model_key": key, "open_output_folder_on_single_finish": False,
    })
    extra = [{"failed_paths": [str(source)]}] if mode == "retry" else []
    updates = list(run.fn(*values, [], mode, "video", {}, *extra))
    assert all(len(update) == len(run.outputs) for update in updates)
    expected = 2 if mode == "folder" else 1
    assert f"Complete: {expected} done" in updates[-1][1]
    signals = [update for update in updates if isinstance(update[index], int)]
    assert len(signals) == (1 if mode == "retry" else 2)
    if mode != "retry":
        assert "Loading 0" in signals[0][1]
        assert signals[0][index] != signals[-1][index]
    assert signals[-1] is updates[-1]
    assert "vc-ok" in status(key)
    assert "model folder is missing" in status("qwen3_omni_instruct_int4")


@pytest.mark.parametrize("error", [CancelledError, RuntimeError])
def test_interrupted_download_rechecks_disk(app, monkeypatch, tmp_path, error):
    ctx = app.vcap_context
    run = next(e for e in app.fns.values() if e.api_name == "caption")
    index = run.outputs.index(ctx.caption_handles.ready_refresh)

    def interrupt(spec, sink, token):
        sink.on_progress(ProgressEvent("Downloading", data={"phase": "model_download"}))
        raise error("Interrupted download")

    monkeypatch.setattr(ctx.pipeline_client, "run_job", interrupt)
    monkeypatch.setattr(ctx.app_log, "warn", lambda *args, **kwargs: None)
    monkeypatch.setattr(ctx.app_log, "exception", lambda *args, **kwargs: None)
    source = tmp_path / "clip.mp4"
    source.touch()
    values = ctx.registry.dict_to_values({**ctx.registry.defaults(), "input_files": [str(source)]})
    updates = list(run.fn(*values, [], "upload", "video", {}))
    assert all(len(update) == len(run.outputs) for update in updates)
    assert "Interrupted download" in updates[-1][1]
    assert isinstance(updates[-1][index], int)


@pytest.mark.parametrize("invalid_override", [False, True])
def test_rejected_input_skips_refresh(app, tmp_path, invalid_override):
    ctx = app.vcap_context
    run = next(e for e in app.fns.values() if e.api_name == "caption")
    settings = {**ctx.registry.defaults(), "batch_input_folder": str(tmp_path)}
    if invalid_override:
        settings["override_video_model_path"] = str(tmp_path / "missing.gguf")
    values = ctx.registry.dict_to_values(settings)
    updates = run.fn(*values, [], "folder", "video", {})
    if invalid_override:
        with pytest.warns(UserWarning, match="missing.gguf"):
            (update,) = updates
    else:
        (update,) = updates
    assert len(update) == len(run.outputs)
    assert update[run.outputs.index(ctx.caption_handles.ready_refresh)] == caption_tab.gr.skip()
