"""Model browsing is a directory listing on the app host, never a file upload."""

import os
from pathlib import Path

import gradio as gr
import pytest
from fastapi.testclient import TestClient

from vcap.ui import model_browser as browser


@pytest.mark.parametrize(("kind", "expected"), [
    ("file", ["Türkçe 32B.SAFETENSORS", "VL.gguf"]),
    ("folder", []),
    ("mmproj", ["mmproj-F16.GGUF", "VL.gguf"]),
    ("audio", ["VL.gguf"]),
])
def test_file_modes_and_navigation(tmp_path: Path, kind: str, expected: list[str]):
    folder = tmp_path / "many models ö"
    child = folder / "nested"
    child.mkdir(parents=True)
    for name in ("Türkçe 32B.SAFETENSORS", "VL.gguf", "mmproj-F16.GGUF", "other.txt"):
        (folder / name).touch()
    result = browser._list_models(kind, {"path": f'"{folder / "VL.gguf"}"'})
    assert result["path"] == str(folder) and result["parent"] == str(tmp_path)
    assert result["items"] == [(True, "nested", str(child))] + [(False, n, str(folder / n)) for n in expected]
    if kind == "folder":
        assert result["model_files"] == 2
    assert (folder.anchor, folder.anchor) in result["locations"]
    if os.name != "nt":
        assert ("/", "/") in result["locations"]


def test_paging_filter_and_recovery(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(browser, "_PAGE", 3)
    for index in range(7):
        (tmp_path / f"model {index}.gguf").touch()
    options = {"path": str(tmp_path), "page": 99}
    result = browser._list_models("file", options)
    assert result["total"] == 7 and result["page"] == 2 and result["offset"] == 6
    assert result["items"][0][1] == "model 6.gguf"
    filtered = browser._list_models("file", dict(options, query="MODEL 4"))
    assert filtered["total"] == 1 and filtered["page"] == 0
    missing = browser._list_models("file", {"path": str(tmp_path / "gone")})
    assert missing["error"] and missing["locations"] and "items" not in missing


def test_gradio_route_honors_browser_access(tmp_path: Path):
    with gr.Blocks(analytics_enabled=False) as app:
        field = gr.Textbox(elem_id="model_path")
        local = browser.model_browser("file", enabled=True, start=field)
        local.input(lambda selected: selected, inputs=[local], outputs=[field], queue=False)
        remote = browser.model_browser("folder", enabled="remote")
        disabled = browser.model_browser("mmproj", enabled=False)
    assert not disabled.visible and not disabled.server_fns
    assert local.props["start_id"] == "model_path"

    def load(component, peer="127.0.0.1", host="localhost", **headers):
        client = TestClient(app.app, base_url="http://" + host, client=(peer, 3420))
        return client.post("/gradio_api/component_server", headers=headers, json={
            "component_id": component._id, "fn_name": "browse_models", "session_hash": "browse_test",
            "data": {"path": str(tmp_path)},
        })

    assert load(local).json()["path"] == str(tmp_path)
    assert "error" in load(local, peer="192.0.2.1").json()
    assert "error" in load(local, host="public.example").json()
    assert "error" in load(local, **{"x-forwarded-for": "192.0.2.1"}).json()
    assert load(remote, peer="192.0.2.1", host="public.example").json()["path"] == str(tmp_path)
    assert load(disabled).status_code == 404


def test_media_browser_respects_tab_filters_and_batch_mode(tmp_path: Path):
    for name in ["frame.png", "sample.WAV", "video.mp4", "notes.txt", "vision.gguf"]:
        (tmp_path / name).touch()
    data = {"path": str(tmp_path)}
    types = ("audio", "video")
    listing = browser._list_models("media", data, types)
    assert [name for _, name, _ in listing["items"]] == ["sample.WAV", "video.mp4"]
    batch = browser._list_models("batch", data, types)
    assert batch["items"] == [] and batch["model_files"] == 2
