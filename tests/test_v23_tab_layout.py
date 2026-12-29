"""Prevent Gradio lazy registration from replacing the next tab's button."""

import gradio as gr
import pytest

from vcap.ui.app import build_app


@pytest.mark.parametrize("access", [True, False])
def test_tab_buttons_match_child_slots_in_both_layouts(access):
    app = build_app(model_browser_access=access)
    try:
        bars = [block for block in app.blocks.values() if isinstance(block, gr.Tabs)]
        main = app.vcap_context.states["main_tabs"]
        assert main in bars and main.overflow_behavior == "wrap"
        for bar in bars:
            # Invisible State and Timer children count as slots in Gradio 6.34
            # even though they have no buttons. This shifts later registrations.
            assert all(isinstance(child, gr.Tab) for child in bar.children), (
                bar.elem_id, [(child._id, child.get_block_name()) for child in bar.children]
            )
        assert [tab.id for tab in main.children] == [
            "caption", "processing", "transcribe", "chat", "editor",
            "dataset", "settings", "recover", "health", "changelog",
        ]
    finally:
        app.vcap_context.pipeline_client.shutdown()
