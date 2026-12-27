"""Gradio Blocks assembly and the shared UI dependency context."""

from __future__ import annotations

import html
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from vcap import (
    APP_DIR,
    APP_NAME,
    LOGS_DIR,
    MODELS_DIR,
    OUTPUTS_DIR,
    PATREON_URL,
    PRESETS_DEFAULT_DIR,
    PRESETS_DIR,
    TEMP_DIR,
    VERSION,
)

# Direct imports of this module (including smoke tests) still honor the Gradio
# cache contract. The CLI entry point sets the same value before importing UI.
os.environ.setdefault("GRADIO_TEMP_DIR", str(TEMP_DIR / "gradio"))

import gradio as gr

from vcap.core.gpu import list_gpus
from vcap.core.logs import AppLog, get_log
from vcap.core.presets import PresetStore
from vcap.core.registry import SettingsRegistry
from vcap.core.subprocess_runner import CancelToken
from vcap.pipeline.client import PipelineClient
from vcap.ui.components import PresetBarHandles, action_button, preset_bar, wire_preset_bar
from vcap.ui.theme import TOGGLE_THEME_JS
from vcap.ui.tabs import (
    caption_tab,
    chat_tab,
    changelog_tab,
    dataset_tab,
    editor_tab,
    health_tab,
    recover_tab,
    settings_tab,
    transcribe_tab,
)


DEFAULT_PRESET_NAME = "Default - Qwen3-Omni Instruct video"


@dataclass
class UiContext:
    """Shared light-weight services, paths, registry, and per-app state handles."""

    settings_registry: SettingsRegistry
    preset_store: PresetStore
    pipeline_client: PipelineClient
    app_log: AppLog
    app_dir: Path = APP_DIR
    models_dir: Path = MODELS_DIR
    outputs_dir: Path = OUTPUTS_DIR
    temp_dir: Path = TEMP_DIR
    logs_dir: Path = LOGS_DIR
    presets_dir: Path = PRESETS_DIR
    presets_default_dir: Path = PRESETS_DEFAULT_DIR
    states: dict[str, Any] = field(default_factory=dict)
    preset_handles: PresetBarHandles | None = None
    caption_handles: caption_tab.CaptionTabHandles | None = None
    transcribe_handles: transcribe_tab.TranscribeTabHandles | None = None
    chat_handles: chat_tab.ChatTabHandles | None = None
    _active_cancel: CancelToken | None = field(default=None, repr=False)
    _runtime_lock: threading.RLock = field(default_factory=threading.RLock, repr=False)

    @property
    def registry(self) -> SettingsRegistry:
        """Concise compatibility alias used by tests and tab helpers."""

        return self.settings_registry

    @property
    def presets(self) -> PresetStore:
        return self.preset_store

    @property
    def pipeline(self) -> PipelineClient:
        return self.pipeline_client

    @property
    def log(self) -> AppLog:
        return self.app_log

    def reg(
        self,
        key: str,
        component: object,
        default: Any,
        *,
        section: str,
        description: str,
        **metadata: Any,
    ) -> object:
        """Register one user-facing setting and return its component unchanged."""

        if not str(description).strip():
            raise ValueError(f"UI setting {key!r} requires a description")
        return self.settings_registry.register(
            key,
            component,
            default,
            section=section,
            description=description,
            **metadata,
        )

    def activate_cancel(self, token: CancelToken) -> None:
        with self._runtime_lock:
            self._active_cancel = token

    def clear_active_cancel(self, token: CancelToken) -> None:
        with self._runtime_lock:
            if self._active_cancel is token:
                self._active_cancel = None

    def get_active_cancel(self) -> CancelToken | None:
        with self._runtime_lock:
            return self._active_cancel


def _gpu_summary() -> str:
    devices = list_gpus()
    if not devices:
        return "GPU telemetry unavailable"
    return " · ".join(
        f"GPU {item.index}: {html.escape(item.name)} ({item.total_gb:.1f} GB)"
        for item in devices
    )


def _timers_in(block: Any) -> list[gr.Timer]:
    found: list[gr.Timer] = []
    for child in getattr(block, "children", None) or []:
        if isinstance(child, gr.Timer):
            found.append(child)
        found.extend(_timers_in(child))
    return found


def gate_tab_timers(tabs: gr.Tabs, background: Mapping[str, float]) -> dict[str, list[gr.Timer]]:
    """Tick only the selected tab's timers.

    Every poll round trip costs the browser tens of milliseconds of main-thread
    work, so the live polls of every tab the user has visited would otherwise keep
    running together. Hidden tabs stop polling; tabs listed in ``background`` (by
    tab id) keep ticking at that slower interval instead, e.g. the editor autosave.
    """

    ordered = [tab for tab in tabs.children if isinstance(tab, gr.Tab)]
    timers = {tab: _timers_in(tab) for tab in ordered}
    every = [timer for found in timers.values() for timer in found]

    # The tab bar's own ``select`` fires for every click; a Tab's ``select`` never
    # fires for the tab that was open at load in Gradio 6.26. Programmatic switches
    # (Open in Caption Editor) fire neither, so hidden tabs keep their state.
    def selected(evt: gr.SelectData) -> list[Any]:
        active_tab = next((tab for tab in ordered if tab.label == evt.value), None)
        if active_tab is None and isinstance(evt.index, int) and 0 <= evt.index < len(ordered):
            active_tab = ordered[evt.index]
        if active_tab is None:
            return [gr.skip() for _ in every]
        updates: list[Any] = []
        for tab, found in timers.items():
            slow = background.get(str(tab.id))
            for timer in found:
                if tab is active_tab:
                    updates.append(gr.Timer(value=timer.value, active=True))
                elif slow is not None:
                    updates.append(gr.Timer(value=slow, active=True))
                else:
                    updates.append(gr.Timer(active=False))
        return updates

    tabs.select(selected, inputs=None, outputs=every, queue=False, show_progress="hidden", api_visibility="private")
    return {str(tab.id): found for tab, found in timers.items()}


def build_app(*, model_browser_access: bool | str = True) -> gr.Blocks:
    """Construct the complete Gradio application without launching a server."""

    app_log = get_log()
    app_log.configure_persistence(LOGS_DIR)
    context = UiContext(
        settings_registry=SettingsRegistry(),
        preset_store=PresetStore(
            PRESETS_DIR,
            PRESETS_DEFAULT_DIR,
            default_preset_name=DEFAULT_PRESET_NAME,
        ),
        pipeline_client=PipelineClient(subprocess_mode=True),
        app_log=app_log,
    )

    context.states["model_browser_access"] = model_browser_access
    with gr.Blocks(
        title=APP_NAME,
        delete_cache=(86_400, 86_400),
        analytics_enabled=False,
    ) as demo:
        with gr.Row(elem_classes=["vc-header"]):
            gr.Markdown(
                f"# {APP_NAME}\n"
                f"Version {html.escape(VERSION)} · {_gpu_summary()} · "
                f"[Support SECourses on Patreon]({PATREON_URL})"
            )
            theme_button = action_button(
                "🌗 Light / dark theme",
                "gray",
                scale=0,
                min_width=230,
                elem_id="vc_toggle_theme",
            )

        preset_bar(context)
        with gr.Tabs(selected="caption", elem_id="vc-main-tabs", overflow_behavior="wrap") as main_tabs:
            context.states["main_tabs"] = main_tabs
            # Renders both "🎬 Caption" and its sibling "🎞️ Processing Pipeline".
            caption_tab.build(context)
            with gr.Tab("🎙️ Transcribe", id="transcribe"):
                transcribe_tab.build(context)
            with gr.Tab("💬 Chat", id="chat"):
                chat_tab.build(context)
            with gr.Tab("✏️ Caption Editor", id="editor"):
                editor_tab.build(context)
            with gr.Tab("📦 Dataset & Export", id="dataset"):
                dataset_tab.build(context)
            with gr.Tab("⚙️ Global Settings", id="settings"):
                settings_tab.build(context)
            with gr.Tab("🔁 Recover Settings", id="recover") as recover_component:
                context.states["recover_tab_component"] = recover_component
                recover_tab.build(context)
            with gr.Tab("🩺 System & Models", id="health"):
                health_tab.build(context)
            with gr.Tab("📜 Changelog", id="changelog", render_children=False):
                changelog_tab.build(context)

        editor_tab.wire(context)
        recover_tab.wire(context)
        caption_tab.wire(context)
        transcribe_tab.wire(context)
        chat_tab.wire(context)
        wire_preset_bar(context, demo)
        context.states["tab_timers"] = gate_tab_timers(main_tabs, background={"editor": 3.0})

        history_binding = context.states.get("run_history_binding")
        if isinstance(history_binding, dict):
            demo.load(
                history_binding["refresh_fn"],
                outputs=history_binding["refresh_outputs"],
                queue=False,
                show_progress="hidden",
                api_visibility="private",
            )

        theme_component = context.states["theme_component"]

        # Client-side only, like the radio it mirrors: the new mode is written
        # into the Global Settings radio so the two controls never disagree.
        theme_button.click(
            fn=None,
            inputs=None,
            outputs=[theme_component],
            js=TOGGLE_THEME_JS,
            queue=False,
            show_progress="hidden",
            api_visibility="private",
        )

        def restore_theme_mode(mode: str) -> str:
            return mode if mode in {"dark", "light", "system"} else "dark"

        demo.load(
            fn=restore_theme_mode,
            inputs=theme_component,
            outputs=theme_component,
            js=(
                "() => { let mode = localStorage.getItem('secourses_theme_mode'); "
                "if (!['dark','light','system'].includes(mode)) { mode = 'dark'; "
                "localStorage.setItem('secourses_theme_mode', 'dark'); } return [mode]; }"
            ),
            queue=False,
            show_progress="hidden",
            api_visibility="private",
        )
        recursive_controls = [
            context.caption_handles.media.recursive,
            context.transcribe_handles.media.recursive,
            context.states["editor_open_binding"]["recursive"],
        ]

        def apply_recursive_default(enabled: bool) -> list[bool]:
            return [bool(enabled) for _ in recursive_controls]

        context.states["scan_subfolders_component"].input(
            apply_recursive_default,
            inputs=context.states["scan_subfolders_component"],
            outputs=recursive_controls,
            queue=False,
            show_progress="hidden",
            api_visibility="private",
        )
        demo.load(
            apply_recursive_default,
            inputs=context.states["scan_subfolders_component"],
            outputs=recursive_controls,
            queue=False,
            show_progress="hidden",
            api_visibility="private",
        )

    # A tab reload disconnects its session, but this shared client must remain
    # usable by the replacement page, including its automatic idle timer.
    demo.unload(context.pipeline_client.release_session)
    # Intentional public inspection handles for smoke tests and future T7 tabs.
    demo.vcap_context = context  # type: ignore[attr-defined]
    demo.settings_registry = context.settings_registry  # type: ignore[attr-defined]
    return demo


__all__ = ["DEFAULT_PRESET_NAME", "UiContext", "build_app"]
