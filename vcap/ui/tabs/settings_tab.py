"""Global paths and lightweight application preferences."""

from __future__ import annotations

import html
from typing import TYPE_CHECKING, Any

import gradio as gr

from vcap.core.app_settings import APP_SETTINGS_PATH, load_app_settings, save_app_settings
from vcap.core.paths import normalize_path, open_in_file_manager
from vcap.ui.components import action_button
from vcap.ui.model_browser import path_field
from vcap.ui.theme import THEME_CHANGE_JS

if TYPE_CHECKING:
    from vcap.ui.app import UiContext


def build(ctx: "UiContext") -> None:
    """Render and register global application settings."""

    persisted = load_app_settings(APP_SETTINGS_PATH)
    with gr.Row(equal_height=False):
        with gr.Column(scale=5, min_width=360):
            gr.Markdown("### Storage")
            outputs_dir = path_field(
                ctx, "destination", elem_id="vc_outputs_dir",
                value=str(ctx.outputs_dir),
                label="Outputs directory",
                info="Applies immediately to single runs and batch run metadata after saving.",
            )
            ctx.reg(
                "outputs_dir",
                outputs_dir,
                str(ctx.outputs_dir),
                section="global",
                description="Root directory for caption outputs and run metadata.",
                in_preset=False,
                kind="str",
            )
            temp_dir = path_field(
                ctx, "destination", elem_id="vc_temp_dir",
                value=str(ctx.temp_dir),
                label="Temporary directory",
                info="Takes effect after restart so Gradio, previews, and workers use the new path.",
            )
            ctx.reg(
                "temp_dir",
                temp_dir,
                str(ctx.temp_dir),
                section="global",
                description="Temporary media, preview, and compile-cache directory.",
                in_preset=False,
                kind="str",
            )
            models_dir = path_field(
                ctx, "directory", elem_id="vc_models_dir",
                value=str(ctx.models_dir),
                label="Models directory",
                info="Takes effect after restart so model discovery uses the new path.",
            )
            ctx.reg(
                "models_dir",
                models_dir,
                str(ctx.models_dir),
                section="global",
                description="Directory containing downloaded model variants.",
                in_preset=False,
                kind="str",
            )
            logs_dir = path_field(
                ctx, "destination",
                value=str(persisted.get("logs_dir") or ctx.logs_dir),
                label="Logs directory",
                info="Log directory; takes effect after restart.",
                elem_id="vc_logs_dir",
            )
            ctx.reg(
                "logs_dir",
                logs_dir,
                str(persisted.get("logs_dir") or ctx.logs_dir),
                section="global",
                description="Log directory; takes effect after restart.",
                in_preset=False,
                in_metadata=False,
                kind="str",
            )
            ffmpeg_path = path_field(
                ctx, "ffmpeg",
                value=str(persisted.get("ffmpeg_path") or ""),
                label="FFmpeg path",
                info=(
                    "Optional folder or executable path for FFmpeg/FFprobe when they are not on PATH "
                    "(empty = automatic search). Takes effect after restart."
                ),
                elem_id="vc_ffmpeg_path",
            )
            ctx.reg(
                "ffmpeg_path",
                ffmpeg_path,
                str(persisted.get("ffmpeg_path") or ""),
                section="global",
                description="Optional FFmpeg folder or executable path; empty uses automatic discovery.",
                in_preset=False,
                in_metadata=False,
                kind="str",
            )
            with gr.Row():
                open_presets = action_button(
                    "📂 Open presets folder", "jade",
                    elem_id="vc_open_presets_folder",
                )
                open_logs = action_button(
                    "📂 Open logs folder", "copper",
                    elem_id="vc_open_logs_folder_settings",
                )

        with gr.Column(scale=4, min_width=340):
            gr.Markdown("### Experience")
            theme_mode = gr.Radio(
                choices=[
                    ("Dark (default)", "dark"),
                    ("Light", "light"),
                    ("System (follow OS)", "system"),
                ],
                value="dark",
                label="Theme",
                info="Stored in this browser; System follows live operating-system color changes.",
            )
            ctx.reg(
                "theme_mode",
                theme_mode,
                "dark",
                section="global",
                description="Browser color theme preference.",
                in_preset=False,
                in_metadata=False,
                choices=["dark", "light", "system"],
                kind="str",
            )
            save_processed = gr.Checkbox(
                value=bool(persisted.get("save_processed_files", False)),
                label="Save every processed file",
                info="Keep normalized clips, extracted media, and other intermediate artifacts.",
            )
            ctx.reg(
                "save_processed_files",
                save_processed,
                bool(persisted.get("save_processed_files", False)),
                section="global",
                description="Persist intermediate processed files instead of deleting them.",
                kind="bool",
            )
            scan_subfolders = gr.Checkbox(
                value=bool(persisted.get("scan_subfolders", False)),
                label="Scan subfolders by default",
                info="Default recursive-scan preference for folder tools.",
            )
            ctx.reg(
                "scan_subfolders",
                scan_subfolders,
                bool(persisted.get("scan_subfolders", False)),
                section="global",
                description="Default recursive folder scanning preference.",
                kind="bool",
            )
            desktop_notification = gr.Checkbox(
                value=bool(persisted.get("desktop_notification_on_finish", False)),
                label="Desktop notification when a job finishes",
            )
            ctx.reg(
                "desktop_notification_on_finish",
                desktop_notification,
                bool(persisted.get("desktop_notification_on_finish", False)),
                section="global",
                description="Show a browser desktop notification after caption jobs finish.",
                kind="bool",
                in_preset=False,
            )
            completion_sound = gr.Checkbox(
                value=bool(persisted.get("play_sound_on_finish", False)),
                label="Play sound when a job finishes",
            )
            ctx.reg(
                "play_sound_on_finish",
                completion_sound,
                bool(persisted.get("play_sound_on_finish", False)),
                section="global",
                description="Play a browser-generated chime after caption jobs finish.",
                kind="bool",
                in_preset=False,
            )
            open_output_on_finish = gr.Checkbox(
                value=bool(persisted.get("open_output_folder_on_single_finish", False)),
                label="Open output folder when a single job finishes",
            )
            ctx.reg(
                "open_output_folder_on_single_finish",
                open_output_on_finish,
                bool(persisted.get("open_output_folder_on_single_finish", False)),
                section="global",
                description="Open the run folder after a successful single-file caption job.",
                kind="bool",
                in_preset=False,
            )
            gr.Markdown(
                "**Telemetry-free.** Captioning, presets, logs, and model checks stay on this machine. "
                "Gradio analytics are disabled by the application entry point.",
                    )

    with gr.Accordion("⌨ Keyboard shortcuts", open=False):
        gr.Markdown(
            "| Where | Keys | Action |\n|---|---|---|\n"
            "| Any tab | `F4` | Open or close every section of the visible tab |\n"
            "| Caption, Processing Pipeline | `F9` | Start captioning |\n"
            "| Caption, Processing Pipeline | `Esc` | Arm cancellation; press again within 8 s to confirm |\n"
            "| Transcribe | `F9` / `Esc` | Start transcription / arm cancellation |\n"
            "| Chat | `Enter` / `Shift+Enter` | Send the message / add a line |\n"
            "| Caption Editor | `←` / `→` | Previous / next item (outside text fields) |\n"
            "| Caption Editor | `Ctrl+S` | Save the current caption |\n"
            "| Caption Editor | `Ctrl+Enter` / `Ctrl+Delete` | Approve / reject the current item |"
        )
    gr.Markdown(
        "Outputs apply immediately after saving. Temporary and model directories take effect after restart.",
        elem_classes=["vc-help"],
    )
    with gr.Row():
        save_global = action_button("💾 Save global settings", "fuchsia", scale=2)
        save_status = gr.Markdown(
            "<span class='vc-help'>Global settings have not changed.</span>",
            elem_classes=["vc-status"],
            scale=5,
            min_width=320,
        )

    def save_globals(
        outputs_value: str,
        temp_value: str,
        models_value: str,
        logs_value: str,
        ffmpeg_value: str,
        save_files: bool,
        recursive: bool,
        notify_desktop: bool,
        play_sound: bool,
        open_single_output: bool,
    ) -> tuple[Any, ...]:
        try:
            if not all(str(value or "").strip() for value in (outputs_value, temp_value, models_value, logs_value)):
                raise ValueError("Outputs, temporary, models, and logs directories cannot be empty")
            normalized_outputs = normalize_path(outputs_value)
            normalized_temp = normalize_path(temp_value)
            normalized_models = normalize_path(models_value)
            normalized_logs = normalize_path(logs_value)
            normalized_ffmpeg = (
                str(normalize_path(ffmpeg_value))
                if str(ffmpeg_value or "").strip()
                else ""
            )
            normalized_outputs.mkdir(parents=True, exist_ok=True)
            normalized_logs.mkdir(parents=True, exist_ok=True)
            target = save_app_settings(
                {
                    "outputs_dir": normalized_outputs,
                    "temp_dir": normalized_temp,
                    "models_dir": normalized_models,
                    "logs_dir": normalized_logs,
                    "ffmpeg_path": normalized_ffmpeg,
                    "save_processed_files": bool(save_files),
                    "scan_subfolders": bool(recursive),
                    "desktop_notification_on_finish": bool(notify_desktop),
                    "play_sound_on_finish": bool(play_sound),
                    "open_output_folder_on_single_finish": bool(open_single_output),
                },
                APP_SETTINGS_PATH,
            )
            ctx.outputs_dir = normalized_outputs
            ctx.logs_dir = normalized_logs
            ctx.app_log.configure_persistence(normalized_logs)
            ctx.app_log.log(
                f"Application log directory set to {normalized_logs}",
                scope="settings",
            )
            return (
                str(normalized_outputs),
                str(normalized_temp),
                str(normalized_models),
                str(normalized_logs),
                normalized_ffmpeg,
                f"<span class='vc-ok'>Saved global settings to {html.escape(str(target))}.</span>",
            )
        except Exception as exc:
            return (
                gr.skip(),
                gr.skip(),
                gr.skip(),
                gr.skip(),
                gr.skip(),
                f"<span class='vc-err'>Could not save global settings: {html.escape(str(exc))}</span>",
            )

    save_global.click(
        save_globals,
        inputs=[
            outputs_dir,
            temp_dir,
            models_dir,
            logs_dir,
            ffmpeg_path,
            save_processed,
            scan_subfolders,
            desktop_notification,
            completion_sound,
            open_output_on_finish,
        ],
        outputs=[outputs_dir, temp_dir, models_dir, logs_dir, ffmpeg_path, save_status],
        queue=False,
        show_progress="hidden",
        api_visibility="private",
    )

    def open_folder(path_value: str) -> str:
        path = normalize_path(path_value)
        path.mkdir(parents=True, exist_ok=True)
        ok, message = open_in_file_manager(path)
        return f"<span class='{'vc-ok' if ok else 'vc-err'}'>{html.escape(message)}</span>"

    open_presets.click(
        lambda: open_folder(str(ctx.presets_dir)),
        outputs=save_status,
        queue=False,
        show_progress="hidden",
        api_visibility="private",
    )
    open_logs.click(
        open_folder,
        inputs=logs_dir,
        outputs=save_status,
        queue=False,
        show_progress="hidden",
        api_visibility="private",
    )

    theme_mode.change(
        fn=None,
        inputs=theme_mode,
        outputs=[],
        js=THEME_CHANGE_JS,
        queue=False,
        show_progress="hidden",
        api_visibility="private",
    )
    desktop_notification.input(
        fn=None,
        inputs=desktop_notification,
        outputs=[],
        js=(
            "(enabled) => { if (enabled && 'Notification' in window "
            "&& Notification.permission === 'default') Notification.requestPermission(); return []; }"
        ),
        queue=False,
        show_progress="hidden",
        api_visibility="private",
    )
    completion_sound.input(
        fn=None,
        inputs=completion_sound,
        outputs=[],
        js=(
            "(enabled) => { if (enabled && window.__vcapPrepareCompletionSound) "
            "window.__vcapPrepareCompletionSound(); return []; }"
        ),
        queue=False,
        show_progress="hidden",
        api_visibility="private",
    )
    ctx.states["theme_component"] = theme_mode
    ctx.states["scan_subfolders_component"] = scan_subfolders


__all__ = ["build"]
