"""Browse model and media paths on the machine running Gradio."""

from __future__ import annotations

import os
from ipaddress import ip_address
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

import gradio as gr

from vcap import MODELS_DIR
from vcap.core.paths import guess_kind_by_extension, natural_sort_key, normalize_path

_LABELS = {
    "file": ("📄 Choose file", "Choose a model file", "Select a .safetensors or .gguf file."),
    "folder": ("📁 Choose folder", "Choose a model folder", "Open a folder, then select Use this folder."),
    "model": ("📂 Browse", "Choose a model", "Select a model file or open a folder and use it."),
    "mmproj": ("📄 Browse", "Choose a projector", "Select the matching mmproj .gguf file."),
    "audio": ("📂 Browse", "Choose an audio model", "Select a GGUF file or open a Whisper or Transformers folder."),
    "media": ("📄 Choose file", "Choose a media file", "Select a file to preview it in the app."),
    "batch": ("📁 Choose folder", "Choose an input folder", "Open a folder, then select Use this folder to scan it."),
    "directory": ("📁 Browse", "Choose a folder", "Open a folder on the app computer, then select Use this folder."),
    "destination": ("📁 Browse", "Choose a destination", "Choose a folder here. You can type a new subfolder in the path field."),
    "archive": ("📦 Browse", "Choose a ZIP archive", "Select the archive, then press Extract ZIP in the input panel."),
    "metadata": ("📄 Browse", "Choose run metadata", "Select a JSON file or use a run folder containing metadata.json."),
    "ffmpeg": ("📂 Browse", "Locate FFmpeg", "Select the FFmpeg executable or use its folder."),
    "toml": ("📁 Browse", "Save dataset configuration", "Choose a folder to keep your filename, or select a TOML file. Edit the path before generating."),
    "attachment": ("📎 Add file", "Attach media", "Select a video, audio file or image to add it to this chat."),
}
_MODEL_KINDS = {"file", "folder", "model", "mmproj", "audio"}
_FOLDER_ONLY = {"folder", "batch", "directory", "destination"}
_USE_FOLDER = _FOLDER_ONLY | {"model", "audio", "metadata", "ffmpeg", "toml"}
_SUFFIX = {"archive": ".zip", "metadata": ".json", "toml": ".toml"}
_PAGE = 100


def _local_request(request: gr.Request) -> bool:
    """A loopback peer alone can also be a reverse proxy or share tunnel."""
    def local(host: str | None) -> bool:
        return host == "localhost" or bool(host and ip_address(host).is_loopback)

    try:
        origin = request.headers.get("origin")
        return bool(
            request.client and local(request.client.host)
            and local(request.url.hostname)
            and (not origin or local(urlsplit(origin).hostname))
            and not any(name in request.headers for name in ("forwarded", "x-forwarded-for", "x-forwarded-host"))
        )
    except (ValueError, AttributeError):
        return False


def _locations() -> list[tuple[str, str]]:
    roots = os.listdrives() if os.name == "nt" else ["/"]
    return [("Home", str(Path.home())), ("Models", str(MODELS_DIR)), *((root, root) for root in roots)]


def _accept(name: str, kind: str) -> bool:
    lower = name.casefold()
    if kind in _FOLDER_ONLY:
        return False
    if kind in _SUFFIX:
        return lower.endswith(_SUFFIX[kind])
    if kind == "ffmpeg":
        return lower in {"ffmpeg", "ffmpeg.exe"}
    if lower.endswith(".gguf"):
        return kind == "mmproj" or "mmproj" not in lower
    return kind in ("model", "file") and lower.endswith(".safetensors")


def _list_models(kind: str, data: dict, media_kinds: tuple[str, ...] = ()) -> dict:
    """Read one directory level. Only return the requested page of matching names."""
    locations = _locations()
    media = kind in {"media", "batch", "attachment"}
    if kind not in _MODEL_KINDS:
        locations = [item for item in locations if item[0] != "Models"]
    try:
        raw = str(data.get("path") or "")
        if kind == "attachment" and data.get("initial"):
            raw = next((line for line in reversed(raw.splitlines()) if line.strip()), "")
        default_folder = MODELS_DIR if kind in _MODEL_KINDS else Path.home()
        folder = normalize_path(raw, lexical=True) if raw.strip() else default_folder
        if folder.is_file():
            folder = folder.parent
        elif data.get("initial") and kind in {"destination", "toml", "directory", "ffmpeg"}:
            # Start near a future output without silently correcting a manual Go.
            folder = next((item for item in (folder, *folder.parents) if item.is_dir()), folder)
        query = str(data.get("query") or "").strip().casefold()
        entries = []
        model_files = 0
        with os.scandir(folder) as items:
            for item in items:
                name = item.name
                if query and query not in name.casefold():
                    continue
                try:
                    directory = item.is_dir()
                    if directory:
                        entries.append((True, name))
                        continue
                    accepted = guess_kind_by_extension(name) in media_kinds if media else _accept(
                        name, "file" if kind == "folder" else kind
                    )
                    if accepted and item.is_file():
                        if kind in {"folder", "batch"}:
                            model_files += 1
                        else:
                            entries.append((False, name))
                except OSError:
                    continue  # e.g. an inaccessible junction
        entries.sort(key=lambda pair: (not pair[0], natural_sort_key(pair[1]), pair[1]))
        total = len(entries)
        page = max(0, min(int(data.get("page", 0)), (total - 1) // _PAGE))
        offset = page * _PAGE
        shown = entries[offset:offset + _PAGE]
        sizes = {}
        for directory, name in shown:
            if not directory:
                try:
                    sizes[name] = (folder / name).stat().st_size
                except OSError:
                    continue
        return {
            "path": str(folder), "parent": str(folder.parent), "locations": locations,
            "page": page, "offset": offset, "total": total, "model_files": model_files,
            "items": [(directory, name, str(folder / name)) for directory, name in shown],
            "sizes": sizes, "drive": folder.anchor,
        }
    except PermissionError:
        return {"locations": locations, "error": "Access denied. Choose another folder or drive."}
    except (OSError, RuntimeError, ValueError, TypeError):
        return {"locations": locations, "error": "Couldn’t open this folder. Check the path or choose a drive."}


def model_browser(
    kind: str, *, enabled: bool | Literal["remote"], start: gr.Textbox | None = None,
    fallback: gr.Textbox | None = None, label: str = "", elem_id: str | None = None,
    media_kinds: tuple[str, ...] = (),
) -> gr.HTML:
    """Return a button. Its input event supplies the selected absolute path."""
    button, title, hint = _LABELS[kind]
    icon, _, default_label = button.partition(" ")

    def browse_models(data: dict, request: gr.Request) -> dict:
        if not enabled or (enabled != "remote" and not _local_request(request)):
            return {"error": "Open this app on localhost to browse folders, or paste the path into the app."}
        return _list_models(kind, data if isinstance(data, dict) else {}, media_kinds)

    return gr.HTML(
        "", elem_id=elem_id, min_width=130, scale=1, visible=bool(enabled), apply_default_css=False,
        html_template=_HTML, css_template=_CSS, js_on_load=_JS, server_functions=[browse_models] if enabled else [],
        icon=icon, button_text=label or default_label, dialog_title=title, hint=hint,
        hue="teal" if kind in _FOLDER_ONLY else "blue",
        can_use_folder=kind in _USE_FOLDER, folders_only=kind in _FOLDER_ONLY,
        media=kind in ("media", "batch"), models=kind in _MODEL_KINDS,
        count_files=kind in ("batch", "folder"),
        start_id=getattr(start, "elem_id", ""), fallback_id=getattr(fallback, "elem_id", ""),
    )


def _selected_path(kind: str, selected: str, current: str) -> str:
    if kind == "attachment":
        lines = (current or "").splitlines()
        if not any(os.path.normcase(line.strip()) == os.path.normcase(selected) for line in lines):
            lines.append(selected)
        return "\n".join(lines)
    if kind == "toml" and Path(selected).is_dir():
        try:
            target = normalize_path(current, lexical=True) if current else None
        except (ValueError, RuntimeError, OSError):
            target = None
        name = target.name if target and target.suffix.lower() == ".toml" else "dataset_config.toml"
        return str(Path(selected) / name)
    return selected


def bind_picker(ctx: Any, field: gr.Textbox, kind: str) -> gr.HTML | None:
    """Keep the textbox authoritative. Its normal change event refreshes dependents."""
    enabled = ctx.states.get("model_browser_access", False)
    if not enabled:
        return None
    picker = model_browser(
        kind, enabled=enabled, start=field, elem_id=f"{field.elem_id}-browse",
        media_kinds=("video", "audio", "image") if kind == "attachment" else (),
    )
    picker.input(
        lambda selected, current: _selected_path(kind, selected, current),
        inputs=[picker, field], outputs=field, queue=False, show_progress="hidden", api_visibility="private",
    )
    return picker


def path_field(ctx: Any, kind: str, *, elem_id: str, **kwargs: Any) -> gr.Textbox:
    """A full-width path field on shared hosts and an adjacent picker where authorized."""
    if not ctx.states.get("model_browser_access", False):
        return gr.Textbox(elem_id=elem_id, **kwargs)
    with gr.Column(scale=kwargs.pop("scale", 1), min_width=300):
        with gr.Row(equal_height=False):
            field = gr.Textbox(elem_id=elem_id, scale=5, min_width=165, **kwargs)
            bind_picker(ctx, field, kind)
    return field


_HTML = """
<button type="button" class="launch vc-btn vc-btn-{{hue}}" aria-haspopup="dialog">
  <span aria-hidden="true">{{icon}}</span>{{button_text}}
</button>
<dialog aria-label="{{dialog_title}}">
  <header><span aria-hidden="true">{{icon}}</span><div><strong>{{dialog_title}}</strong><div>{{hint}}</div></div></header>
  <nav aria-label="Locations"></nav>
  <div class="bar">
    <button type="button" class="up">↑ Up</button>
    <input class="path" aria-label="Folder path" spellcheck="false" autocomplete="off" placeholder="Folder path">
    <button type="button" class="go">Go</button>
  </div>
  <input type="search" aria-label="Filter this folder" placeholder="Filter this folder by name" spellcheck="false">
  <div class="listing"></div>
  <div class="bar">
    <span class="status" role="status"></span>
    <button type="button" class="prev" aria-label="Previous page">‹</button>
    <button type="button" class="next" aria-label="Next page">›</button>
  </div>
  <footer>
    <button type="button" class="cancel">Cancel</button>
    {{#if can_use_folder}}<button type="button" class="use vc-btn vc-btn-teal">Use this folder</button>{{/if}}
  </footer>
</dialog>
"""

_CSS = """
.launch { width:100%; display:flex; align-items:center; justify-content:center; gap:8px; }
dialog {
    margin:auto; box-sizing:border-box; width:min(720px,96vw); max-height:94dvh; padding:18px;
    background:var(--block-background-fill); color:var(--body-text-color);
    border:1px solid var(--border-color-primary); border-radius:16px; box-shadow:0 22px 68px #0005;
    font-size:var(--text-md); line-height:1.4;
}
dialog[open] { display:flex; flex-direction:column; gap:10px; }
dialog::backdrop { background:#081328a3; backdrop-filter:blur(4px); }
header { display:flex; align-items:center; gap:12px; padding:2px 0 6px; }
header > span { display:grid; place-items:center; font-size:22px; width:46px; height:46px; flex:none;
    border-radius:14px; background:color-mix(in srgb, var(--secondary-500) 18%, transparent); }
header strong { font-size:1.35em; font-weight:700; }
header div div, .status, small { color:var(--body-text-color-subdued); }
nav, .bar, footer { display:flex; align-items:center; gap:6px; }
nav { flex-wrap:wrap; }
footer { justify-content:flex-end; }
dialog button:not(.vc-btn), dialog input {
    background:var(--background-fill-secondary); border:1px solid var(--border-color-primary);
    border-radius:8px; color:inherit; font:inherit; padding:7px 12px;
}
dialog input { min-width:0; background:var(--input-background-fill); }
dialog button { cursor:pointer; font-weight:600; }
dialog button:disabled { opacity:.45; cursor:default; }
dialog button:focus-visible, dialog input:focus { outline:2px solid var(--secondary-500); outline-offset:-2px; }
dialog button:not(.vc-btn):hover:enabled { background:color-mix(in srgb, var(--secondary-500) 16%, transparent); }
.path, .status, .entry span { flex:1; min-width:0; }
.path { font-family:var(--font-mono); font-size:var(--text-sm); }
.listing { max-height:min(42dvh,400px); min-height:54px; overflow:auto; overscroll-behavior:contain;
    border:1px solid var(--border-color-primary); border-radius:10px; background:var(--background-fill-secondary); }
nav button.active { border-color:var(--secondary-500); background:color-mix(in srgb, var(--secondary-500) 20%, transparent); }
.listing:empty { display:none; }
.listing button.entry {
    display:flex; align-items:center; gap:10px; width:100%; padding:14px 12px; text-align:left;
    background:transparent; border:none; overflow-wrap:anywhere; border-radius:0;
}
.listing button.entry + button.entry { border-top:1px solid var(--border-color-primary); }
.entry b { color:var(--vc-ok); font-size:var(--text-sm); }
.entry small { font-size:var(--text-sm); }
.entry span { white-space:pre-wrap; }
.status { font-size:var(--text-sm); overflow-wrap:anywhere; }
"""

_JS = """
const get = selector => element.querySelector(selector);
const dialog = get('dialog'), path = get('.path'), filter = get('input[type=search]');
const use = get('.use'), listing = get('.listing'), status = get('.status');
let current, sequence = 0, timer;
const read = id => document.getElementById(id)?.querySelector('textarea,input')?.value;
function choose(value) {
    dialog.close();
    props.value = value;
    queueMicrotask(() => trigger('input'));
}
function button(parent, text, click) {
    const b = document.createElement('button');
    b.type = 'button';
    b.textContent = text;
    b.onclick = click;
    parent.append(b);
    return b;
}
async function show(folder, page = 0, query = '', initial = false) {
    clearTimeout(timer);
    const id = ++sequence;
    filter.value = query;
    path.value = folder || '';
    current = null;
    status.textContent = 'Opening folder…';
    listing.replaceChildren();
    get('.prev').hidden = get('.next').hidden = get('.up').disabled = true;
    if (use) use.disabled = true;
    let data;
    try {
        data = await server.browse_models({path: folder, query, page, initial});
    } catch {
        data = {error: 'Couldn’t reach the app. Check the connection and try again.'};
    }
    if (id !== sequence || !dialog.open) return;
    if (data.locations) {
        const nav = get('nav');
        nav.replaceChildren();
        for (const [label, place] of data.locations) {
            const option = button(nav, label, () => show(place));
            option.title = place;
            option.classList.toggle('active', place === data.drive || place === data.path);
        }
    }
    if (data.error) {
        status.textContent = data.error;
        return;
    }
    current = data;
    path.value = data.path;
    path.scrollLeft = path.scrollWidth;
    get('.up').disabled = data.parent === data.path;
    if (use) use.disabled = false;
    const end = data.offset + data.items.length;
    get('.prev').hidden = data.page === 0;
    get('.next').hidden = end === data.total;
    if (props.count_files && !query && !data.page && end === data.total) {
        const count = data.model_files;
        const what = props.media ? 'media' : 'model';
        status.textContent = count ? count + ' ' + what + (count === 1 ? ' file' : ' files') + ' in this folder.'
            : (data.total ? 'Open a subfolder or use this folder.' : 'No matching files or subfolders here.');
    } else if (props.folders_only && !data.total && !query) {
        status.textContent = 'Use this folder or open another location.';
    } else {
        status.textContent = !data.total ? (query ? 'No matches. Try a shorter name.' : 'No folders or matching files here.')
            : (data.total === 1 ? '1 item' : (data.offset + 1) + '–' + end + ' of ' + data.total);
    }
    for (const [directory, name, full] of data.items) {
        const row = button(listing, directory ? '📁' : '📄', () => directory ? show(full) : choose(full));
        row.className = 'entry';
        row.title = full;
        const text = document.createElement('span'), detail = document.createElement('small');
        text.textContent = name;
        const size = data.sizes[name];
        detail.textContent = directory ? '›' : (size >= 1e9 ? (size / 1e9).toFixed(1) + ' GB'
            : size >= 1e6 ? Math.ceil(size / 1e6) + ' MB' : size >= 1e3 ? Math.ceil(size / 1e3) + ' KB'
            : Number.isFinite(size) ? size + ' B' : '');
        row.append(text, detail);
        if (!directory) {
            const select = document.createElement('b');
            select.textContent = 'Select';
            row.append(select);
        }
    }
    listing.scrollTop = 0;
}
get('.launch').onclick = () => {
    dialog.showModal();
    const selected = props.models && document.querySelector('#vc_custom_model_summary code')?.textContent;
    show(read(props.start_id) || read(props.fallback_id) || selected || current?.path, 0, '', true);
    filter.focus();
};
get('.cancel').onclick = () => dialog.close();
dialog.onclose = () => { ++sequence; clearTimeout(timer); };
dialog.onkeydown = e => e.stopPropagation();
get('.go').onclick = () => show(path.value);
path.onkeydown = e => { if (e.key === 'Enter') show(path.value); };
path.oninput = () => {
    clearTimeout(timer);
    ++sequence;
    if (use) use.disabled = true;
    listing.replaceChildren();
    get('.prev').hidden = get('.next').hidden = get('.up').disabled = true;
    status.textContent = 'Press Enter or Go to open this folder.';
};
get('.up').onclick = () => show(current.parent);
get('.prev').onclick = () => show(current.path, current.page - 1, filter.value);
get('.next').onclick = () => show(current.path, current.page + 1, filter.value);
filter.oninput = () => {
    clearTimeout(timer);
    ++sequence;
    timer = setTimeout(() => show(path.value, 0, filter.value), 140);
};
if (use) use.onclick = () => choose(current.path);
"""
