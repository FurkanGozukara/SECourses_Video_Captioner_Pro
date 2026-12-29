"""File picker and model discovery regression cases with local fixtures only."""

import os
from pathlib import Path

import pytest

from vcap.core.paths import exclude_caption_sidecars, is_subpath, list_media_files, normalize_path
from vcap.models import registry
from vcap.models.custom_models import scan_model_path, scan_roots
from vcap.models.overrides import classify_model_path, override_identity


@pytest.mark.parametrize("raw", [
    "", "  ", '""', "' '", "\x00", "abc\0.mov", "https://example.org/file.mp4", "ftp://file",
    "file:", "file:relative.txt", "file://example.org/share/file", "file:///bad%ZZ", "file:///bad%00",
    "file:///bad%80", "file:///bad#fragment", "file:///bad?query", "C:", "D:relative",
])
def test_required_path_never_falls_back_to_working_folder(raw):
    with pytest.raises(ValueError):
        normalize_path(raw, lexical=True)


@pytest.mark.parametrize("name", ["$VCAP_LITERAL", "%VCAP_LITERAL%", "İstanbul 東京 🧰 #1", "O'Brien"])
def test_literal_names_and_uris(tmp_path, monkeypatch, name):
    monkeypatch.setenv("VCAP_LITERAL", "different")
    folder = tmp_path / name
    folder.mkdir()
    target = folder / f"{name} + 100%20.mp4"
    target.touch()
    assert normalize_path(target, must_exist=True) == target.resolve()
    assert normalize_path(f"  '{target}'  ", must_exist=True) == target.resolve()
    uri = target.as_uri()
    assert normalize_path(uri, must_exist=True) == target.resolve()
    assert normalize_path(uri.replace("file:///", "file://localhost/")) == target.resolve()
    assert normalize_path(folder / "new.txt") == folder.resolve() / "new.txt"


def test_relative_quoted_home_and_mixed_paths(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in ("HOME", "USERPROFILE", "VCAP_INPUT"):
        monkeypatch.setenv(name, str(tmp_path))
    target = tmp_path / "new folder" / "O'Brien" / "clip.mp4"
    target.parent.mkdir(parents=True)
    target.touch()
    for prefix in (".", "~", "%VCAP_INPUT%", "$VCAP_INPUT", "${VCAP_INPUT}"):
        assert normalize_path(f'"{prefix}\\new folder/O\'Brien\\clip.mp4"', True) == target.resolve()
    with pytest.raises(FileNotFoundError):
        normalize_path("missing.mp4", must_exist=True, lexical=True)


@pytest.mark.skipif(os.name != "nt", reason="Windows native paths")
def test_windows_unc_and_extended_paths_without_contacting_shares(monkeypatch):
    def no_io(*args, **kwargs):
        pytest.fail("Lexical Windows path parsing should not probe the network")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "stat", no_io)
        patch.setattr(Path, "resolve", no_io)
        for path in (r"\\server\share\folder", r"\\server\C$\media", r"\\?\C:\media\clip.mp4", r"\\?\UNC\server\share\clip.mp4"):
            assert str(normalize_path(path, lexical=True)) == path
            assert normalize_path(path.replace("\\", "/"), lexical=True) == Path(path)
        for path in (r"\\server", r"\\.\pipe\pipe1", r"\\?\UNC\server"):
            with pytest.raises(ValueError):
                normalize_path(path, lexical=True)


@pytest.mark.skipif(os.name == "nt", reason="POSIX native paths")
def test_posix_files_and_foreign_drives(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in (r"part\clip.mp4", "'quoted'", " leading space", "trailing space ", "award'"):
        path = tmp_path / name
        path.touch()
        assert normalize_path(name, True) == path.resolve()
        assert normalize_path(path.as_uri(), True) == path.resolve()
    for path in ("D:/models", r"E:\models", r"\\server\share", "file:///C:/Media"):
        with pytest.raises(ValueError, match="Linux"):
            normalize_path(path)


def test_sidecars_match_stems_and_directories_by_host(tmp_path):
    media = tmp_path / "Clip.MP4"
    independent = [tmp_path / "clip.md", tmp_path / "clip_transcript.TXT", tmp_path / "VIDEO_CAPTION" / "a.txt"]
    files = [media, *independent, tmp_path / "Clip.TXT", tmp_path / "Clip_summary.md", tmp_path / "audio_caption" / "a.txt"]
    assert exclude_caption_sidecars(files) == ([media] if os.name == "nt" else [media, *independent])


def test_nested_output_pruned_before_discovery(tmp_path):
    excluded = tmp_path / "nested" / "sub_split"
    excluded.mkdir(parents=True)
    original = excluded.parent / "clip.mp4"
    original.touch()
    (excluded / "clip.mp4").touch()
    second = tmp_path / "clip.mp4"
    second.touch()
    assert set(list_media_files(tmp_path, True, exclude_dirs=[excluded])) == {original, second}
    assert list_media_files(excluded, True, exclude_dirs=[excluded]) == []


def test_directory_cycle_is_skipped(tmp_path):
    folder = tmp_path / "media"
    folder.mkdir()
    clip = folder / "clip.mp4"
    clip.touch()
    link = folder / "cycle"
    if os.name == "nt":
        import _winapi
        _winapi.CreateJunction(str(folder), str(link))
    else:
        link.symlink_to(folder, target_is_directory=True)
    assert list_media_files(folder, recursive=True) == [clip]
    (folder / "model.gguf").write_bytes(b"GGUF")
    assert [entry.path for entry in scan_model_path(folder)] == [folder / "model.gguf"]


def test_optional_model_overrides_and_custom_discovery(tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "MODELS_DIR", tmp_path / "defaults")
    monkeypatch.setenv("VCAP_LIBRARY", str(tmp_path))
    for value in (None, "", " ", '""', "' '"):
        assert override_identity(value, value) == ("", "")
        assert scan_model_path(value) == []
    model = tmp_path / "test.gguf"
    projector = tmp_path / "mmproj-test.gguf"
    model.write_bytes(b"GGUF")
    projector.write_bytes(b"GGUF")
    assert scan_roots('"%VCAP_LIBRARY%"')[-1] == (tmp_path, True)
    assert scan_model_path('"$VCAP_LIBRARY"')[0].path == model
    assert scan_model_path(tmp_path.as_uri())[0].ready
    found = classify_model_path(model.as_uri(), "$VCAP_LIBRARY/mmproj-test.gguf")
    assert (found.path, found.mmproj) == (model, projector)
    with pytest.raises(ValueError):
        classify_model_path("https://example.org/not-local.gguf")


def test_snapshot_names_and_containment(tmp_path):
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    model = snapshot / "local.gguf"
    projector = snapshot / "mmproj-local.gguf"
    blob = tmp_path / "abcd"
    blob.write_bytes(b"GGUF")
    try:
        model.symlink_to(blob)
    except OSError as exc:
        if os.name == "nt" and exc.winerror == 1314:
            pytest.skip("Windows symlink creation requires Developer Mode or elevation")
        raise
    projector.write_bytes(b"GGUF")
    assert normalize_path(model) == blob.resolve()
    assert not is_subpath(model, snapshot)
    assert normalize_path(model, lexical=True) == model
    assert scan_model_path(snapshot)[0].path == model
    found = classify_model_path(model)
    assert (found.path, found.mmproj) == (model, projector)
