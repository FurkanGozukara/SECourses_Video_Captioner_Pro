"""Release checks. Use isolated dummy entry points, never the real installer or UI."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import venv

import pytest

import Models_Downloader as downloader

ROOT = Path(__file__).resolve().parents[1]
INSTALLERS = ROOT / "installers"
APP = "SECourses_Video_Captioner_Pro"
START = "Windows_Run_Video_Captioner_Pro.bat"
DOWNLOAD = "Windows_Download_Models_and_or_Resume.bat"
INSTALL = "Windows_Install_and_Update.bat"


def test_downloader_model_directory_precedence(tmp_path, monkeypatch):
    folder = tmp_path / "Müşteri & Works (2)"
    folder.mkdir()
    (folder / "vcap").mkdir()
    monkeypatch.setattr(downloader, "PROJECT_DIR", folder)
    monkeypatch.setattr(downloader, "DEFAULT_MODELS_DIR", folder / "models")
    monkeypatch.setattr(downloader.sys, "path", list(downloader.sys.path))
    monkeypatch.delenv("VCAP_MODELS_DIR", raising=False)
    settings = folder / "app_settings.json"
    settings.write_text("broken", encoding="utf-8")
    assert downloader._resolve_target_root(None) == folder / "models"
    saved = folder / "weights"
    settings.write_text(json.dumps({"models_dir": str(saved)}), encoding="utf-8")
    assert downloader._resolve_target_root(None) == saved
    monkeypatch.setenv("VCAP_MODELS_DIR", " ")
    assert downloader._resolve_target_root(None) == saved
    monkeypatch.setenv("VCAP_MODELS_DIR", f'"{folder / "override"}"')
    assert downloader._resolve_target_root(None) == folder / "override"
    assert downloader._resolve_target_root(str(folder / "once")) == folder / "once"


def test_downloader_without_checkout(tmp_path, monkeypatch):
    monkeypatch.setattr(downloader, "PROJECT_DIR", tmp_path)
    monkeypatch.setenv("VCAP_MODELS_DIR", f'"{tmp_path / "manual models"}"')
    assert downloader._resolve_target_root(None) == tmp_path / "manual models"


@pytest.mark.parametrize("name", [INSTALL, START, DOWNLOAD])
def test_windows_launchers(name):
    script = (INSTALLERS / name).read_text(encoding="utf-8").lower()
    assert 'pushd "%~dp0' in script
    assert "disabledelayedexpansion" in script
    assert 'set "vcap_models_dir=' not in script
    assert "reset --hard" not in script
    if name == INSTALL:
        assert "remote get-url origin" in script
        assert "diff --quiet head --" in script
        assert "--ff-only origin main" in script
        assert "venv_previous_" in script
        assert "rmdir" not in script
    else:
        assert r'"venv\scripts\python.exe"' in script
        assert "%*" in script


@pytest.mark.parametrize("script", sorted(INSTALLERS.glob("*.sh")), ids=lambda path: path.stem)
def test_linux_checkout_guards(script):
    text = script.read_text(encoding="utf-8")
    assert text.startswith("#!/usr/bin/env bash\n")
    assert 'cd -- "$(dirname -- "$0")" || exit 1' in text
    assert text.index("command -v git") < text.index("git clone")
    assert text.index("command -v curl") < text.index("curl -fL")
    assert 'git -C "$APP_DIR" remote get-url origin' in text
    assert "diff --quiet HEAD --" in text
    assert "--ff-only origin main" in text
    assert "reset --hard" not in text
    assert "venv_previous_" in text
    assert "venv --clear" not in text and 'rm -rf "$VENV_DIR"' not in text
    bash = Path("C:/Program Files/Git/bin/bash.exe") if os.name == "nt" else shutil.which("bash")
    if bash and Path(bash).is_file():
        subprocess.run([str(bash), "-n", script.name], cwd=INSTALLERS, check=True, timeout=10,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


@pytest.fixture(scope="module")
def windows_stubs(tmp_path_factory):
    if os.name != "nt":
        pytest.skip("Windows CMD launcher integration")
    base = tmp_path_factory.mktemp("launcher")
    dist = base / "Pro & test! (Müşteri)"
    project = dist / APP
    project.mkdir(parents=True)
    venv.EnvBuilder(with_pip=False).create(project / "venv")
    for script in (START, DOWNLOAD):
        shutil.copyfile(INSTALLERS / script, dist / script)
    for stub in ("secourses_app.py", "Models_Downloader.py"):
        (project / stub).write_text(
            "import json, os, sys\n"
            "from pathlib import Path\n"
            "Path('result.json').write_text(json.dumps([sys.argv, os.getenv('VCAP_MODELS_DIR'), "
            "os.getenv('HF_HOME'), sys.prefix]))\n"
            "sys.exit(int(os.getenv('STUB_EXIT', '0')))\n",
            encoding="utf-8",
        )
    return dist, project


@pytest.mark.parametrize("bat,flag,expected,status", [
    (START, "", [], 0),
    (START, "1", ["--no-browser"], 7),
    (DOWNLOAD, "1", [], 0),
    (DOWNLOAD, "", [], 8),
])
def test_bat_arguments_and_exit_codes(windows_stubs, bat, flag, expected, status):
    dist, project = windows_stubs
    env = dict(os.environ, VCAP_NO_BROWSER=flag, STUB_EXIT=str(status),
               VCAP_MODELS_DIR="explicit model path", HF_HOME="external cache")
    # Start from a different directory with non-ASCII and CMD punctuation in the path.
    result = subprocess.run(
        [env["COMSPEC"], "/d", "/v:off", "/c", "call", str(dist / bat), "--example", "two words"],
        cwd=dist.parent, env=env, input=b"\r\n", capture_output=True, timeout=20,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    assert result.returncode == status, result
    args, models, cache, prefix = json.loads((project / "result.json").read_text())
    assert Path(args[0]).name == ("secourses_app.py" if bat == START else "Models_Downloader.py")
    assert args[1:] == [*expected, "--example", "two words"]
    assert models == env["VCAP_MODELS_DIR"]
    assert cache == env["HF_HOME"]
    assert Path(prefix) == project / "venv"


@pytest.mark.skipif(os.name != "nt", reason="Windows CMD checks")
@pytest.mark.parametrize("incomplete", [True, False])
def test_windows_installer_rejects_incomplete_or_unrelated_directory(tmp_path, incomplete):
    dist = tmp_path / "Wrong folder & test!"
    project = dist / APP
    project.mkdir(parents=True)
    marker = project / "important.txt"
    marker.write_text("keep", encoding="utf-8")
    if not incomplete:
        (dist / "video_caption_requirements.txt").touch()
    # Exercise only the preconditions. The fixture contains no setup commands.
    original = (INSTALLERS / INSTALL).read_text(encoding="utf-8")
    guards = original.split("\ngit -C ", 1)[0] + "\n:clone\nexit /b 42\n"
    guards += "\n:unexpected\n" + original.split("\n:unexpected\n", 1)[1]
    (dist / INSTALL).write_text(guards, encoding="utf-8")
    result = subprocess.run(
        [os.environ["COMSPEC"], "/d", "/c", "call", str(dist / INSTALL)],
        cwd=tmp_path, input=b"\r\n", capture_output=True, timeout=10,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    assert result.returncode == 1
    assert (b"Extract all files" if incomplete else b"expected main checkout") in result.stdout
    assert marker.read_text(encoding="utf-8") == "keep"
