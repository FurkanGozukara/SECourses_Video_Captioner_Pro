@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0" || exit /b 1

echo SECourses Video Captioner Pro - Install or update
echo Requirements: 64-bit Python 3.12, Git, FFmpeg and FFprobe, compatible NVIDIA driver, CUDA, cuDNN and C++ tools.
echo One-time Windows setup: https://www.patreon.com/SECourses/posts/1-click-windows-172290854
echo.

set "APP_DIR=SECourses_Video_Captioner_Pro"
set "VENV_DIR=%APP_DIR%\venv"
set "VENV_PYTHON=%VENV_DIR%\Scripts\python.exe"
set "REPO=https://github.com/FurkanGozukara/SECourses_Video_Captioner_Pro"
set "UV_SKIP_WHEEL_FILENAME_CHECK=1"
set "UV_LINK_MODE=copy"
set "PYTHONUTF8=1"
if not exist "video_caption_requirements.txt" (
    echo ERROR: Extract all files from the ZIP into the same folder.
    goto :failed
)
if not exist "%APP_DIR%" goto :clone
echo Checking the existing installation...
if not exist "%APP_DIR%\.git" goto :unexpected
git -C "%APP_DIR%" remote get-url origin | findstr /i /x /l /c:"%REPO%" /c:"%REPO%.git" >nul
if errorlevel 1 goto :unexpected
git -C "%APP_DIR%" branch --show-current | findstr /x /l main >nul
if errorlevel 1 goto :unexpected
git -C "%APP_DIR%" diff --quiet HEAD -- || goto :modified
echo Updating SECourses Video Captioner Pro...
git -C "%APP_DIR%" pull --quiet --ff-only origin main || goto :failed
goto :environment

:clone
echo Downloading SECourses Video Captioner Pro...
git clone --quiet --branch main "%REPO%" "%APP_DIR%" || goto :failed

:environment
set "CHECK=import sys; sys.exit(0 if sys.version_info[:2] == (3, 12) and sys.maxsize > 2**32 else 1)"
if not exist "%VENV_PYTHON%" goto :create
"%VENV_PYTHON%" -c "%CHECK%" || goto :create
echo Reusing the existing Python 3.12 virtual environment.
goto :install

:create
set "PY_CMD=py -3.12"
py -3.12 -c "%CHECK%" >nul 2>&1
if errorlevel 1 (
    set "PY_CMD=python"
    python -c "%CHECK%" >nul 2>&1
    if errorlevel 1 (
        echo ERROR: Install 64-bit Python 3.12 using the Windows setup above.
        goto :failed
    )
)
if exist "%VENV_DIR%" (
    %PY_CMD% -c "import pathlib, time; src=pathlib.Path(r'%VENV_DIR%'); dest=src.parent / 'temp' / ('venv_previous_' + str(time.time_ns())); dest.parent.mkdir(exist_ok=True); src.rename(dest); print('Previous environment saved in', dest)" || goto :failed
)
echo Creating the Python 3.12 virtual environment...
%PY_CMD% -m venv "%VENV_DIR%" || goto :failed

:install
set "VIRTUAL_ENV=%CD%\%VENV_DIR%"
set "PATH=%VIRTUAL_ENV%\Scripts;%PATH%"
"%VENV_PYTHON%" -m pip install --upgrade pip || goto :failed
"%VENV_PYTHON%" -m pip install uv || goto :failed
"%VENV_DIR%\Scripts\uv.exe" pip install --python "%VENV_PYTHON%" -r video_caption_requirements.txt || goto :failed

pushd "%APP_DIR%" || goto :failed
"venv\Scripts\python.exe" -m vcap.core.cuda_runtime --repair
set "REPAIR_EXIT=%ERRORLEVEL%"
popd
if not "%REPAIR_EXIT%"=="0" goto :failed

popd
echo.
echo SECourses Video Captioner Pro installation/update completed.
echo Start with Windows_Run_Video_Captioner_Pro.bat.
echo Models download automatically on first use, or use Windows_Download_Models_and_or_Resume.bat.
pause
exit /b 0

:unexpected
echo ERROR: The existing folder is not the expected main checkout. Extract the ZIP to a new folder.
goto :failed
:modified
echo ERROR: Save or commit your local code changes before updating. Your files have been kept.
:failed
popd
echo.
echo ERROR: Installation or update failed. Review the messages above.
pause
exit /b 1
