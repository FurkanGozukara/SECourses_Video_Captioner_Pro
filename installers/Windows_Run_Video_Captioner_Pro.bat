@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0SECourses_Video_Captioner_Pro" 2>nul || goto :missing
if not exist "venv\Scripts\python.exe" goto :incomplete
if not exist "secourses_app.py" goto :incomplete

set "VIRTUAL_ENV=%CD%\venv"
set "PATH=%VIRTUAL_ENV%\Scripts;%PATH%"
if not defined HF_HOME set "HF_HOME=%CD%\models"
if not defined PYTORCH_CUDA_ALLOC_CONF set "PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.8"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "PYTHONUNBUFFERED=1"
set "HF_HUB_ENABLE_HF_TRANSFER=0"
if not defined CUDA_DEVICE_ORDER set "CUDA_DEVICE_ORDER=PCI_BUS_ID"
if not defined CUDA_MODULE_LOADING set "CUDA_MODULE_LOADING=LAZY"

set "BROWSER_OPTION="
if "%VCAP_NO_BROWSER%"=="1" set "BROWSER_OPTION=--no-browser"
"venv\Scripts\python.exe" secourses_app.py %BROWSER_OPTION% %*
set "APP_EXIT=%ERRORLEVEL%"
popd
pause
exit /b %APP_EXIT%

:incomplete
popd
:missing
echo ERROR: Run Windows_Install_and_Update.bat in this folder first.
pause
exit /b 1
