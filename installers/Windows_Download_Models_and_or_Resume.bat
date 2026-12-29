@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0SECourses_Video_Captioner_Pro" 2>nul || goto :missing
if not exist "venv\Scripts\python.exe" goto :incomplete
if not exist "Models_Downloader.py" goto :incomplete
set "VIRTUAL_ENV=%CD%\venv"
set "PATH=%VIRTUAL_ENV%\Scripts;%PATH%"
set "PYTHONUTF8=1"
"venv\Scripts\python.exe" Models_Downloader.py %*
set "DOWNLOAD_EXIT=%ERRORLEVEL%"
popd
if not "%DOWNLOAD_EXIT%"=="0" pause
exit /b %DOWNLOAD_EXIT%

:incomplete
popd
:missing
echo ERROR: Run Windows_Install_and_Update.bat in this folder first.
pause
exit /b 1
