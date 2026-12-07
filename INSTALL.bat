@echo off
setlocal
cd /d "%~dp0"
set "pause_after=1"
if /i "%~1"=="--no-pause" set "pause_after="
if exist ".venv\Scripts\python.exe" goto install
py -3.11 -c "import sys; print(sys.version)" >nul 2>&1
if errorlevel 1 goto try312
py -3.11 -m venv .venv
if errorlevel 1 goto fail
goto install
:try312
py -3.12 -c "import sys; print(sys.version)" >nul 2>&1
if errorlevel 1 goto missing
py -3.12 -m venv .venv
if errorlevel 1 goto fail
:install
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto fail
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto fail
".venv\Scripts\python.exe" -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 goto fail
echo Installation complete. Model is always enabled. Run RUN.bat.
if defined pause_after pause
exit /b 0
:missing
echo Install 64-bit Python 3.11 or 3.12 with the Python Launcher first.
echo Python 3.13 and later are not supported by this pinned build.
if defined pause_after pause
exit /b 1
:fail
echo Installation failed. Check the error above. Do not close before reading it.
if defined pause_after pause
exit /b 1
