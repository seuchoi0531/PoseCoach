@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
 echo Run INSTALL.bat first.
 pause
 exit /b 1
)
".venv\Scripts\python.exe" -m prototype.live_app
if errorlevel 1 pause
