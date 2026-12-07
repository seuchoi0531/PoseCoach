@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
 echo Run INSTALL.bat first.
 pause
 exit /b 1
)
".venv\Scripts\python.exe" -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 (
 echo Model dependency install failed.
 pause
 exit /b 1
)
echo Completed. Motion classification is always enabled. Run RUN.bat.
pause
