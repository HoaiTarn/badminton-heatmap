@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\pythonw.exe" (
    start "" ".venv\Scripts\pythonw.exe" -m scripts.run_gui %*
) else if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m scripts.run_gui %*
) else (
    py -3.12 -m scripts.run_gui %*
)
