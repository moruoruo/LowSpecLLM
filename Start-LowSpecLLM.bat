@echo off
chcp 65001 >nul
cd /d "%~dp0"
if exist "%~dp0LowSpecLLM-Desktop.exe" (
    start "" "%~dp0LowSpecLLM-Desktop.exe"
    exit /b 0
)
echo [LowSpecLLM] Launching Graphical Web Operating Studio...
if exist "%~dp0python\python.exe" (
    "%~dp0python\python.exe" -X utf8 -m lowspecllm serve --port 8090
) else (
    python -X utf8 -m lowspecllm serve --port 8090
)
if errorlevel 1 (
    echo [Error] Failed to start LowSpecLLM. Ensure Python 3.10+ is installed.
    pause
)
