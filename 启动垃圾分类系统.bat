@echo off
chcp 65001 >nul
cd /d "%~dp0"

set "PY_EXE="
if exist "%~dp0.venv\Scripts\python.exe" set "PY_EXE=%~dp0.venv\Scripts\python.exe"
if not defined PY_EXE set "PY_EXE=python"

echo 正在启动垃圾图片分类系统...
"%PY_EXE%" -B -m src.app
if errorlevel 1 (
    echo.
    echo [错误] 启动失败，请检查是否已安装依赖：pip install -r requirements.txt
    pause
)
