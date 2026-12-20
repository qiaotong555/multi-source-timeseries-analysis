@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo 请先在 PyCharm 中创建 .venv 并安装项目依赖。
  pause
  exit /b 1
)
".venv\Scripts\python.exe" run_web.py
pause
