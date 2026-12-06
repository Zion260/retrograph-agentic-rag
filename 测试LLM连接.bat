@echo off
chcp 65001 >nul
cd /d "%~dp0"
title RetroGraph LLM Check
".venv\Scripts\python.exe" "scripts\check_llm.py"
echo.
pause
