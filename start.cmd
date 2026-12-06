@echo off
chcp 65001 >nul
cd /d %~dp0
echo Запуск SmartStudyAI на http://localhost:8000
start "" http://localhost:8000/
.venv\Scripts\python.exe server.py
pause
