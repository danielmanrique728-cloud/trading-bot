@echo off
chcp 65001 >nul
title Watchdog 24/7 - Bot de Trading MT5
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [AVISO] Falta instalar las dependencias primero. Ejecuta INSTALAR.bat.
    pause
    exit /b 1
)

echo ============================================================
echo   Iniciando Watchdog 24/7 (Supervisa MT5 + Servidor Bot)
echo   Panel web: http://127.0.0.1:8000
echo ============================================================
".venv\Scripts\python.exe" watchdog.py
pause
