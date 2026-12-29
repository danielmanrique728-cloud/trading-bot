@echo off
chcp 65001 >nul
title Iniciar Bot en Segundo Plano (Independiente)
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [AVISO] Ejecuta INSTALAR.bat primero.
    pause
    exit /b 1
)

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0start_services.ps1"
echo.
echo Bot y Agente GitHub Sync iniciados en segundo plano (100%% independientes).
echo Panel web: http://127.0.0.1:8000
echo Para detenerlos cuando quieras, ejecuta DETENER_BOT.bat
timeout /t 3 >nul
