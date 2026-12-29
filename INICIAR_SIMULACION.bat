@echo off
chcp 65001 >nul
title Simulador Bot de Trading (Paper Trading - $0 Reales)
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [AVISO] Falta instalar las dependencias primero. Ejecuta INSTALAR.bat.
    pause
    exit /b 1
)

echo ============================================================
echo   Iniciando Bot de Trading en MODO SIMULACION ($0 reales)
echo   Base virtual: $500 USD (escala automatica $50 y $500)
echo   Panel web: http://127.0.0.1:8000
echo ============================================================
".venv\Scripts\python.exe" -m uvicorn app:app --host 127.0.0.1 --port 8000
pause
