@echo off
chcp 65001 >nul
title Bot de Trading de Precision - RoboForex MT5
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [AVISO] Falta instalar las dependencias primero.
    echo Por favor haz doble clic en INSTALAR.bat una sola vez y luego vuelve a abrir INICIAR_BOT.bat.
    pause
    exit /b 1
)

echo ============================================================
echo   Iniciando Bot de Trading de Precision (Opcion C)
echo   Asegurate de tener MetaTrader 5 abierto con Algo Trading en VERDE.
echo   Panel web: http://127.0.0.1:8000
echo ============================================================
start "" "http://127.0.0.1:8000"
".venv\Scripts\python.exe" -m uvicorn app:app --host 127.0.0.1 --port 8000 --reload --reload-include "*.py"
pause
