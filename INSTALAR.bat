@echo off
chcp 65001 >nul
title Instalador Automatico - Bot de Trading MT5
cd /d "%~dp0"

echo ============================================================
echo   INSTALADOR AUTOMATICO - BOT DE TRADING DE PRECISION MT5
echo ============================================================
echo.

REM 1. Buscar Python 3.12 (compatible 100% con la libreria MetaTrader5)
set "PY_CMD="
where py >nul 2>&1
if %errorlevel%==0 (
    py -3.12 --version >nul 2>&1
    if %errorlevel%==0 set "PY_CMD=py -3.12"
)

if "%PY_CMD%"=="" (
    if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" (
        set "PY_CMD=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
    )
)

if "%PY_CMD%"=="" (
    where python >nul 2>&1
    if %errorlevel%==0 (
        python --version >nul 2>&1
        if %errorlevel%==0 set "PY_CMD=python"
    )
)

if "%PY_CMD%"=="" (
    echo [AVISO] No se encontro Python 3.12 en esta PC.
    echo Intentando instalar Python 3.12 automaticamente con winget...
    where winget >nul 2>&1
    if %errorlevel%==0 (
        winget install --id Python.Python.3.12 --exact --accept-package-agreements --accept-source-agreements
        if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" (
            set "PY_CMD=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
        )
    )
)

if "%PY_CMD%"=="" (
    echo.
    echo [ERROR] No se pudo instalar Python automaticamente.
    echo Descarga e instala Python 3.12 (64-bit) desde:
    echo   https://www.python.org/downloads/release/python-31210/
    echo IMPORTANTE: Marca la casilla "Add python.exe to PATH" al instalar.
    echo Luego vuelve a ejecutar este archivo INSTALAR.bat.
    pause
    exit /b 1
)

echo [1/3] Usando Python: %PY_CMD%
echo [2/3] Creando entorno virtual (.venv)...
if not exist ".venv\Scripts\python.exe" (
    %PY_CMD% -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Fallo al crear el entorno virtual.
        pause
        exit /b 1
    )
)

echo [3/3] Instalando dependencias (MetaTrader5, pandas, numpy, FastAPI)...
".venv\Scripts\pip.exe" install --upgrade pip >nul 2>&1
".venv\Scripts\pip.exe" install -r requirements.txt
if errorlevel 1 (
    echo [ERROR] Fallo al instalar las librerias. Revisa tu conexion a internet.
    pause
    exit /b 1
)

if not exist "config.json" (
    if exist "config.example.json" (
        copy /Y "config.example.json" "config.json" >nul
    )
)

echo.
echo ============================================================
echo   INSTALACION COMPLETADA CON EXITO!
echo   1) Abre MetaTrader 5 y activa el boton "Algo Trading" (verde).
echo   2) Haz doble clic en INICIAR_BOT.bat para abrir el panel.
echo ============================================================
pause
