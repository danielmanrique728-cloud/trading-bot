@echo off
chcp 65001 >nul
title Detener Bot de Trading
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0stop_services.ps1"
echo Bot y Agente GitHub Sync detenidos.
pause
