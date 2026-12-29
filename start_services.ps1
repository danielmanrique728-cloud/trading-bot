# Inicia el servidor FastAPI del bot y el agente GitHub Auto-Sync como procesos
# 100% independientes en Windows (fuera del árbol/Job Object de Antigravity o terminales).
$ErrorActionPreference = "SilentlyContinue"
$BotDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$Py = Join-Path $BotDir ".venv\Scripts\python.exe"
if (-not (Test-Path $Py)) {
    Write-Error "No se encontró el entorno virtual en $Py"
    exit 1
}

# 1. Detener instancias previas propias si existieran
& (Join-Path $BotDir "stop_services.ps1")
Start-Sleep -Milliseconds 600

# 2. Marcar nuevo arranque en server.log (manteniendo historial sin bloquear)
$stamp = (Get-Date).ToString("yyyy-MM-dd HH:mm:ss")
Add-Content -Path (Join-Path $BotDir "server.log") -Value "`n===== ARRANQUE INDEPENDIENTE [$stamp] =====" -Encoding UTF8

# 3. Lanzar via WMI Win32_Process (el padre es WmiPrvSE.exe, 100% desacoplado de Antigravity)
#    ShowWindow = 0 oculta la ventana de consola; cmd.exe redirige stdout/stderr a archivo
#    para evitar el fallo NoneType.isatty() de pythonw con uvicorn y conservar logs completos.
$startup = New-CimInstance -ClassName Win32_ProcessStartup -Property @{ ShowWindow = [uint16]0 } -ClientOnly

$cmdServer = 'cmd.exe /d /c .venv\Scripts\python.exe -u run_server.py >> server.log 2>&1'
$resServer = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
    CommandLine = $cmdServer
    CurrentDirectory = $BotDir
    ProcessStartupInformation = $startup
}

$cmdSync = 'cmd.exe /d /c .venv\Scripts\python.exe -u git_sync_agent.py >> git_sync_stdout.log 2>&1'
$resSync = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
    CommandLine = $cmdSync
    CurrentDirectory = $BotDir
    ProcessStartupInformation = $startup
}

$pids = @{
    server_pid = $resServer.ProcessId
    sync_pid   = $resSync.ProcessId
    started_at = $stamp
}
$pids | ConvertTo-Json | Set-Content -Path (Join-Path $BotDir "services.pid.json") -Encoding UTF8

# 4. Esperar hasta 10s a que http://127.0.0.1:8000/api/health responda
$ok = $false
for ($i = 0; $i -lt 20; $i++) {
    Start-Sleep -Milliseconds 500
    try {
        $r = Invoke-WebRequest -Uri "http://127.0.0.1:8000/api/health" -UseBasicParsing -TimeoutSec 2
        if ($r.StatusCode -eq 200) { $ok = $true; break }
    } catch {}
}

Write-Output "SERVER_PID=$($resServer.ProcessId) (rc=$($resServer.ReturnValue)) | SYNC_PID=$($resSync.ProcessId) (rc=$($resSync.ReturnValue)) | HEALTH_OK=$ok"
if (-not $ok) { exit 1 }
