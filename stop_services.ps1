# Detiene limpiamente el servidor FastAPI del bot y el agente GitHub Auto-Sync
$ErrorActionPreference = "SilentlyContinue"
$BotDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$PidFile = Join-Path $BotDir "services.pid.json"

# 1. Matar por árbol de procesos (/T) los PIDs registrados en services.pid.json
if (Test-Path $PidFile) {
    try {
        $saved = Get-Content $PidFile -Raw | ConvertFrom-Json
        foreach ($id in @($saved.server_pid, $saved.sync_pid)) {
            if ($id -and ($id -as [int]) -gt 0) {
                & taskkill.exe /PID $id /T /F 2>$null | Out-Null
            }
        }
    } catch {}
    Remove-Item $PidFile -Force -ErrorAction SilentlyContinue
}

# 2. Limpieza de respaldo por línea de comandos (cualquier uvicorn/git_sync huérfano del bot)
$procs = Get-CimInstance Win32_Process | Where-Object {
    $_.CommandLine -and (
        ($_.CommandLine -like "*run_server.py*") -or
        ($_.CommandLine -like "*uvicorn*app:app*8000*") -or
        ($_.CommandLine -like "*git_sync_agent.py*") -or
        (($_.CommandLine -like "*$BotDir*" -or $_.CommandLine -like "*trading_bot*") -and $_.CommandLine -like "*multiprocessing.spawn*")
    )
}
foreach ($p in $procs) {
    & taskkill.exe /PID $p.ProcessId /T /F 2>$null | Out-Null
}

# 3. Esperar brevemente a que el puerto 8000 quede libre
for ($i = 0; $i -lt 10; $i++) {
    $listening = Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue
    if (-not $listening) { break }
    Start-Sleep -Milliseconds 300
}
