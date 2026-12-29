"""
Watchdog / Supervisor de Escritorio para Windows (MetaTrader 5 + Bot FastAPI).
Inspirado en sistemas de producción 24/7:
  1) Verifica que MetaTrader 5 (terminal64.exe) siga vivo; si se cerró y hay ruta configurada,
     lo relanza automáticamente.
  2) Verifica que el servidor del bot responda en /api/health y que su heartbeat (bot_heartbeat.json)
     no esté congelado.
  3) Si el bot se congela o muere, lo reinicia con backoff exponencial y envía alerta por Telegram.

Uso:
  python watchdog.py
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Optional

import httpx

BASE_DIR = Path(__file__).parent
CONFIG_FILE = BASE_DIR / "config.json"
HEARTBEAT_FILE = BASE_DIR / "bot_heartbeat.json"
HEALTH_URL = "http://127.0.0.1:8000/api/health"

CHECK_INTERVAL_SEC = 15
MAX_HEARTBEAT_AGE_SEC = 120
MAX_CONSECUTIVE_FAILS = 3

COMMON_MT5_PATHS = [
    r"C:\Program Files\RoboForex - MetaTrader 5\terminal64.exe",
    r"C:\Program Files\MetaTrader 5\terminal64.exe",
]


def _load_config() -> dict:
    if CONFIG_FILE.exists():
        try:
            return json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _send_telegram_sync(cfg: dict, msg: str) -> None:
    token = str(cfg.get("telegram_bot_token", "") or "").strip()
    chat_id = str(cfg.get("telegram_chat_id", "") or "").strip()
    if not token or not chat_id:
        return
    try:
        httpx.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": chat_id, "text": f"[WATCHDOG MT5]\n{msg}"},
            timeout=8.0,
        )
    except Exception:
        pass


def is_process_running(exe_name: str) -> bool:
    """Verifica en Windows si un proceso (ej. terminal64.exe) está en ejecución."""
    if os.name != "nt":
        return False
    try:
        res = subprocess.run(
            ["tasklist", "/FI", f"IMAGENAME eq {exe_name}", "/NH"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return exe_name.lower() in (res.stdout or "").lower()
    except Exception:
        return False


def find_mt5_executable(cfg: dict) -> Optional[str]:
    custom = str(cfg.get("mt5_terminal_path", "") or "").strip()
    if custom and Path(custom).exists():
        return custom
    for p in COMMON_MT5_PATHS:
        if Path(p).exists():
            return p
    return None


def launch_mt5_if_needed(cfg: dict) -> bool:
    if is_process_running("terminal64.exe"):
        return True
    exe = find_mt5_executable(cfg)
    if not exe:
        print("[WATCHDOG] MetaTrader 5 (terminal64.exe) no está corriendo y no se encontró su ruta.")
        return False
    try:
        print(f"[WATCHDOG] Relanzando MetaTrader 5: {exe}")
        subprocess.Popen([exe], cwd=str(Path(exe).parent))
        _send_telegram_sync(cfg, "⚠️ MetaTrader 5 se había cerrado. Watchdog lo relanzó automáticamente.")
        return True
    except Exception as exc:
        print(f"[WATCHDOG] No se pudo relanzar MT5: {exc}")
        return False


def check_bot_health() -> tuple[bool, str]:
    try:
        resp = httpx.get(HEALTH_URL, timeout=5.0)
        if resp.status_code != 200:
            return False, f"HTTP {resp.status_code}"
        data = resp.json()
        if not data.get("ok"):
            return False, "health ok=False"
    except Exception as exc:
        return False, f"sin respuesta ({exc})"

    # Verificar frescura del heartbeat solo si el bot está en modo running
    if HEARTBEAT_FILE.exists():
        try:
            hb = json.loads(HEARTBEAT_FILE.read_text(encoding="utf-8"))
            if hb.get("running"):
                ts = datetime.fromisoformat(hb["timestamp_utc"])
                age = (datetime.now(timezone.utc) - ts).total_seconds()
                if age > MAX_HEARTBEAT_AGE_SEC:
                    return False, f"heartbeat congelado ({int(age)}s)"
        except Exception:
            pass
    return True, "OK"


def start_bot_process() -> subprocess.Popen:
    venv_py = BASE_DIR / ".venv" / "Scripts" / "python.exe"
    py_exe = str(venv_py) if venv_py.exists() else sys.executable
    cmd = [py_exe, "-m", "uvicorn", "app:app", "--host", "127.0.0.1", "--port", "8000", "--reload", "--reload-include", "*.py"]
    print(f"[WATCHDOG] Iniciando servidor del bot: {' '.join(cmd)}")
    return subprocess.Popen(cmd, cwd=str(BASE_DIR))


def run_watchdog() -> None:
    print("============================================================")
    print("  WATCHDOG 24/7 — BOT DE TRADING MT5 + SUPERVISOR WINDOWS")
    print("============================================================")
    cfg = _load_config()
    bot_proc: Optional[subprocess.Popen] = None
    consecutive_fails = 0
    restart_backoff = 5

    # Si no está corriendo al inicio, arrancarlo
    ok, _ = check_bot_health()
    if not ok:
        if not cfg.get("simulation_mode", False):
            launch_mt5_if_needed(cfg)
        bot_proc = start_bot_process()
        time.sleep(5)

    try:
        while True:
            cfg = _load_config()
            if not cfg.get("simulation_mode", False):
                launch_mt5_if_needed(cfg)
            ok, reason = check_bot_health()

            if ok:
                consecutive_fails = 0
                restart_backoff = 5
            else:
                consecutive_fails += 1
                print(f"[WATCHDOG] Fallo salud ({consecutive_fails}/{MAX_CONSECUTIVE_FAILS}): {reason}")
                if consecutive_fails >= MAX_CONSECUTIVE_FAILS:
                    _send_telegram_sync(
                        cfg,
                        f"🚨 Bot no responde ({reason}). Reiniciando automáticamente en {restart_backoff}s...",
                    )
                    if bot_proc is not None and bot_proc.poll() is None:
                        try:
                            bot_proc.terminate()
                            bot_proc.wait(timeout=8)
                        except Exception:
                            bot_proc.kill()
                    time.sleep(restart_backoff)
                    bot_proc = start_bot_process()
                    consecutive_fails = 0
                    restart_backoff = min(restart_backoff * 2, 120)

            time.sleep(CHECK_INTERVAL_SEC)
    except KeyboardInterrupt:
        print("\n[WATCHDOG] Detenido manualmente.")
        if bot_proc is not None and bot_proc.poll() is None:
            bot_proc.terminate()


if __name__ == "__main__":
    run_watchdog()
