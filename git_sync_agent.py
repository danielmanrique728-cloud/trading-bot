"""
Agente autónomo de sincronización continua con GitHub (origin/main).
Revisa cada 60 segundos si hay nuevos commits en el repositorio remoto y,
cuando detecta un cambio, ejecuta `git pull --ff-only origin main` automáticamente.
Si cambia `requirements.txt`, reinstala dependencias automáticamente.
Costo de tokens IA: $0.
"""
from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import time

REPO_DIR = Path(__file__).parent
GIT_EXE = Path(r"C:\Program Files\Git\cmd\git.exe")
PIP_EXE = REPO_DIR / ".venv" / "Scripts" / "pip.exe"
LOG_FILE = REPO_DIR / "git_sync.log"
STATUS_FILE = REPO_DIR / "git_sync_status.json"
POLL_SECONDS = 60


CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def git_cmd(*args: str) -> subprocess.CompletedProcess:
    exe = str(GIT_EXE) if GIT_EXE.exists() else "git"
    return subprocess.run(
        [exe, *args],
        cwd=str(REPO_DIR),
        capture_output=True,
        text=True,
        timeout=30,
        creationflags=CREATE_NO_WINDOW,
    )


def log(msg: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def write_status(state: str, detail: str, local_commit: str = "") -> None:
    payload = {
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "state": state,
        "detail": detail,
        "commit": local_commit,
        "poll_seconds": POLL_SECONDS,
    }
    STATUS_FILE.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def sync_once() -> None:
    fetch = git_cmd("fetch", "origin", "main")
    if fetch.returncode != 0:
        err = (fetch.stderr or fetch.stdout or "error de red").strip()
        log(f"WARN: git fetch falló: {err}")
        write_status("warn", f"git fetch falló: {err}")
        return

    local_sha = git_cmd("rev-parse", "HEAD").stdout.strip()
    remote_sha = git_cmd("rev-parse", "origin/main").stdout.strip()

    if not local_sha or not remote_sha:
        return

    if local_sha == remote_sha:
        write_status("up_to_date", "Repositorio sincronizado con origin/main.", local_sha[:7])
        return

    # Verificar cuántos commits está adelantado origin/main
    behind = git_cmd("rev-list", "--count", "HEAD..origin/main").stdout.strip()
    if behind == "0":
        write_status("ahead", "Tu copia local tiene commits pendientes por subir.", local_sha[:7])
        return

    # Verificar si hay cambios locales en archivos rastreados antes de hacer pull
    dirty = git_cmd("status", "--porcelain", "--untracked-files=no").stdout.strip()
    if dirty:
        msg = f"Hay {behind} commit(s) nuevo(s) en GitHub, pero tienes ediciones locales sin commit. Pull pausado por seguridad."
        log(f"WARN: {msg}")
        write_status("blocked_dirty", msg, local_sha[:7])
        return

    # Comprobar si requirements.txt cambió
    changed_files = git_cmd("diff", "--name-only", f"{local_sha}..{remote_sha}").stdout.splitlines()
    req_changed = "requirements.txt" in [f.strip() for f in changed_files]

    pull = git_cmd("pull", "--ff-only", "origin", "main")
    if pull.returncode != 0:
        err = (pull.stderr or pull.stdout).strip()
        log(f"ERROR: git pull --ff-only falló: {err}")
        write_status("error", f"git pull falló: {err}", local_sha[:7])
        return

    new_sha = git_cmd("rev-parse", "--short", "HEAD").stdout.strip()
    commit_msg = git_cmd("log", "-1", "--pretty=%an: %s").stdout.strip()
    log(f"OK: Actualizado desde GitHub ({behind} commit(s)) -> {new_sha} ({commit_msg})")

    if req_changed and PIP_EXE.exists():
        log("INFO: requirements.txt cambió; instalando nuevas dependencias...")
        pip_res = subprocess.run(
            [str(PIP_EXE), "install", "-r", "requirements.txt"],
            cwd=str(REPO_DIR),
            capture_output=True,
            text=True,
            timeout=180,
            creationflags=CREATE_NO_WINDOW,
        )
        if pip_res.returncode == 0:
            log("OK: Dependencias actualizadas correctamente.")
        else:
            log(f"WARN: pip install devolvió error: {(pip_res.stderr or '')[:200]}")

    write_status("updated", f"Actualizado a {new_sha} — {commit_msg}", new_sha)


def main() -> None:
    log(f"Agente Auto-Sync GitHub iniciado (revisando origin/main cada {POLL_SECONDS}s)...")
    while True:
        try:
            sync_once()
        except Exception as exc:
            log(f"ERROR inesperado en sync_once: {exc}")
            write_status("error", str(exc))
        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    main()
