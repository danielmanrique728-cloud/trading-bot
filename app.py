"""
Servidor web local (FastAPI) para el Panel de Control del Bot de Trading (Opción C).
Solo escucha en localhost (127.0.0.1:8000) por seguridad.
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from bot_runner import TradingBotRunner
from mt5_bridge import MT5Bridge

BASE_DIR = Path(__file__).parent
STATIC_DIR = BASE_DIR / "static"

bridge = MT5Bridge()
runner = TradingBotRunner(bridge)


@asynccontextmanager
async def lifespan(app: FastAPI):
    bridge.ensure_connected()
    if runner.config.get("auto_resume"):
        runner.log_event("info", "Servidor reiniciado/actualizado — reanudando el bot automáticamente.")
        runner.start()
    else:
        runner.log_event("info", "Panel de control listo. Haz clic en 'Escanear Ahora' o 'Iniciar Bot'.")
    yield
    runner.stop("Servidor reiniciando/detenido.", clear_auto_resume=False)
    bridge.shutdown()


app = FastAPI(title="Bot de Trading de Precisión — RoboForex MT5", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class ModePayload(BaseModel):
    mode: str


class ConfigPayload(BaseModel):
    mode: str | None = None
    strategy_profile: str | None = None
    watchlist: list[str] | None = None
    risk_pct: float | None = None
    daily_max_loss_pct: float | None = None
    max_consec_losses: int | None = None
    max_open_trades: int | None = None
    max_per_sector: int | None = None
    use_news_shield: bool | None = None
    use_ai_filter: bool | None = None
    gemini_api_key: str | None = None


class PresetPayload(BaseModel):
    preset: str


@app.get("/")
async def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/state")
async def get_state():
    return await runner.get_full_state()


@app.get("/api/symbols")
async def list_symbols():
    return {"symbols": bridge.get_available_symbols()}


@app.post("/api/bot/start")
async def start_bot():
    runner.start()
    return {"ok": True, "running": runner.running}


@app.post("/api/bot/stop")
async def stop_bot():
    runner.stop("Pausado desde el panel.")
    return {"ok": True, "running": runner.running}


@app.post("/api/bot/mode")
async def set_mode(payload: ModePayload):
    if payload.mode not in ("copilot", "auto"):
        return JSONResponse({"ok": False, "error": "Modo inválido"}, status_code=400)
    cfg = runner.update_config({"mode": payload.mode})
    return {"ok": True, "config": cfg}


@app.post("/api/bot/scan-now")
async def scan_now():
    return await runner.scan_once()


@app.post("/api/news/refresh")
async def refresh_news():
    summary = await runner.refresh_news_now(force=True)
    return {"ok": True, "news": summary}


@app.post("/api/config/preset")
async def apply_preset(payload: PresetPayload):
    cfg = runner.apply_preset_watchlist(payload.preset)
    return {"ok": True, "config": cfg}


@app.post("/api/config")
async def save_config(payload: ConfigPayload):
    data = {k: v for k, v in payload.model_dump().items() if v is not None}
    # No sobrescribir gemini_api_key si el usuario dejó el campo vacío
    if "gemini_api_key" in data and not data["gemini_api_key"].strip():
        del data["gemini_api_key"]
    cfg = runner.update_config(data)
    return {"ok": True, "config": cfg}


@app.post("/api/signals/{signal_id}/approve")
async def approve_signal(signal_id: str):
    return await runner.approve_signal(signal_id)


@app.post("/api/signals/{signal_id}/reject")
async def reject_signal(signal_id: str):
    return runner.reject_signal(signal_id)


@app.post("/api/positions/{ticket}/close")
async def close_position(ticket: int):
    ok, msg = bridge.close_position(ticket)
    runner.log_event("success" if ok else "error", msg)
    return {"ok": ok, "message": msg}


@app.post("/api/emergency-close-all")
async def emergency_close_all():
    runner.stop("BOTÓN DE EMERGENCIA activado.")
    res = bridge.emergency_close_all()
    runner.log_event("warn", f"Emergencia: cerradas {len(res['closed'])} posiciones.")
    return {"ok": True, "result": res}
