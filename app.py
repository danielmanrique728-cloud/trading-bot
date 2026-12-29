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
from telegram_commander import TelegramCommander

BASE_DIR = Path(__file__).parent
STATIC_DIR = BASE_DIR / "static"

bridge = MT5Bridge()
runner = TradingBotRunner(bridge)
commander = TelegramCommander(runner)


@asynccontextmanager
async def lifespan(app: FastAPI):
    if runner.config.get("simulation_mode", False):
        runner.log_event("info", "Modo SIMULACIÓN activo (Paper Trading con $0 reales en riesgo).")
        if runner.config.get("auto_start_sim", False) or runner.config.get("auto_resume", False):
            runner.start()
    else:
        bridge.ensure_connected()
        if runner.config.get("auto_resume", False):
            runner.log_event("info", "Servidor reiniciado/actualizado — reanudando el bot automáticamente.")
            runner.start()
        else:
            runner.log_event("info", "Panel de control listo. Haz clic en 'Escanear Ahora' o 'Iniciar Bot'.")
    commander.start()
    yield
    commander.stop()
    runner.stop("Servidor reiniciando/detenido.", clear_auto_resume=False)
    bridge.shutdown()


app = FastAPI(title="Bot de Trading de Precisión — RoboForex MT5", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class ModePayload(BaseModel):
    mode: str


class PaperResetPayload(BaseModel):
    initial_balance: float = 500.0


class ConfigPayload(BaseModel):
    mode: str | None = None
    simulation_mode: bool | None = None
    paper_initial_balance: float | None = None
    strategy_profile: str | None = None
    watchlist: list[str] | None = None
    risk_pct: float | None = None
    daily_max_loss_pct: float | None = None
    max_consec_losses: int | None = None
    max_open_trades: int | None = None
    max_per_sector: int | None = None
    max_slippage_sl_pct: float | None = None
    enable_breakeven: bool | None = None
    breakeven_trigger_r: float | None = None
    enable_trailing: bool | None = None
    trailing_start_r: float | None = None
    trailing_distance_r: float | None = None
    max_hold_hours: float | None = None
    kill_switch_close_positions: bool | None = None
    use_regime_filter: bool | None = None
    use_news_shield: bool | None = None
    use_market_intel: bool | None = None
    auto_discover_symbols: bool | None = None
    scanner_max_promoted: int | None = None
    scanner_interval_min: int | None = None
    use_ai_filter: bool | None = None
    ai_fail_mode: str | None = None
    gemini_model: str | None = None
    gemini_api_key: str | None = None
    telegram_bot_token: str | None = None
    telegram_chat_id: str | None = None
    mt5_terminal_path: str | None = None


class PresetPayload(BaseModel):
    preset: str


@app.get("/")
async def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
async def health():
    return {
        "ok": True,
        "running": runner.running,
        "mode": runner.config.get("mode", "copilot"),
        "simulation_mode": bool(runner.config.get("simulation_mode", False)),
        "last_scan_at": runner.last_scan_at,
        "kill_switch_triggered": runner.kill_switch_triggered,
    }


@app.get("/api/state")
async def get_state():
    return await runner.get_full_state()


@app.get("/api/symbols")
async def list_symbols():
    return {"symbols": runner.active_broker.get_available_symbols()}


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


@app.post("/api/scanner/sweep")
async def sweep_scanner():
    summary = await runner.sweep_universe_now(force=True)
    await runner.scan_once()
    return {"ok": True, "scanner": summary}


@app.post("/api/news/refresh")
async def refresh_news():
    summary = await runner.refresh_news_now(force=True)
    return {"ok": True, "news": summary}


@app.post("/api/intel/refresh")
async def refresh_intel():
    summary = await runner.refresh_intel_now(force=True)
    return {"ok": True, "intel": summary}


@app.post("/api/reports/generate")
async def generate_report():
    rep = await runner.generate_daily_report_now(send_telegram=False)
    return {"ok": True, "report": rep}


@app.get("/api/reports/latest")
async def latest_report():
    return {"ok": True, "report": runner.last_report}


@app.get("/api/journal")
async def get_journal():
    entries = runner.store.load_trade_journal(limit=40, only_studied=True)
    from trade_journal import summarize_journal_patterns
    return {"ok": True, "entries": entries, "summary": summarize_journal_patterns(entries)}


@app.post("/api/journal/sync")
async def sync_journal():
    res = await runner.sync_trade_journal(days=14)
    return {"ok": True, **res}


@app.post("/api/paper/reset")
async def reset_paper(payload: PaperResetPayload):
    runner.paper_broker.reset_account(payload.initial_balance)
    runner.update_config({"paper_initial_balance": payload.initial_balance})
    runner.log_event("warn", f"Simulador Paper Trading reiniciado con saldo ${payload.initial_balance:.2f}.")
    return {"ok": True, "balance": payload.initial_balance}


@app.post("/api/config/preset")
async def apply_preset(payload: PresetPayload):
    cfg = runner.apply_preset_watchlist(payload.preset)
    return {"ok": True, "config": cfg}


@app.post("/api/config")
async def save_config(payload: ConfigPayload):
    data = {k: v for k, v in payload.model_dump().items() if v is not None}
    for secret_key in ("gemini_api_key", "telegram_bot_token"):
        if secret_key in data and not str(data[secret_key]).strip():
            del data[secret_key]
    cfg = runner.update_config(data)
    return {"ok": True, "config": cfg}


@app.post("/api/telegram/test")
async def test_telegram():
    ok = await runner._notify("✅ Prueba de conexión exitosa desde el Bot de Trading MT5.", force=True)
    return {"ok": ok}


@app.post("/api/signals/{signal_id}/approve")
async def approve_signal(signal_id: str):
    return await runner.approve_signal(signal_id)


@app.post("/api/signals/{signal_id}/reject")
async def reject_signal(signal_id: str):
    return runner.reject_signal(signal_id)


@app.post("/api/positions/{ticket}/close")
async def close_position(ticket: int):
    ok, msg = runner.active_broker.close_position(ticket)
    runner.log_event("success" if ok else "error", msg)
    return {"ok": ok, "message": msg}


@app.post("/api/emergency-close-all")
async def emergency_close_all():
    runner.stop("BOTÓN DE EMERGENCIA activado.")
    res = runner.active_broker.emergency_close_all()
    runner.log_event("warn", f"Emergencia: cerradas {len(res['closed'])} posiciones.")
    return {"ok": True, "result": res}
