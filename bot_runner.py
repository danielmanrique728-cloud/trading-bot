"""
Controlador principal del bot (Opción C: Modo Copiloto / Modo Automático).
Incluye:
  - Escaneo multi-temporal (H1/H4 o M15/H1 según perfil elegido)
  - Escudo gratuito de Calendario Económico (bloquea entradas ±30 min en noticias USD de alto impacto)
  - Lector gratuito de noticias RSS por activo (bloquea compras ante alertas negativas graves)
  - Filtro opcional de IA (Gemini API) que además recibe los titulares en vivo
  - Límite de correlación por sector y Freno Diario de pérdidas (Kill Switch)
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from typing import Optional

from ai_filter import evaluate_signal_with_gemini
from engine_strategy import (
    DEFAULT_WATCHLIST,
    M15_FAST_WATCHLIST,
    STRATEGY_PROFILES,
    LiveSignal,
    analyze_symbol_snapshot,
)
from mt5_bridge import MT5Bridge
from news_engine import NewsEngine

BASE_DIR = Path(__file__).parent
CONFIG_FILE = BASE_DIR / "config.json"
SIGNAL_LOG_FILE = BASE_DIR / "signals_history.json"


DEFAULT_CONFIG = {
    "mode": "copilot",  # "copilot" | "auto"
    "strategy_profile": "squeeze_brk20",
    "watchlist": DEFAULT_WATCHLIST,
    "risk_pct": 1.0,
    "daily_max_loss_pct": 3.0,
    "max_consec_losses": 3,
    "max_open_trades": 3,
    "max_per_sector": 1,
    "scan_interval_sec": 30,
    "signal_expiry_min": 20,
    "use_news_shield": True,
    "use_ai_filter": False,
    "gemini_api_key": "",
    "auto_resume": False,
}


class TradingBotRunner:
    def __init__(self, bridge: MT5Bridge) -> None:
        self.bridge = bridge
        self.news = NewsEngine(blackout_minutes=30)
        self.config: dict = self._load_config()
        self.running: bool = False
        self.kill_switch_triggered: bool = False
        self.kill_switch_reason: str = ""
        self.last_scan_at: Optional[str] = None
        self.radar: list[dict] = []
        self.pending_signals: dict[str, LiveSignal] = {}
        self.signal_history: list[dict] = self._load_signal_history()
        self.activity_log: list[dict] = []
        self._processed_bars: set[tuple[str, str]] = set()
        self._task: Optional[asyncio.Task] = None

    def _load_config(self) -> dict:
        if CONFIG_FILE.exists():
            try:
                saved = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
                merged = dict(DEFAULT_CONFIG)
                merged.update(saved)
                return merged
            except Exception:
                pass
        return dict(DEFAULT_CONFIG)

    def save_config(self) -> None:
        CONFIG_FILE.write_text(json.dumps(self.config, indent=2, ensure_ascii=False), encoding="utf-8")

    def _load_signal_history(self) -> list[dict]:
        if SIGNAL_LOG_FILE.exists():
            try:
                return json.loads(SIGNAL_LOG_FILE.read_text(encoding="utf-8"))[-100:]
            except Exception:
                pass
        return []

    def _save_signal_history(self) -> None:
        SIGNAL_LOG_FILE.write_text(
            json.dumps(self.signal_history[-100:], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def log_event(self, level: str, message: str) -> None:
        now = datetime.now().strftime("%H:%M:%S")
        self.activity_log.insert(0, {"time": now, "level": level, "message": message})
        self.activity_log = self.activity_log[:80]

    def update_config(self, updates: dict) -> dict:
        allowed_keys = set(DEFAULT_CONFIG.keys())
        for k, v in updates.items():
            if k not in allowed_keys:
                continue
            if k == "mode" and v not in ("copilot", "auto"):
                continue
            if k == "strategy_profile" and v not in STRATEGY_PROFILES:
                continue
            if k == "risk_pct":
                v = max(0.25, min(float(v), 3.0))
            if k == "daily_max_loss_pct":
                v = max(1.0, min(float(v), 10.0))
            if k == "max_open_trades":
                v = max(1, min(int(v), 5))
            if k == "max_per_sector":
                v = max(1, min(int(v), 2))
            self.config[k] = v
        self.save_config()
        self.log_event(
            "info",
            f"Configuración actualizada (modo: {self.config['mode']}, perfil: {self.config['strategy_profile']}, noticias: {'ON' if self.config.get('use_news_shield', True) else 'OFF'}).",
        )
        return self.public_config()

    def apply_preset_watchlist(self, preset: str) -> dict:
        if preset == "m15_fast":
            return self.update_config({"strategy_profile": "m15_pullback_vwap", "watchlist": M15_FAST_WATCHLIST})
        return self.update_config({"strategy_profile": "squeeze_brk20", "watchlist": DEFAULT_WATCHLIST})

    def public_config(self) -> dict:
        c = dict(self.config)
        c["has_gemini_key"] = bool(c.get("gemini_api_key", "").strip())
        c["gemini_api_key"] = ""
        return c

    def start(self) -> None:
        if self.running:
            return
        self.kill_switch_triggered = False
        self.kill_switch_reason = ""
        self.running = True
        if not self.config.get("auto_resume"):
            self.config["auto_resume"] = True
            self.save_config()
        self.log_event("success", f"Bot iniciado en modo {'AUTOMÁTICO' if self.config['mode'] == 'auto' else 'COPILOTO'}.")
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._loop())

    def stop(self, reason: str = "Pausado por el usuario.", clear_auto_resume: bool = True) -> None:
        self.running = False
        if clear_auto_resume and self.config.get("auto_resume"):
            self.config["auto_resume"] = False
            self.save_config()
        self.log_event("warn", f"Bot detenido: {reason}")

    async def _loop(self) -> None:
        while self.running:
            try:
                await self.scan_once()
            except Exception as exc:
                self.log_event("error", f"Error en ciclo de escaneo: {exc}")
            await asyncio.sleep(int(self.config.get("scan_interval_sec", 30)))

    def _expire_old_signals(self) -> None:
        expiry_min = int(self.config.get("signal_expiry_min", 20))
        now = datetime.now(timezone.utc)
        for sid in list(self.pending_signals.keys()):
            sig = self.pending_signals[sid]
            created = datetime.fromisoformat(sig.created_at)
            if now - created > timedelta(minutes=expiry_min):
                sig.status = "expired"
                self.signal_history.insert(0, sig.to_dict())
                self._save_signal_history()
                del self.pending_signals[sid]
                self.log_event("info", f"Señal {sig.symbol} ({sig.direction}) expiró sin confirmación.")

    def _check_kill_switch(self, acc: dict) -> bool:
        if not acc.get("connected"):
            return False
        bal = float(acc.get("balance", 0.0))
        today_pnl = float(acc.get("today_total_pnl", 0.0))
        consec = int(acc.get("today_consec_losses", 0))
        max_loss_pct = float(self.config.get("daily_max_loss_pct", 3.0))
        max_consec = int(self.config.get("max_consec_losses", 3))

        if bal > 0 and today_pnl < 0 and (abs(today_pnl) / bal * 100.0) >= max_loss_pct:
            self.kill_switch_triggered = True
            self.kill_switch_reason = f"Límite de pérdida diaria alcanzado (${today_pnl:.2f} / -{max_loss_pct}%)."
            self.stop(self.kill_switch_reason)
            return True
        if consec >= max_consec:
            self.kill_switch_triggered = True
            self.kill_switch_reason = f"Freno de racha: {consec} pérdidas seguidas hoy."
            self.stop(self.kill_switch_reason)
            return True
        return False

    def _can_open_in_sector(self, symbol: str, sector: str, open_positions: list[dict]) -> tuple[bool, str]:
        max_total = int(self.config.get("max_open_trades", 3))
        max_sec = int(self.config.get("max_per_sector", 1))
        if len(open_positions) >= max_total:
            return False, f"Máximo de {max_total} operaciones abiertas alcanzado."
        if any(p["symbol"] == symbol for p in open_positions):
            return False, f"Ya existe una operación abierta en {symbol}."
        sec_count = sum(1 for p in open_positions if p["sector"] == sector)
        if sec_count >= max_sec:
            return False, f"Límite de correlación: ya tienes {sec_count} operación abierta en el sector '{sector}'."
        return True, ""

    async def refresh_news_now(self, force: bool = True) -> dict:
        watchlist = list(self.config.get("watchlist", DEFAULT_WATCHLIST))
        await self.news.refresh_watchlist_news(watchlist, force=force)
        summary = self.news.get_dashboard_summary(watchlist)
        self.log_event(
            "info",
            f"Noticias y calendario actualizados ({len(summary['headlines_feed'])} titulares, {len(summary['macro']['upcoming_high_impact'])} eventos macro USD).",
        )
        return summary

    async def scan_once(self) -> dict:
        self._expire_old_signals()
        acc = await asyncio.to_thread(self.bridge.get_account_status)
        if not acc.get("connected"):
            self.log_event("error", "No se detecta conexión con MetaTrader 5. Asegúrate de tener MT5 abierto.")
            return {"ok": False, "error": acc.get("error", "MT5 desconectado")}

        if self.running and self._check_kill_switch(acc):
            return {"ok": False, "error": self.kill_switch_reason}

        watchlist = list(self.config.get("watchlist", DEFAULT_WATCHLIST))
        # Actualizar calendario y noticias RSS (usa cache inteligente de 20-60 min, así no frena el escaneo)
        if self.config.get("use_news_shield", True):
            await self.news.refresh_watchlist_news(watchlist, force=False)

        open_positions = await asyncio.to_thread(self.bridge.get_open_positions)
        balance = float(acc["balance"])
        risk_pct = float(self.config.get("risk_pct", 1.0))
        profile_key = str(self.config.get("strategy_profile", "squeeze_brk20"))
        profile = STRATEGY_PROFILES.get(profile_key, STRATEGY_PROFILES["squeeze_brk20"])
        ltf_tf = profile["ltf"]
        htf_tf = profile["htf"]

        new_radar = []
        new_signals: list[LiveSignal] = []
        now_iso = datetime.now(timezone.utc).isoformat()
        news_by_sym = self.news.get_dashboard_summary(watchlist)["by_symbol"]

        for sym in watchlist:
            spec = await asyncio.to_thread(self.bridge.get_symbol_spec, sym)
            if spec is None:
                continue
            df_ltf = await asyncio.to_thread(self.bridge.fetch_candles, sym, ltf_tf, 320)
            df_htf = await asyncio.to_thread(self.bridge.fetch_candles, sym, htf_tf, 260)
            if df_ltf is None or df_htf is None:
                new_radar.append({"symbol": sym, "sector": "other", "status": "Descargando historial..."})
                continue

            radar_item, sig = analyze_symbol_snapshot(
                symbol=sym,
                df_ltf=df_ltf,
                df_htf=df_htf,
                spec=spec,
                balance=balance,
                risk_pct=risk_pct,
                profile_key=profile_key,
                created_at_iso=now_iso,
            )

            ns = news_by_sym.get(sym)
            radar_item["news_sentiment"] = ns["sentiment"] if ns else "—"
            radar_item["news_alert"] = bool(ns and ns.get("alert_negative"))

            if any(p["symbol"] == sym for p in open_positions):
                radar_item["status"] = "Operación abierta en MT5"
            new_radar.append(radar_item)

            if sig is not None:
                bar_key = (sig.symbol, sig.bar_time)
                if bar_key in self._processed_bars:
                    continue
                self._processed_bars.add(bar_key)

                # 1. Escudo de Noticias y Calendario Macro gratuito
                if self.config.get("use_news_shield", True):
                    news_ok, news_note = self.news.check_news_guard_for_signal(sig.symbol, sig.direction)
                    sig.news_note = news_note
                    if not news_ok:
                        sig.status = "rejected"
                        self.signal_history.insert(0, sig.to_dict())
                        self._save_signal_history()
                        self.log_event("warn", news_note)
                        continue

                # 2. Límite de correlación por sector
                can_open, block_reason = self._can_open_in_sector(sig.symbol, sig.sector, open_positions)
                if not can_open:
                    self.log_event("info", f"Señal en {sig.symbol} omitida: {block_reason}")
                    continue
                new_signals.append(sig)

        self.radar = new_radar
        self.last_scan_at = datetime.now().strftime("%H:%M:%S")

        for sig in sorted(new_signals, key=lambda x: x.score, reverse=True):
            # 3. Filtro opcional de IA (Gemini) con titulares en vivo incluidos
            if self.config.get("use_ai_filter") and self.config.get("gemini_api_key", "").strip():
                ns = news_by_sym.get(sig.symbol)
                headlines = [h["title"] for h in (ns.get("headlines", []) if ns else [])]
                ai_ok, ai_reason = await evaluate_signal_with_gemini(sig, self.config["gemini_api_key"], headlines)
                sig.ai_verdict = "APROBAR" if ai_ok else "RECHAZAR"
                sig.ai_reason = ai_reason
                if not ai_ok:
                    sig.status = "rejected"
                    self.signal_history.insert(0, sig.to_dict())
                    self._save_signal_history()
                    self.log_event("warn", f"Filtro IA descartó {sig.symbol}: {ai_reason}")
                    continue

            if self.running and self.config.get("mode") == "auto":
                current_pos = await asyncio.to_thread(self.bridge.get_open_positions)
                can_open, reason = self._can_open_in_sector(sig.symbol, sig.sector, current_pos)
                if not can_open:
                    self.log_event("info", f"Auto omitió {sig.symbol}: {reason}")
                    continue
                ok, ticket, msg = await asyncio.to_thread(self.bridge.execute_signal, sig)
                if ok:
                    sig.status = "executed"
                    sig.order_ticket = ticket
                    self.log_event("success", f"AUTO ejecutó {sig.direction} {sig.symbol} ({sig.lot_size} lotes) — {msg}")
                else:
                    sig.status = "failed"
                    sig.error_msg = msg
                    self.log_event("error", f"AUTO falló en {sig.symbol}: {msg}")
                self.signal_history.insert(0, sig.to_dict())
                self._save_signal_history()
            else:
                self.pending_signals[sig.id] = sig
                self.log_event(
                    "signal",
                    f"Nueva señal COPILOTO: {sig.direction} {sig.symbol} (confianza {sig.score}/10). Esperando aprobación.",
                )

        return {"ok": True, "scanned": len(new_radar), "new_signals": len(new_signals)}

    async def approve_signal(self, signal_id: str) -> dict:
        sig = self.pending_signals.get(signal_id)
        if sig is None:
            return {"ok": False, "error": "La señal ya no está pendiente o expiró."}

        open_pos = await asyncio.to_thread(self.bridge.get_open_positions)
        can_open, block_reason = self._can_open_in_sector(sig.symbol, sig.sector, open_pos)
        if not can_open:
            return {"ok": False, "error": block_reason}

        ok, ticket, msg = await asyncio.to_thread(self.bridge.execute_signal, sig)
        del self.pending_signals[signal_id]
        if ok:
            sig.status = "executed"
            sig.order_ticket = ticket
            self.log_event("success", f"Aprobaste {sig.direction} {sig.symbol} ({sig.lot_size} lotes) — {msg}")
        else:
            sig.status = "failed"
            sig.error_msg = msg
            self.log_event("error", f"Error ejecutando {sig.symbol}: {msg}")

        self.signal_history.insert(0, sig.to_dict())
        self._save_signal_history()
        return {"ok": ok, "ticket": ticket, "message": msg}

    def reject_signal(self, signal_id: str) -> dict:
        sig = self.pending_signals.pop(signal_id, None)
        if sig is None:
            return {"ok": False, "error": "Señal no encontrada."}
        sig.status = "rejected"
        self.signal_history.insert(0, sig.to_dict())
        self._save_signal_history()
        self.log_event("info", f"Rechazaste la señal en {sig.symbol} ({sig.direction}).")
        return {"ok": True}

    async def get_full_state(self) -> dict:
        acc = await asyncio.to_thread(self.bridge.get_account_status)
        open_pos = await asyncio.to_thread(self.bridge.get_open_positions) if acc.get("connected") else []
        history = await asyncio.to_thread(self.bridge.get_recent_history, 14) if acc.get("connected") else []
        watchlist = list(self.config.get("watchlist", DEFAULT_WATCHLIST))
        return {
            "account": acc,
            "bot": {
                "running": self.running,
                "mode": self.config.get("mode", "copilot"),
                "kill_switch_triggered": self.kill_switch_triggered,
                "kill_switch_reason": self.kill_switch_reason,
                "last_scan_at": self.last_scan_at,
            },
            "config": self.public_config(),
            "profiles": STRATEGY_PROFILES,
            "pending_signals": [s.to_dict() for s in self.pending_signals.values()],
            "open_positions": open_pos,
            "radar": self.radar,
            "news": self.news.get_dashboard_summary(watchlist),
            "trade_history": history,
            "signal_history": self.signal_history[:25],
            "activity_log": self.activity_log[:30],
        }
