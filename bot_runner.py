"""
Controlador principal del bot (Modo Copiloto / Modo Automático + Simulador Realista).
Integra:
  - Doble bróker transparente: MetaTrader 5 (Demo/Real) o PaperBroker (Simulación realista 24/7)
  - Motor multi-temporal (H1/H4 o M15/H1) + Detector Adaptativo de Régimen de Mercado
  - Persistencia SQLite (velas procesadas, señales, historial, posiciones gestionadas)
  - Gestión activa post-entrada: Breakeven automático (+1R), Trailing Stop monotónico y Max Hold
  - Escudo de Noticias multi-divisa (USD/EUR/JPY/GBP) + Inteligencia Multi-Fuente Anti-Fake-News/Estafas
  - Filtro opcional de IA (Gemini API) con política fail-safe
  - Kill Switch duro (cierra posiciones del bot) + Reportes Diarios "¿Qué hubiera pasado con dinero real?"
  - Notificaciones y Control Remoto por Telegram + Heartbeat para Watchdog 24/7
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
from typing import Optional

from ai_filter import DEFAULT_GEMINI_MODEL, evaluate_signal_with_gemini
from daily_reporter import generate_daily_report
from engine_strategy import (
    DEFAULT_WATCHLIST,
    M15_FAST_WATCHLIST,
    STRATEGY_PROFILES,
    LiveSignal,
    analyze_symbol_snapshot,
    prepare_mtf_features,
)
from market_intel import MarketIntelligenceEngine
from market_scanner import GlobalMarketScanner
from mt5_bridge import BOT_MAGIC, MT5Bridge
from news_engine import NewsEngine
from notifier import TelegramNotifier
from paper_broker import PaperBroker
from regime_detector import detect_market_regime
from state_store import StateStore
from trade_journal import (
    append_journal_markdown,
    build_entry_context,
    study_closed_trade,
    summarize_journal_patterns,
)

BASE_DIR = Path(__file__).parent
CONFIG_FILE = BASE_DIR / "config.json"
STATE_DB_FILE = BASE_DIR / "bot_state.db"
PAPER_DB_FILE = BASE_DIR / "paper_broker.db"
HEARTBEAT_FILE = BASE_DIR / "bot_heartbeat.json"
REPORTS_DIR = BASE_DIR / "reports"


DEFAULT_CONFIG = {
    "mode": "copilot",  # "copilot" | "auto"
    "simulation_mode": False,  # True = PaperBroker realista; False = MetaTrader 5
    "paper_initial_balance": 500.0,
    "strategy_profile": "squeeze_brk20",
    "watchlist": DEFAULT_WATCHLIST,
    "risk_pct": 1.0,
    "daily_max_loss_pct": 3.0,
    "max_consec_losses": 3,
    "max_open_trades": 3,
    "max_per_sector": 1,
    "scan_interval_sec": 30,
    "signal_expiry_min": 20,
    "max_slippage_sl_pct": 25.0,
    "enable_breakeven": False,
    "breakeven_trigger_r": 1.0,
    "enable_trailing": False,
    "trailing_start_r": 1.5,
    "trailing_distance_r": 0.8,
    "max_hold_hours": 0.0,
    "kill_switch_close_positions": True,
    "use_regime_filter": True,
    "use_news_shield": True,
    "use_market_intel": True,
    "auto_discover_symbols": True,
    "scanner_interval_min": 3,
    "scanner_max_promoted": 6,
    "scanner_max_spread_pct": 0.14,
    "use_ai_filter": False,
    "ai_fail_mode": "copilot",  # "copilot" | "reject" | "allow"
    "gemini_model": DEFAULT_GEMINI_MODEL,
    "gemini_api_key": "",
    "telegram_bot_token": "",
    "telegram_chat_id": "",
    "mt5_terminal_path": "",
    "auto_resume": False,
    "auto_start_sim": False,
}


class TradingBotRunner:
    def __init__(
        self,
        bridge: MT5Bridge,
        db_path: Optional[Path] = None,
        paper_db_path: Optional[Path] = None,
        reports_dir: Optional[Path] = None,
        config_path: Optional[Path] = None,
    ) -> None:
        self.bridge = bridge
        self.config_path = Path(config_path) if config_path else CONFIG_FILE
        self.config: dict = self._load_config()
        self.paper_broker = PaperBroker(
            paper_db_path or PAPER_DB_FILE,
            initial_balance=float(self.config.get("paper_initial_balance", 500.0)),
            market_bridge=self.bridge,
        )
        self.reports_dir = Path(reports_dir) if reports_dir else REPORTS_DIR
        self.news = NewsEngine(blackout_minutes=30)
        self.intel = MarketIntelligenceEngine()
        self.scanner = GlobalMarketScanner()
        self._last_sweep_dt: Optional[datetime] = None
        self.store = StateStore(db_path or STATE_DB_FILE)
        self.notifier = TelegramNotifier()
        self.running: bool = False
        self.kill_switch_triggered: bool = False
        self.kill_switch_reason: str = ""
        self.last_scan_at: Optional[str] = None
        self.last_report: Optional[dict] = self._load_latest_report()
        self._last_auto_report_date: Optional[str] = None
        self.radar: list[dict] = []
        self.pending_signals: dict[str, LiveSignal] = self._load_pending_signals()
        self._entry_snapshots: dict[str, dict] = {}
        self.signal_history: list[dict] = self.store.load_signal_history(100)
        self.activity_log: list[dict] = self.store.load_activity(80)
        self._task: Optional[asyncio.Task] = None

    @property
    def active_broker(self):
        return self.paper_broker if self.config.get("simulation_mode", False) else self.bridge

    def _load_config(self) -> dict:
        merged = dict(DEFAULT_CONFIG)
        if self.config_path.exists():
            try:
                saved = json.loads(self.config_path.read_text(encoding="utf-8"))
                merged.update(saved)
            except Exception:
                pass
        if os.environ.get("TRADING_BOT_SIMULATION", "").strip().lower() in ("1", "true", "yes"):
            merged["simulation_mode"] = True
            merged["auto_start_sim"] = True
        return merged

    def save_config(self) -> None:
        self.config_path.write_text(json.dumps(self.config, indent=2, ensure_ascii=False), encoding="utf-8")

    def _load_latest_report(self) -> Optional[dict]:
        if not self.reports_dir.exists():
            return None
        files = sorted(self.reports_dir.glob("report_*.json"), reverse=True)
        if not files:
            return None
        try:
            return json.loads(files[0].read_text(encoding="utf-8"))
        except Exception:
            return None

    def _load_pending_signals(self) -> dict[str, LiveSignal]:
        out: dict[str, LiveSignal] = {}
        for item in self.store.load_pending_signals():
            try:
                sig = LiveSignal(**item)
                out[sig.id] = sig
            except Exception:
                continue
        return out

    def _record_signal_history(self, sig: LiveSignal) -> None:
        d = sig.to_dict()
        self.signal_history.insert(0, d)
        self.signal_history = self.signal_history[:100]
        self.store.append_signal_history(d)

    def _write_heartbeat(self) -> None:
        try:
            payload = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "running": self.running,
                "mode": self.config.get("mode", "copilot"),
                "simulation_mode": bool(self.config.get("simulation_mode", False)),
                "last_scan_at": self.last_scan_at,
                "kill_switch": self.kill_switch_triggered,
            }
            HEARTBEAT_FILE.write_text(json.dumps(payload), encoding="utf-8")
        except Exception:
            pass

    async def _notify(self, text: str, dedupe_key: Optional[str] = None, force: bool = False) -> bool:
        return await self.notifier.send(
            self.config.get("telegram_bot_token"),
            self.config.get("telegram_chat_id"),
            text,
            dedupe_key=dedupe_key,
            force=force,
        )

    def log_event(self, level: str, message: str) -> None:
        now = datetime.now().strftime("%H:%M:%S")
        self.activity_log.insert(0, {"time": now, "level": level, "message": message})
        self.activity_log = self.activity_log[:80]
        self.store.append_activity(now, level, message)

    def update_config(self, updates: dict) -> dict:
        allowed_keys = set(DEFAULT_CONFIG.keys())
        for k, v in updates.items():
            if k not in allowed_keys:
                continue
            if k == "mode" and v not in ("copilot", "auto"):
                continue
            if k == "strategy_profile" and v not in STRATEGY_PROFILES:
                continue
            if k == "ai_fail_mode" and v not in ("copilot", "reject", "allow"):
                continue
            if k == "risk_pct":
                v = max(0.25, min(float(v), 3.0))
            if k == "daily_max_loss_pct":
                v = max(1.0, min(float(v), 10.0))
            if k == "max_open_trades":
                v = max(1, min(int(v), 5))
            if k == "max_per_sector":
                v = max(1, min(int(v), 2))
            if k == "max_slippage_sl_pct":
                v = max(5.0, min(float(v), 50.0))
            if k == "breakeven_trigger_r":
                v = max(0.5, min(float(v), 2.5))
            if k == "trailing_start_r":
                v = max(1.0, min(float(v), 4.0))
            if k == "trailing_distance_r":
                v = max(0.3, min(float(v), 2.0))
            if k == "max_hold_hours":
                v = max(0.0, min(float(v), 240.0))
            if k == "paper_initial_balance":
                v = max(25.0, min(float(v), 100000.0))
            if k == "scanner_max_promoted":
                v = max(1, min(int(v), 12))
            if k == "scanner_interval_min":
                v = max(1, min(int(v), 30))
            if k == "scanner_max_spread_pct":
                v = max(0.05, min(float(v), 0.50))
            self.config[k] = v
        self.save_config()
        sim_lbl = "SIMULACIÓN" if self.config.get("simulation_mode") else "MT5"
        self.log_event(
            "info",
            f"Configuración actualizada ({sim_lbl} | modo: {self.config['mode']} | perfil: {self.config['strategy_profile']}).",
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
        c["has_telegram"] = self.notifier.is_configured(
            c.get("telegram_bot_token"), c.get("telegram_chat_id")
        )
        c["telegram_bot_token"] = ""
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
        self._write_heartbeat()
        sim_lbl = "SIMULACIÓN" if self.config.get("simulation_mode") else "MT5"
        self.log_event("success", f"Bot iniciado ({sim_lbl}) en modo {'AUTOMÁTICO' if self.config['mode'] == 'auto' else 'COPILOTO'}.")
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._loop())

    def stop(self, reason: str = "Pausado por el usuario.", clear_auto_resume: bool = True) -> None:
        self.running = False
        if clear_auto_resume and self.config.get("auto_resume"):
            self.config["auto_resume"] = False
            self.save_config()
        self._write_heartbeat()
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
                self._record_signal_history(sig)
                self.store.delete_pending_signal(sid)
                del self.pending_signals[sid]
                self.log_event("info", f"Señal {sig.symbol} ({sig.direction}) expiró sin confirmación.")

    async def _check_kill_switch(self, acc: dict) -> bool:
        if not acc.get("connected"):
            return False
        bal = float(acc.get("balance", 0.0))
        today_pnl = float(acc.get("today_total_pnl", 0.0))
        consec = int(acc.get("today_consec_losses", 0))
        max_loss_pct = float(self.config.get("daily_max_loss_pct", 3.0))
        max_consec = int(self.config.get("max_consec_losses", 3))

        triggered_reason = None
        if bal > 0 and today_pnl < 0 and (abs(today_pnl) / bal * 100.0) >= max_loss_pct:
            triggered_reason = f"Límite de pérdida diaria alcanzado (${today_pnl:.2f} / -{max_loss_pct}%)."
        elif consec >= max_consec:
            triggered_reason = f"Freno de racha: {consec} pérdidas seguidas hoy."

        if not triggered_reason:
            return False

        self.kill_switch_triggered = True
        self.kill_switch_reason = triggered_reason
        self.stop(triggered_reason)

        closed_info = ""
        if self.config.get("kill_switch_close_positions", True):
            res = await asyncio.to_thread(self.active_broker.close_bot_positions)
            n_closed = len(res.get("closed", []))
            if n_closed > 0:
                closed_info = f" Se cerraron automáticamente {n_closed} posiciones del bot."
                self.log_event("warn", f"Kill Switch cerró {n_closed} posiciones abiertas del bot.")

        await self._notify(
            f"🛑 KILL SWITCH ACTIVADO\n{triggered_reason}{closed_info}",
            dedupe_key="kill_switch",
            force=True,
        )
        return True

    async def generate_daily_report_now(self, send_telegram: bool = True) -> dict:
        broker = self.active_broker
        acc = await asyncio.to_thread(broker.get_account_status)
        open_pos = await asyncio.to_thread(broker.get_open_positions) if acc.get("connected") else []
        history = await asyncio.to_thread(broker.get_recent_history, 90) if acc.get("connected") else []
        watchlist = list(self.config.get("watchlist", DEFAULT_WATCHLIST))
        mode_lbl = "SIMULACIÓN" if self.config.get("simulation_mode") else "MT5 DEMO/REAL"

        bt_path = self.reports_dir / "backtest_baseline.json"
        bt_summary = None
        if bt_path.exists():
            try:
                bt_summary = json.loads(bt_path.read_text(encoding="utf-8"))
            except Exception:
                bt_summary = None

        rep = generate_daily_report(
            self.reports_dir,
            acc,
            history,
            open_pos,
            mode_label=mode_lbl,
            radar=self.radar,
            signal_history=self.signal_history,
            news_summary=self.news.get_dashboard_summary(watchlist),
            intel_summary=self.intel.get_summary(watchlist),
            config=self.public_config(),
            backtest_summary=bt_summary,
        )
        try:
            from excel_tracker import build_excel_tracker

            xlsx_path = await asyncio.to_thread(
                build_excel_tracker,
                reports_dir=self.reports_dir,
                account=acc,
                open_positions=open_pos,
                history=history,
                radar=self.radar,
                signal_history=self.signal_history,
                config=self.public_config(),
                backtest_summary=bt_summary,
            )
            rep["excel_path"] = str(xlsx_path)
        except Exception as exc:
            self.log_event("warn", f"No se pudo actualizar el Excel tracker: {exc}")

        self.last_report = rep
        self.log_event("info", f"Reporte diario generado: {rep['date']} (Semáforo: {rep['readiness']['light']}).")
        if send_telegram:
            await self._notify(rep["telegram_summary"], dedupe_key=f"daily_rep_{rep['date']}", force=True)
        return rep

    async def manage_open_positions(self, open_positions: list[dict]) -> None:
        broker = self.active_broker
        bot_positions = [p for p in open_positions if int(p.get("magic", 0)) == BOT_MAGIC]
        self.store.prune_closed_positions({int(p["ticket"]) for p in bot_positions})

        enable_be = bool(self.config.get("enable_breakeven", True))
        be_trigger_r = float(self.config.get("breakeven_trigger_r", 1.0))
        enable_trail = bool(self.config.get("enable_trailing", True))
        trail_start_r = float(self.config.get("trailing_start_r", 1.5))
        trail_dist_r = float(self.config.get("trailing_distance_r", 0.8))
        trail_step_r = 0.2
        max_hold_hours = float(self.config.get("max_hold_hours", 0.0))

        now_utc = datetime.now(timezone.utc)

        for p in bot_positions:
            ticket = int(p["ticket"])
            symbol = str(p["symbol"])
            direction = str(p["direction"])
            entry = float(p["price_open"])
            current = float(p["price_current"])
            cur_sl = float(p["sl"])
            cur_tp = float(p["tp"])

            meta = self.store.get_managed_position(ticket)
            if meta is None:
                init_r = abs(entry - cur_sl) if cur_sl > 0 else 0.0
                if init_r <= 0:
                    continue
                self.store.upsert_managed_position(
                    ticket=ticket,
                    symbol=symbol,
                    direction=direction,
                    entry_price=entry,
                    initial_sl=cur_sl,
                    initial_tp=cur_tp,
                    initial_r=init_r,
                )
                meta = self.store.get_managed_position(ticket)
                if meta is None:
                    continue

            init_r = float(meta["initial_r"])
            if init_r <= 0:
                continue

            if max_hold_hours > 0 and meta.get("opened_at"):
                try:
                    opened_dt = datetime.fromisoformat(meta["opened_at"])
                    if (now_utc - opened_dt) >= timedelta(hours=max_hold_hours):
                        ok, msg = await asyncio.to_thread(broker.close_position, ticket)
                        self.log_event("info" if ok else "error", f"Cierre por tiempo ({max_hold_hours}h): {msg}")
                        if ok:
                            await self._notify(f"⏱️ Posición #{ticket} ({symbol}) cerrada por tiempo máximo ({max_hold_hours}h).")
                        continue
                except Exception:
                    pass

            profit_r = ((current - entry) / init_r) if direction == "BUY" else ((entry - current) / init_r)
            if profit_r <= 0:
                continue

            desired_sl: Optional[float] = None
            reason_tag = ""

            if enable_be and not meta["breakeven_done"] and profit_r >= be_trigger_r:
                buffer_dist = init_r * 0.08
                be_sl = (entry + buffer_dist) if direction == "BUY" else (entry - buffer_dist)
                is_tighter = (be_sl > cur_sl) if direction == "BUY" else (cur_sl == 0 or be_sl < cur_sl)
                if is_tighter:
                    desired_sl = be_sl
                    reason_tag = f"Breakeven (+{profit_r:.2f}R)"

            if enable_trail and profit_r >= trail_start_r:
                cand_sl = (current - trail_dist_r * init_r) if direction == "BUY" else (current + trail_dist_r * init_r)
                min_step = trail_step_r * init_r
                if direction == "BUY":
                    if cand_sl > entry and (cand_sl - cur_sl) >= min_step:
                        if desired_sl is None or cand_sl > desired_sl:
                            desired_sl = cand_sl
                            reason_tag = f"Trailing Stop (+{profit_r:.2f}R)"
                else:
                    if cand_sl < entry and (cur_sl == 0 or (cur_sl - cand_sl) >= min_step):
                        if desired_sl is None or cand_sl < desired_sl:
                            desired_sl = cand_sl
                            reason_tag = f"Trailing Stop (+{profit_r:.2f}R)"

            if desired_sl is not None:
                ok, msg = await asyncio.to_thread(broker.modify_position_sl_tp, ticket, desired_sl, cur_tp)
                if ok:
                    self.store.upsert_managed_position(
                        ticket=ticket,
                        symbol=symbol,
                        direction=direction,
                        entry_price=entry,
                        initial_sl=float(meta["initial_sl"]),
                        initial_tp=float(meta["initial_tp"]),
                        initial_r=init_r,
                        breakeven_done=bool(meta["breakeven_done"] or "Breakeven" in reason_tag),
                        trailing_sl=desired_sl,
                    )
                    self.log_event("success", f"{reason_tag} aplicado: {msg}")
                    await self._notify(f"🛡️ {reason_tag} en {symbol} (#{ticket}): {msg}", dedupe_key=f"sl_{ticket}")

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

    def effective_watchlist(self) -> list[str]:
        base = list(self.config.get("watchlist", DEFAULT_WATCHLIST))
        if not self.config.get("auto_discover_symbols", True):
            return base
        seen = set(base)
        merged = list(base)
        for sym in self.scanner.promoted_symbols:
            if sym not in seen:
                merged.append(sym)
                seen.add(sym)
        return merged

    async def sweep_universe_now(self, force: bool = True) -> dict:
        now_utc = datetime.now(timezone.utc)
        interval_min = int(self.config.get("scanner_interval_min", 3))
        if not force and self._last_sweep_dt and (now_utc - self._last_sweep_dt) < timedelta(minutes=interval_min):
            return self.scanner.get_summary()

        profile_key = str(self.config.get("strategy_profile", "squeeze_brk20"))
        ltf_tf = STRATEGY_PROFILES.get(profile_key, STRATEGY_PROFILES["squeeze_brk20"])["ltf"]
        base_wl = list(self.config.get("watchlist", DEFAULT_WATCHLIST))
        summary = await asyncio.to_thread(
            self.scanner.sweep_universe,
            self.active_broker,
            base_wl,
            ltf_tf,
            int(self.config.get("scanner_max_promoted", 6)),
            float(self.config.get("scanner_max_spread_pct", 0.14)),
        )
        self._last_sweep_dt = now_utc
        promoted = summary.get("promoted_symbols", [])
        self.log_event(
            "info",
            f"Radar 1 barrió {summary['total_universe']} activos del bróker: "
            f"{len(promoted)} promovidos a análisis profundo ({', '.join(promoted) if promoted else 'ninguno extra'}), "
            f"{summary['rejected_spread']} vetados por spread alto.",
        )
        return summary

    async def refresh_news_now(self, force: bool = True) -> dict:
        watchlist = self.effective_watchlist()
        await self.news.refresh_watchlist_news(watchlist, force=force)
        summary = self.news.get_dashboard_summary(watchlist)
        self.log_event(
            "info",
            f"Noticias y calendario actualizados ({len(summary['headlines_feed'])} titulares, {len(summary['macro']['upcoming_high_impact'])} eventos macro).",
        )
        return summary

    async def refresh_intel_now(self, force: bool = True) -> dict:
        watchlist = self.effective_watchlist()
        summary = await self.intel.refresh(watchlist, force=force)
        c = summary["counts"]
        self.log_event(
            "info",
            f"Inteligencia multi-fuente actualizada ({c['verified']} verificadas, {c['rumors']} rumores sociales, {c['scam_filtered']} estafas/spam bloqueados).",
        )
        return summary

    async def sync_trade_journal(self, days: int = 14) -> dict:
        """
        Revisa todas las operaciones cerradas recientes (positivas y negativas) y estudia
        automáticamente cualquier operación que aún no tenga análisis forense en el diario.
        """
        brokers_to_check = [self.active_broker]
        if self.config.get("simulation_mode", False) and self.bridge is not self.active_broker:
            brokers_to_check.append(self.bridge)

        studied_ids = self.store.get_studied_position_ids()

        profile_key = str(self.config.get("strategy_profile", "squeeze_brk20"))
        profile = STRATEGY_PROFILES.get(profile_key, STRATEGY_PROFILES["squeeze_brk20"])
        ltf_tf = profile["ltf"]
        htf_tf = profile["htf"]
        base_wl = list(self.config.get("watchlist", DEFAULT_WATCHLIST))

        # Mapa auxiliar de historial de señales por ticket para reconstruir contexto histórico
        sig_by_ticket: dict[int, dict] = {}
        for s in self.store.load_signal_history(300):
            tk = s.get("order_ticket")
            if tk:
                sig_by_ticket[int(tk)] = s

        newly_studied: list[dict] = []
        for broker in brokers_to_check:
            try:
                history = await asyncio.to_thread(broker.get_recent_history, days)
            except Exception:
                history = []
            if not isinstance(history, list):
                continue
            for tr in history:
                pos_id = int(tr.get("position_id") or tr.get("ticket") or 0)
                if pos_id <= 0 or pos_id in studied_ids:
                    continue

                entry_ctx = self.store.get_trade_journal_entry(pos_id)
                if not entry_ctx:
                    entry_ctx = sig_by_ticket.get(pos_id)

                try:
                    study = await asyncio.to_thread(
                        study_closed_trade,
                        tr,
                        entry_ctx,
                        broker,
                        ltf_tf,
                        htf_tf,
                        base_wl,
                    )
                except Exception as exc:
                    self.log_event("warn", f"No se pudo estudiar la operación #{pos_id} ({tr.get('symbol')}): {exc}")
                    continue

                self.store.upsert_trade_journal(
                    position_id=pos_id,
                    symbol=study["symbol"],
                    direction=study["direction"],
                    status="studied",
                    payload=study,
                    outcome=study["outcome"],
                    pnl_usd=study["pnl_usd"],
                    opened_at=study.get("opened_at"),
                    closed_at=study.get("closed_at"),
                )
                try:
                    await asyncio.to_thread(append_journal_markdown, self.reports_dir, study)
                except Exception:
                    pass

                studied_ids.add(pos_id)
                newly_studied.append(study)
                icon = "✅" if study["outcome"] == "WIN" else ("❌" if study["outcome"] == "LOSS" else "➖")
                lvl = "success" if study["outcome"] == "WIN" else ("warn" if study["outcome"] == "LOSS" else "info")
                self.log_event(
                    lvl,
                    f"Estudio automático #{pos_id} {study['symbol']} ({study['pnl_usd']:+.2f}$): {study['lesson_es']}",
                )
                await self._notify(
                    f"{icon} ESTUDIO POST-OPERACIÓN #{pos_id} ({study['direction']} {study['symbol']} · ${study['pnl_usd']:+.2f})\n"
                    f"• Qué pasó: {study['what_happened_es']}\n"
                    f"• Lección: {study['lesson_es']}",
                    dedupe_key=f"study_{pos_id}",
                )

        entries = self.store.load_trade_journal(limit=40, only_studied=True)
        return {
            "newly_studied": len(newly_studied),
            "entries": entries,
            "summary": summarize_journal_patterns(entries),
        }

    async def scan_once(self) -> dict:
        self._expire_old_signals()
        self._write_heartbeat()
        broker = self.active_broker
        acc = await asyncio.to_thread(broker.get_account_status)
        if not acc.get("connected"):
            self.log_event("error", "No se detecta conexión con MetaTrader 5. Activa Modo Simulación o abre MT5.")
            return {"ok": False, "error": acc.get("error", "MT5 desconectado")}

        if self.running and await self._check_kill_switch(acc):
            return {"ok": False, "error": self.kill_switch_reason}

        # Generar reporte diario automático a partir de las 22:00 UTC (una vez al día)
        now_utc = datetime.now(timezone.utc)
        today_str = now_utc.strftime("%Y-%m-%d")
        if self.running and now_utc.hour >= 22 and self._last_auto_report_date != today_str:
            self._last_auto_report_date = today_str
            try:
                await self.generate_daily_report_now(send_telegram=True)
            except Exception:
                pass

        # Radar 1 (Escáner General): detecta activos en movimiento y los promueve al Radar 2
        if self.config.get("auto_discover_symbols", True):
            try:
                await self.sweep_universe_now(force=False)
            except Exception as exc:
                self.log_event("warn", f"Radar 1 no pudo completar barrido general: {exc}")

        watchlist = self.effective_watchlist()
        promoted_set = set(self.scanner.promoted_symbols)
        if self.config.get("use_news_shield", True):
            await self.news.refresh_watchlist_news(watchlist, force=False)
        if self.config.get("use_market_intel", True):
            await self.intel.refresh(watchlist, force=False)

        open_positions = await asyncio.to_thread(broker.get_open_positions)
        if self.running and open_positions:
            await self.manage_open_positions(open_positions)
            open_positions = await asyncio.to_thread(broker.get_open_positions)

        # Estudiar automáticamente cualquier operación recién cerrada (positiva o negativa)
        try:
            await self.sync_trade_journal(days=14)
        except Exception as exc:
            self.log_event("warn", f"Error sincronizando diario de aprendizaje: {exc}")

        balance = float(acc["balance"])
        base_risk_pct = float(self.config.get("risk_pct", 1.0))
        use_regime = bool(self.config.get("use_regime_filter", True))
        profile_key = str(self.config.get("strategy_profile", "squeeze_brk20"))
        profile = STRATEGY_PROFILES.get(profile_key, STRATEGY_PROFILES["squeeze_brk20"])
        ltf_tf = profile["ltf"]
        htf_tf = profile["htf"]
        tf_pair = f"{ltf_tf}/{htf_tf}"

        new_radar = []
        new_signals: list[LiveSignal] = []
        now_iso = now_utc.isoformat()
        news_by_sym = self.news.get_dashboard_summary(watchlist)["by_symbol"]

        for sym in watchlist:
            spec = await asyncio.to_thread(broker.get_symbol_spec, sym)
            if spec is None:
                continue
            df_ltf = await asyncio.to_thread(broker.fetch_candles, sym, ltf_tf, 320)
            df_htf = await asyncio.to_thread(broker.fetch_candles, sym, htf_tf, 260)
            if df_ltf is None or df_htf is None:
                new_radar.append({"symbol": sym, "sector": "other", "status": "Descargando historial..."})
                continue

            # Evaluación de régimen de mercado
            eff_risk = base_risk_pct
            regime_info = None
            feat = None
            if len(df_ltf) >= 210:
                feat = prepare_mtf_features(df_ltf, df_htf)
                if use_regime:
                    regime_info = detect_market_regime(feat)
                    eff_risk = round(base_risk_pct * regime_info.risk_multiplier, 3)

            radar_item, sig = analyze_symbol_snapshot(
                symbol=sym,
                df_ltf=df_ltf,
                df_htf=df_htf,
                spec=spec,
                balance=balance,
                risk_pct=max(eff_risk, 0.25) if eff_risk > 0 else base_risk_pct,
                profile_key=profile_key,
                created_at_iso=now_iso,
            )

            if regime_info is not None:
                radar_item["regime"] = regime_info.regime
                radar_item["regime_label"] = regime_info.label_es
                radar_item["regime_risk_mult"] = regime_info.risk_multiplier
                if regime_info.risk_multiplier <= 0.0 and sig is not None:
                    radar_item["status"] = f"Bloqueado por régimen: {regime_info.label_es}"
                    sig = None
                elif not regime_info.allow_trend_setups and sig is not None and "Squeeze" not in sig.setup_name:
                    radar_item["status"] = f"Régimen lateral: setup tendencial omitido"
                    sig = None

            ns = news_by_sym.get(sym)
            intel_sym = self.intel.get_symbol_intel(sym)
            radar_item["news_sentiment"] = ns["sentiment"] if ns else "—"
            radar_item["news_alert"] = bool(ns and (ns.get("alert_negative") or ns.get("alert_positive")))
            radar_item["intel_verified"] = intel_sym["verified_count"]
            radar_item["intel_rumors"] = intel_sym["rumor_count"]
            radar_item["auto_discovered"] = sym in promoted_set

            if any(p["symbol"] == sym for p in open_positions):
                radar_item["status"] = "Operación abierta"
            new_radar.append(radar_item)

            if sig is not None:
                if self.store.is_bar_processed(sig.symbol, sig.bar_time):
                    continue
                self.store.mark_bar_processed(sig.symbol, sig.bar_time)

                # 1. Escudo de Noticias y Calendario Macro
                if self.config.get("use_news_shield", True):
                    news_ok, news_note = self.news.check_news_guard_for_signal(sig.symbol, sig.direction)
                    sig.news_note = news_note
                    if not news_ok:
                        sig.status = "rejected"
                        self._record_signal_history(sig)
                        self.log_event("warn", news_note)
                        continue

                # 2. Escudo de Inteligencia Multi-Fuente Verificada (nunca bloquea por rumores aislados)
                if self.config.get("use_market_intel", True):
                    intel_ok, intel_note = self.intel.check_intel_guard(sig.symbol, sig.direction)
                    if not intel_ok:
                        sig.status = "rejected"
                        sig.news_note = intel_note
                        self._record_signal_history(sig)
                        self.log_event("warn", intel_note)
                        continue

                # 3. Límite de correlación por sector
                can_open, block_reason = self._can_open_in_sector(sig.symbol, sig.sector, open_positions)
                if not can_open:
                    self.log_event("info", f"Señal en {sig.symbol} omitida: {block_reason}")
                    continue
                self._entry_snapshots[sig.id] = build_entry_context(
                    sig, feat=feat, regime_info=regime_info, auto_discovered=(sig.symbol in promoted_set)
                )
                new_signals.append(sig)

        self.radar = new_radar
        self.last_scan_at = datetime.now().strftime("%H:%M:%S")
        self._write_heartbeat()

        max_slip = float(self.config.get("max_slippage_sl_pct", 25.0))
        ai_fail_mode = str(self.config.get("ai_fail_mode", "copilot"))
        gemini_model = str(self.config.get("gemini_model", DEFAULT_GEMINI_MODEL))

        for sig in sorted(new_signals, key=lambda x: x.score, reverse=True):
            force_copilot = False

            if self.config.get("use_ai_filter") and self.config.get("gemini_api_key", "").strip():
                ns = news_by_sym.get(sig.symbol)
                headlines = [h["title"] for h in (ns.get("headlines", []) if ns else [])]
                intel_items = self.intel.get_symbol_intel(sig.symbol).get("verified_items", [])
                headlines += [f"[Verificado:{x['source']}] {x['title']}" for x in intel_items[:3]]

                verdict, ai_reason = await evaluate_signal_with_gemini(
                    sig,
                    self.config["gemini_api_key"],
                    recent_headlines=headlines,
                    tf_pair=tf_pair,
                    model=gemini_model,
                )
                sig.ai_verdict = verdict
                sig.ai_reason = ai_reason

                if verdict == "REJECT":
                    sig.status = "rejected"
                    self._record_signal_history(sig)
                    self.log_event("warn", f"Filtro IA descartó {sig.symbol}: {ai_reason}")
                    continue
                if verdict == "ERROR":
                    if ai_fail_mode == "reject":
                        sig.status = "rejected"
                        self._record_signal_history(sig)
                        self.log_event("warn", f"IA no disponible (modo reject) — descartada {sig.symbol}: {ai_reason}")
                        continue
                    if ai_fail_mode == "copilot":
                        force_copilot = True
                        self.log_event("warn", f"IA no disponible — {sig.symbol} enviada a Copiloto para revisión humana.")

            if self.running and self.config.get("mode") == "auto" and not force_copilot:
                current_pos = await asyncio.to_thread(broker.get_open_positions)
                can_open, reason = self._can_open_in_sector(sig.symbol, sig.sector, current_pos)
                if not can_open:
                    self.log_event("info", f"Auto omitió {sig.symbol}: {reason}")
                    continue
                ok, ticket, msg = await asyncio.to_thread(broker.execute_signal, sig, max_slip)
                if ok:
                    sig.status = "executed"
                    sig.order_ticket = ticket
                    if ticket:
                        self.store.upsert_managed_position(
                            ticket=ticket,
                            symbol=sig.symbol,
                            direction=sig.direction,
                            entry_price=sig.entry_price,
                            initial_sl=sig.stop_loss,
                            initial_tp=sig.take_profit,
                            initial_r=abs(sig.entry_price - sig.stop_loss),
                        )
                        snap = self._entry_snapshots.pop(sig.id, None) or build_entry_context(sig)
                        snap["position_id"] = ticket
                        self.store.upsert_trade_journal(
                            position_id=ticket,
                            symbol=sig.symbol,
                            direction=sig.direction,
                            status="open",
                            payload=snap,
                        )
                    self.log_event("success", f"AUTO ejecutó {sig.direction} {sig.symbol} ({sig.lot_size} lotes) — {msg}")
                    await self._notify(
                        f"🤖 AUTO ejecutó {sig.direction} {sig.symbol}\n"
                        f"Lotes: {sig.lot_size} | Riesgo: ${sig.estimated_risk_usd} | Objetivo: ${sig.estimated_reward_usd}\n"
                        f"SL: {sig.stop_loss} | TP: {sig.take_profit}\n{msg}"
                    )
                else:
                    sig.status = "failed"
                    sig.error_msg = msg
                    self.log_event("error", f"AUTO falló en {sig.symbol}: {msg}")
                    await self._notify(f"⚠️ AUTO falló en {sig.symbol}: {msg}")
                self._record_signal_history(sig)
            else:
                self.pending_signals[sig.id] = sig
                self.store.save_pending_signal(sig.id, sig.to_dict())
                self.log_event(
                    "signal",
                    f"Nueva señal COPILOTO: {sig.direction} {sig.symbol} (confianza {sig.score}/10). Esperando aprobación.",
                )
                await self._notify(
                    f"🔔 Señal COPILOTO [{sig.id}]: {sig.direction} {sig.symbol} ({sig.score}/10)\n"
                    f"{sig.summary_es}\nResponde /aprobar {sig.id} o /rechazar {sig.id}"
                )

        return {"ok": True, "scanned": len(new_radar), "new_signals": len(new_signals)}

    async def approve_signal(self, signal_id: str) -> dict:
        sig = self.pending_signals.get(signal_id)
        if sig is None:
            return {"ok": False, "error": "La señal ya no está pendiente o expiró."}

        broker = self.active_broker
        open_pos = await asyncio.to_thread(broker.get_open_positions)
        can_open, block_reason = self._can_open_in_sector(sig.symbol, sig.sector, open_pos)
        if not can_open:
            return {"ok": False, "error": block_reason}

        max_slip = float(self.config.get("max_slippage_sl_pct", 25.0))
        ok, ticket, msg = await asyncio.to_thread(broker.execute_signal, sig, max_slip)
        del self.pending_signals[signal_id]
        self.store.delete_pending_signal(signal_id)
        if ok:
            sig.status = "executed"
            sig.order_ticket = ticket
            if ticket:
                self.store.upsert_managed_position(
                    ticket=ticket,
                    symbol=sig.symbol,
                    direction=sig.direction,
                    entry_price=sig.entry_price,
                    initial_sl=sig.stop_loss,
                    initial_tp=sig.take_profit,
                    initial_r=abs(sig.entry_price - sig.stop_loss),
                )
                snap = self._entry_snapshots.pop(sig.id, None) or build_entry_context(sig)
                snap["position_id"] = ticket
                self.store.upsert_trade_journal(
                    position_id=ticket,
                    symbol=sig.symbol,
                    direction=sig.direction,
                    status="open",
                    payload=snap,
                )
            self.log_event("success", f"Aprobaste {sig.direction} {sig.symbol} ({sig.lot_size} lotes) — {msg}")
        else:
            sig.status = "failed"
            sig.error_msg = msg
            self.log_event("error", f"Error ejecutando {sig.symbol}: {msg}")

        self._record_signal_history(sig)
        return {"ok": ok, "ticket": ticket, "message": msg}

    def reject_signal(self, signal_id: str) -> dict:
        sig = self.pending_signals.pop(signal_id, None)
        if sig is None:
            return {"ok": False, "error": "Señal no encontrada."}
        self.store.delete_pending_signal(signal_id)
        sig.status = "rejected"
        self._record_signal_history(sig)
        self.log_event("info", f"Rechazaste la señal en {sig.symbol} ({sig.direction}).")
        return {"ok": True}

    async def get_full_state(self) -> dict:
        broker = self.active_broker
        acc = await asyncio.to_thread(broker.get_account_status)
        open_pos = await asyncio.to_thread(broker.get_open_positions) if acc.get("connected") else []
        history = await asyncio.to_thread(broker.get_recent_history, 14) if acc.get("connected") else []
        watchlist = self.effective_watchlist()
        journal_entries = self.store.load_trade_journal(limit=30, only_studied=True)
        return {
            "account": acc,
            "bot": {
                "running": self.running,
                "mode": self.config.get("mode", "copilot"),
                "simulation_mode": bool(self.config.get("simulation_mode", False)),
                "kill_switch_triggered": self.kill_switch_triggered,
                "kill_switch_reason": self.kill_switch_reason,
                "last_scan_at": self.last_scan_at,
            },
            "config": self.public_config(),
            "profiles": STRATEGY_PROFILES,
            "pending_signals": [s.to_dict() for s in self.pending_signals.values()],
            "open_positions": open_pos,
            "scanner": self.scanner.get_summary(),
            "radar": self.radar,
            "news": self.news.get_dashboard_summary(watchlist),
            "intel": self.intel.get_summary(watchlist),
            "latest_report": self.last_report,
            "trade_journal": {
                "entries": journal_entries,
                "summary": summarize_journal_patterns(journal_entries),
            },
            "trade_history": history,
            "signal_history": self.signal_history[:25],
            "activity_log": self.activity_log[:30],
        }
