"""
Pruebas adicionales de integración y regresión (validan merge + correcciones de auditoría):
  - Generación real de Excel 5 hojas con openpyxl (excel_tracker.py)
  - Guardia de slippage y saldo insuficiente en PaperBroker
  - Variable TRADING_BOT_SIMULATION=1 para INICIAR_SIMULACION.bat
  - Persistencia de auto_resume ante recargas vs pausa manual
  - Protección de MT5Bridge.fetch_candles cuando mt5 es None
"""
from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import openpyxl

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bot_runner import TradingBotRunner
from daily_reporter import generate_daily_report
from engine_strategy import LiveSignal
from excel_tracker import build_excel_tracker
import mt5_bridge
from paper_broker import PaperBroker


def _sig(**overrides) -> LiveSignal:
    base = dict(
        id="t_fix_01",
        symbol="BTCUSD",
        sector="crypto",
        direction="BUY",
        setup_name="Pullback + VWAP M15",
        score=8.7,
        confidence_label="MUY ALTA",
        entry_price=50000.0,
        stop_loss=49500.0,
        take_profit=50750.0,
        lot_size=0.01,
        estimated_risk_usd=5.0,
        estimated_reward_usd=7.5,
        rr_ratio=1.5,
        spread_pct=0.02,
        spread_to_sl_pct=2.0,
        rsi=54.0,
        adx_h4=27.0,
        rvol=1.35,
        reasons_es=["Tendencia alcista confirmada"],
        summary_es="Señal de prueba",
        bar_time="2026-12-29 10:00:00",
        created_at=datetime.now(timezone.utc).isoformat(),
    )
    base.update(overrides)
    return LiveSignal(**base)


class TestAuditFixesAndIntegration(unittest.TestCase):
    def test_excel_tracker_generates_five_sheets(self):
        with tempfile.TemporaryDirectory() as tmp:
            rep_dir = Path(tmp) / "reports"
            acc = {
                "balance": 512.50,
                "equity": 512.50,
                "initial_balance": 500.0,
                "today_total_pnl": 12.50,
                "connected": True,
                "is_paper": True,
            }
            history = [
                {
                    "ticket": 1,
                    "symbol": "BTCUSD",
                    "sector": "crypto",
                    "direction": "BUY",
                    "volume": 0.01,
                    "price_open": 49000.0,
                    "price": 50250.0,
                    "profit": 12.50,
                    "gross_pnl": 12.57,
                    "commission_usd": 0.07,
                    "close_reason": "TP",
                    "comment": "PAPER:M15",
                    "time": "2026-12-29 09:00 UTC",
                }
            ]
            generate_daily_report(rep_dir, acc, history, [], mode_label="SIMULACIÓN")
            xlsx = build_excel_tracker(
                reports_dir=rep_dir,
                account=acc,
                open_positions=[],
                history=history,
                radar=[{"symbol": "BTCUSD", "sector": "crypto", "price": 50250.0, "trend_h4": "Alcista", "rsi_h1": 55.0, "status": "Vigilando"}],
                signal_history=[_sig().to_dict()],
                config={"mode": "auto", "strategy_profile": "m15_pullback_vwap", "risk_pct": 1.0},
            )
            self.assertTrue(xlsx.exists())
            wb = openpyxl.load_workbook(xlsx)
            self.assertEqual(len(wb.sheetnames), 5)

    def test_paper_broker_slippage_and_low_balance_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            pb = PaperBroker(Path(tmp) / "paper.db", initial_balance=500.0, slippage_bps=0.0)
            # SL dist = 500; ask = 50200 => drift +200 = 40% > 25% -> debe cancelar
            pb._price_cache["BTCUSD"] = (50195.0, 50200.0)
            ok, ticket, msg = pb.execute_signal(_sig(), max_slippage_sl_pct=25.0)
            self.assertFalse(ok)
            self.assertIsNone(ticket)
            self.assertIn("slippage", msg.lower())

            # Saldo insuficiente (<= $5) -> debe rechazar
            pb2 = PaperBroker(Path(tmp) / "paper_low.db", initial_balance=3.0, slippage_bps=0.0)
            pb2._price_cache["BTCUSD"] = (49995.0, 50000.0)
            ok2, _, msg2 = pb2.execute_signal(_sig())
            self.assertFalse(ok2)
            self.assertIn("insuficiente", msg2.lower())

    def test_simulation_env_var_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            bridge = MagicMock()
            with patch.dict(os.environ, {"TRADING_BOT_SIMULATION": "1"}):
                runner = TradingBotRunner(
                    bridge,
                    db_path=Path(tmp) / "state.db",
                    paper_db_path=Path(tmp) / "paper.db",
                    config_path=Path(tmp) / "config.json",
                )
            self.assertTrue(runner.config["simulation_mode"])
            self.assertTrue(runner.config["auto_start_sim"])
            self.assertIs(runner.active_broker, runner.paper_broker)

    def test_auto_resume_persists_across_reload_but_clears_on_manual_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            bridge = MagicMock()
            cfg_p = Path(tmp) / "config.json"
            runner = TradingBotRunner(bridge, db_path=Path(tmp) / "state.db", config_path=cfg_p)
            runner.config["auto_resume"] = True
            runner.save_config()

            # Reinicio de servidor: clear_auto_resume=False debe mantener auto_resume=True
            runner.stop("Recarga de servidor", clear_auto_resume=False)
            self.assertTrue(runner.config["auto_resume"])

            # Pausa manual: debe limpiar auto_resume=False
            runner.stop("Pausado por usuario", clear_auto_resume=True)
            self.assertFalse(runner.config["auto_resume"])

    def test_mt5_fetch_candles_safe_when_mt5_missing(self):
        bridge = mt5_bridge.MT5Bridge()
        with patch.object(mt5_bridge, "mt5", None):
            self.assertIsNone(bridge.fetch_candles("BTCUSD", "M15", 100))


if __name__ == "__main__":
    unittest.main()
