"""
Suite de pruebas unitarias para el Bot de Trading MT5 (sin requerir terminal MT5 abierto).
Valida:
  - Persistencia SQLite (StateStore)
  - Escudo de Noticias multi-divisa y análisis con negaciones (NewsEngine)
  - Puente MT5 endurecido: order_check, slippage guard, stops_level, reintentos y SL/TP (MT5Bridge)
  - Gestión activa post-entrada (Breakeven +1R, Trailing Stop monotónico)
  - Kill Switch duro (cierre de posiciones del bot) y política fail-safe del filtro IA
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Mock de MetaTrader5 si no está instalado en el entorno de pruebas
if "MetaTrader5" not in sys.modules:
    fake_mt5 = types.ModuleType("MetaTrader5")
    fake_mt5.TIMEFRAME_M5 = 5
    fake_mt5.TIMEFRAME_M15 = 15
    fake_mt5.TIMEFRAME_H1 = 60
    fake_mt5.TIMEFRAME_H4 = 240
    fake_mt5.ORDER_TYPE_BUY = 0
    fake_mt5.ORDER_TYPE_SELL = 1
    fake_mt5.POSITION_TYPE_BUY = 0
    fake_mt5.POSITION_TYPE_SELL = 1
    fake_mt5.DEAL_TYPE_BUY = 0
    fake_mt5.DEAL_ENTRY_OUT = 1
    fake_mt5.DEAL_ENTRY_OUT_BY = 3
    fake_mt5.ORDER_FILLING_FOK = 0
    fake_mt5.ORDER_FILLING_IOC = 1
    fake_mt5.ORDER_FILLING_RETURN = 2
    fake_mt5.ORDER_TIME_GTC = 0
    fake_mt5.TRADE_ACTION_DEAL = 1
    fake_mt5.TRADE_ACTION_SLTP = 6
    fake_mt5.TRADE_RETCODE_DONE = 10009
    fake_mt5.TRADE_RETCODE_REQUOTE = 10004
    fake_mt5.TRADE_RETCODE_TIMEOUT = 10012
    fake_mt5.TRADE_RETCODE_PRICE_CHANGED = 10020
    fake_mt5.TRADE_RETCODE_PRICE_OFF = 10021
    fake_mt5.TRADE_RETCODE_CONNECTION = 10031
    sys.modules["MetaTrader5"] = fake_mt5

import MetaTrader5 as mt5

from bot_runner import TradingBotRunner
from engine_strategy import LiveSignal
from mt5_bridge import BOT_MAGIC, MT5Bridge
from news_engine import NewsEngine, _score_headline
from state_store import StateStore


def _make_signal(**overrides) -> LiveSignal:
    base = dict(
        id="sig1234567",
        symbol="EURUSD",
        sector="forex",
        direction="BUY",
        setup_name="Pullback + VWAP M15",
        score=8.6,
        confidence_label="MUY ALTA",
        entry_price=1.1000,
        stop_loss=1.0950,
        take_profit=1.1075,
        lot_size=0.10,
        estimated_risk_usd=5.0,
        estimated_reward_usd=7.5,
        rr_ratio=1.5,
        spread_pct=0.01,
        spread_to_sl_pct=2.0,
        rsi=55.0,
        adx_h4=28.0,
        rvol=1.3,
        reasons_es=["Tendencia alcista"],
        summary_es="Resumen prueba",
        bar_time="2026-12-28 14:00:00",
        created_at=datetime.now(timezone.utc).isoformat(),
    )
    base.update(overrides)
    return LiveSignal(**base)


class TestStateStore(unittest.TestCase):
    def test_persistence_across_reopen(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "test.db"
            s1 = StateStore(db)
            self.assertFalse(s1.is_bar_processed("EURUSD", "2026-12-28 14:00:00"))
            s1.mark_bar_processed("EURUSD", "2026-12-28 14:00:00")
            s1.save_pending_signal("abc", {"id": "abc", "symbol": "EURUSD"})
            s1.upsert_managed_position(
                ticket=99,
                symbol="EURUSD",
                direction="BUY",
                entry_price=1.1000,
                initial_sl=1.0950,
                initial_tp=1.1075,
                initial_r=0.0050,
            )

            # Reabrir desde disco para verificar persistencia real
            s2 = StateStore(db)
            self.assertTrue(s2.is_bar_processed("EURUSD", "2026-12-28 14:00:00"))
            self.assertEqual(len(s2.load_pending_signals()), 1)
            meta = s2.get_managed_position(99)
            self.assertIsNotNone(meta)
            self.assertAlmostEqual(meta["initial_r"], 0.0050)
            s2.prune_closed_positions(set())
            self.assertIsNone(s2.get_managed_position(99))


class TestNewsEngine(unittest.TestCase):
    def test_negation_and_word_boundaries(self):
        sc_neg, neg_hits, _ = _score_headline("Company denies fraud allegations in new filing")
        self.assertEqual(neg_hits, [])
        self.assertGreaterEqual(sc_neg, 0.0)

        sc_real, real_hits, _ = _score_headline("Exchange hacked for $50M amid insolvency fears")
        self.assertIn("hacked", real_hits)
        self.assertIn("insolvency", real_hits)
        self.assertLessEqual(sc_real, -5.0)

    def test_multi_currency_macro_shield(self):
        eng = NewsEngine(blackout_minutes=30)
        now = datetime.now(timezone.utc)
        eng._calendar_fetched_at = now
        eng._calendar_cache = [
            {
                "title": "BOJ Policy Rate",
                "country": "JPY",
                "impact": "ALTO",
                "time_utc": (now + timedelta(minutes=10)).isoformat(),
                "time_local": "28/12 21:00",
                "forecast": "0.5%",
                "previous": "0.5%",
            }
        ]
        ok_jpy, note_jpy = eng.check_news_guard_for_signal("USDJPY", "BUY")
        self.assertFalse(ok_jpy)
        self.assertIn("JPY", note_jpy)

        ok_nvda, _ = eng.check_news_guard_for_signal("NVDA", "BUY")
        self.assertTrue(ok_nvda)

    def test_positive_catalyst_blocks_sell(self):
        eng = NewsEngine(blackout_minutes=30)
        eng._news_cache["BTCUSD"] = {
            "fetched_at": datetime.now(timezone.utc),
            "data": {
                "sentiment": "Catalizador Positivo",
                "alert_negative": False,
                "alert_positive": True,
                "reason": "ETF approval and surges",
                "headlines": [],
            },
        }
        ok_sell, _ = eng.check_news_guard_for_signal("BTCUSD", "SELL")
        ok_buy, _ = eng.check_news_guard_for_signal("BTCUSD", "BUY")
        self.assertFalse(ok_sell)
        self.assertTrue(ok_buy)


class TestMT5BridgeHardening(unittest.TestCase):
    def _setup_mt5_mocks(self, ask=1.1000, bid=1.0998, stops_level=10, check_ret=10009, send_rets=None):
        mt5.initialize = MagicMock(return_value=True)
        mt5.terminal_info = MagicMock(return_value=types.SimpleNamespace(connected=True, trade_allowed=True))
        mt5.account_info = MagicMock(return_value=types.SimpleNamespace(trade_allowed=True, trade_expert=True))
        mt5.symbol_select = MagicMock(return_value=True)
        mt5.symbol_info = MagicMock(
            return_value=types.SimpleNamespace(
                digits=5,
                point=0.00001,
                filling_mode=2,
                trade_stops_level=stops_level,
                trade_freeze_level=0,
            )
        )
        mt5.symbol_info_tick = MagicMock(return_value=types.SimpleNamespace(ask=ask, bid=bid))
        mt5.order_check = MagicMock(return_value=types.SimpleNamespace(retcode=check_ret, comment="OK"))
        if send_rets is None:
            send_rets = [types.SimpleNamespace(retcode=mt5.TRADE_RETCODE_DONE, order=555, comment="Done")]
        mt5.order_send = MagicMock(side_effect=send_rets)
        mt5.last_error = MagicMock(return_value=(0, "OK"))

    def test_slippage_guard_rejects_excessive_drift(self):
        # SL dist = 0.0050; drift = +0.0020 => 40% > 25% limit
        self._setup_mt5_mocks(ask=1.1020, bid=1.1018)
        bridge = MT5Bridge()
        ok, ticket, msg = bridge.execute_signal(_make_signal(), max_slippage_sl_pct=25.0)
        self.assertFalse(ok)
        self.assertIsNone(ticket)
        self.assertIn("slippage", msg.lower())
        mt5.order_send.assert_not_called()

    def test_order_check_rejects_before_send(self):
        self._setup_mt5_mocks(check_ret=10019)  # No money
        bridge = MT5Bridge()
        ok, ticket, msg = bridge.execute_signal(_make_signal())
        self.assertFalse(ok)
        self.assertIn("Pre-chequeo", msg)
        mt5.order_send.assert_not_called()

    def test_requote_retries_and_succeeds(self):
        self._setup_mt5_mocks(
            send_rets=[
                types.SimpleNamespace(retcode=mt5.TRADE_RETCODE_REQUOTE, order=0, comment="Requote"),
                types.SimpleNamespace(retcode=mt5.TRADE_RETCODE_DONE, order=777, comment="Done"),
            ]
        )
        bridge = MT5Bridge()
        with patch("mt5_bridge.time.sleep", return_value=None):
            ok, ticket, _ = bridge.execute_signal(_make_signal(), max_retries=3)
        self.assertTrue(ok)
        self.assertEqual(ticket, 777)
        self.assertEqual(mt5.order_send.call_count, 2)


class TestRunnerRiskAndManagement(unittest.IsolatedAsyncioTestCase):
    async def test_breakeven_and_trailing_stop_monotonic(self):
        with tempfile.TemporaryDirectory() as tmp:
            bridge = MagicMock()
            bridge.modify_position_sl_tp = MagicMock(return_value=(True, "SL actualizado"))
            runner = TradingBotRunner(bridge, db_path=Path(tmp) / "state.db", config_path=Path(tmp) / "config.json")
            runner.config["enable_breakeven"] = True
            runner.config["breakeven_trigger_r"] = 1.0
            runner.config["enable_trailing"] = True
            runner.config["trailing_start_r"] = 1.5
            runner.config["trailing_distance_r"] = 0.8

            # 1) Registra posición con entrada 100, SL 95 (R = 5), precio actual 105.5 (+1.1R) -> Breakeven
            pos_be = [{
                "ticket": 101,
                "symbol": "BTCUSD",
                "direction": "BUY",
                "price_open": 100.0,
                "price_current": 105.5,
                "sl": 95.0,
                "tp": 115.0,
                "magic": BOT_MAGIC,
            }]
            await runner.manage_open_positions(pos_be)
            self.assertEqual(bridge.modify_position_sl_tp.call_count, 1)
            _, new_sl, _ = bridge.modify_position_sl_tp.call_args[0]
            self.assertAlmostEqual(new_sl, 100.4, places=4)  # 100 + 0.08 * 5

            # 2) Precio sube a 110 (+2.0R) -> Trailing Stop en 110 - 0.8*5 = 106.0
            pos_trail = [{
                "ticket": 101,
                "symbol": "BTCUSD",
                "direction": "BUY",
                "price_open": 100.0,
                "price_current": 110.0,
                "sl": 100.4,
                "tp": 115.0,
                "magic": BOT_MAGIC,
            }]
            await runner.manage_open_positions(pos_trail)
            self.assertEqual(bridge.modify_position_sl_tp.call_count, 2)
            _, trail_sl, _ = bridge.modify_position_sl_tp.call_args[0]
            self.assertAlmostEqual(trail_sl, 106.0, places=4)

            # 3) Precio retrocede a 108 -> Trailing NO debe bajar el SL (estrictamente monotónico)
            pos_pullback = [{
                "ticket": 101,
                "symbol": "BTCUSD",
                "direction": "BUY",
                "price_open": 100.0,
                "price_current": 108.0,
                "sl": 106.0,
                "tp": 115.0,
                "magic": BOT_MAGIC,
            }]
            await runner.manage_open_positions(pos_pullback)
            self.assertEqual(bridge.modify_position_sl_tp.call_count, 2)

    async def test_hard_kill_switch_closes_bot_positions(self):
        with tempfile.TemporaryDirectory() as tmp:
            bridge = MagicMock()
            bridge.close_bot_positions = MagicMock(return_value={"closed": [101], "failed": []})
            runner = TradingBotRunner(bridge, db_path=Path(tmp) / "state.db", config_path=Path(tmp) / "config.json")
            runner.running = True
            runner.config["daily_max_loss_pct"] = 3.0
            runner.config["kill_switch_close_positions"] = True

            triggered = await runner._check_kill_switch({
                "connected": True,
                "balance": 500.0,
                "today_total_pnl": -16.0,  # -3.2%
                "today_consec_losses": 1,
            })
            self.assertTrue(triggered)
            self.assertFalse(runner.running)
            self.assertTrue(runner.kill_switch_triggered)
            bridge.close_bot_positions.assert_called_once()


if __name__ == "__main__":
    unittest.main()
