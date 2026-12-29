"""
Suite de pruebas avanzadas para los módulos nuevos:
  - Detector Adaptativo de Régimen de Mercado (regime_detector.py)
  - Inteligencia Multi-Fuente + Filtro Anti-Fake-News y Anti-Estafas (market_intel.py)
  - Bróker Simulado Persistente Paper Trading (paper_broker.py)
  - Reportes Diarios "¿Qué hubiera pasado con dinero real?" (daily_reporter.py)
  - Control Remoto Interactivo por Telegram (telegram_commander.py)
  - Backtester Unificado Walk-Forward + Monte Carlo (research/unified_backtester.py)
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import MagicMock

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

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

from bot_runner import TradingBotRunner
from daily_reporter import compute_performance_metrics, evaluate_real_money_readiness, generate_daily_report
from engine_strategy import LiveSignal, prepare_mtf_features
from market_intel import IntelItem, MarketIntelligenceEngine, detect_scam_or_spam
from paper_broker import PaperBroker
from regime_detector import detect_market_regime
from research.unified_backtester import run_monte_carlo_stress, run_walk_forward
from telegram_commander import TelegramCommander


def _make_synthetic_ohlcv(n: int = 360, freq: str = "15min", trend: float = 0.05, noise: float = 0.25) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    start = datetime(2026, 1, 1, 9, 0, tzinfo=timezone.utc)
    times = [start + pd.Timedelta(freq) * i for i in range(n)]
    prices = [100.0]
    for _ in range(1, n):
        prices.append(max(10.0, prices[-1] + trend + rng.normal(0, noise)))
    close = np.array(prices)
    open_p = np.roll(close, 1)
    open_p[0] = close[0]
    high = np.maximum(open_p, close) + np.abs(rng.normal(0.15, 0.08, n))
    low = np.minimum(open_p, close) - np.abs(rng.normal(0.15, 0.08, n))
    vol = rng.integers(80, 260, size=n)
    return pd.DataFrame({"time": pd.to_datetime(times), "open": open_p, "high": high, "low": low, "close": close, "tick_volume": vol})


def _make_signal(**overrides) -> LiveSignal:
    base = dict(
        id="sig999",
        symbol="BTCUSD",
        sector="crypto",
        direction="BUY",
        setup_name="Pullback + VWAP M15",
        score=8.5,
        confidence_label="MUY ALTA",
        entry_price=50000.0,
        stop_loss=49500.0,
        take_profit=51000.0,
        lot_size=0.01,
        estimated_risk_usd=5.0,
        estimated_reward_usd=10.0,
        rr_ratio=2.0,
        spread_pct=0.02,
        spread_to_sl_pct=2.0,
        rsi=55.0,
        adx_h4=28.0,
        rvol=1.3,
        reasons_es=["Tendencia alcista"],
        summary_es="Prueba BTC",
        bar_time="2026-12-28 14:00:00",
        created_at=datetime.now(timezone.utc).isoformat(),
    )
    base.update(overrides)
    return LiveSignal(**base)


class TestRegimeDetector(unittest.TestCase):
    def test_detects_trending_and_extreme_volatility(self):
        df_ltf = _make_synthetic_ohlcv(260, "15min", trend=0.25, noise=0.10)
        df_htf = _make_synthetic_ohlcv(260, "1h", trend=0.80, noise=0.15)
        feat = prepare_mtf_features(df_ltf, df_htf)
        reg = detect_market_regime(feat)
        self.assertEqual(reg.regime, "TRENDING_BULL")
        self.assertEqual(reg.risk_multiplier, 1.0)

        # Inyectar un pico extremo de ATR en la última vela cerrada
        feat_vol = feat.copy()
        feat_vol.loc[feat_vol.index[-2], "atr"] = float(feat_vol["atr"].iloc[-2]) * 3.0
        reg_vol = detect_market_regime(feat_vol)
        self.assertEqual(reg_vol.regime, "HIGH_VOLATILITY")
        self.assertEqual(reg_vol.risk_multiplier, 0.0)


class TestMarketIntelligenceAntiScam(unittest.TestCase):
    def test_scam_and_pump_filter(self):
        scam1, _ = detect_scam_or_spam("NEW COIN 100x GUARANTEED PROFIT!! CLAIM FREE AIRDROP NOW", engagement=50, tier=3)
        self.assertTrue(scam1)
        scam2, _ = detect_scam_or_spam("Join my Telegram VIP for free signals", engagement=20, tier=3)
        self.assertTrue(scam2)
        ok, _ = detect_scam_or_spam("Bitcoin ETF sees record weekly institutional inflows", engagement=300, tier=3)
        self.assertFalse(ok)

    def test_rumor_never_blocks_alone_until_corroborated(self):
        eng = MarketIntelligenceEngine()
        # 1) Un solo rumor negativo de Reddit NO debe bloquear compra
        eng._items = eng._corroborate_items([
            IntelItem(
                title="Bitcoin crash and hack rumors spreading",
                source="r/CryptoCurrency",
                tier=3,
                scope="crypto",
                url="https://reddit.com/x",
                sentiment_score=-5.0,
                trust_score=0.35,
                status="rumor",
                matched_symbols=["BTCUSD"],
                engagement=150,
            )
        ])
        ok_rumor, note = eng.check_intel_guard("BTCUSD", "BUY")
        self.assertTrue(ok_rumor)
        self.assertIn("rumor", note.lower())

        # 2) Corroborado por fuente Tier 2 (CoinDesk) -> ahora sí bloquea
        eng._items = eng._corroborate_items([
            IntelItem(
                title="Bitcoin exchange hacked amid insolvency fears",
                source="r/CryptoCurrency",
                tier=3,
                scope="crypto",
                url="https://reddit.com/x",
                sentiment_score=-5.0,
                trust_score=0.35,
                status="rumor",
                matched_symbols=["BTCUSD"],
                engagement=250,
            ),
            IntelItem(
                title="Major Bitcoin exchange hacked, withdrawals halted",
                source="CoinDesk",
                tier=2,
                scope="crypto",
                url="https://coindesk.com/x",
                sentiment_score=-5.0,
                trust_score=0.75,
                status="verified",
                matched_symbols=["BTCUSD"],
            ),
        ])
        ok_verified, _ = eng.check_intel_guard("BTCUSD", "BUY")
        self.assertFalse(ok_verified)


class TestPaperBrokerAndDailyReports(unittest.TestCase):
    def test_paper_broker_lifecycle_and_tp_hit(self):
        with tempfile.TemporaryDirectory() as tmp:
            pb = PaperBroker(Path(tmp) / "paper.db", initial_balance=500.0, commission_per_lot_usd=7.0, slippage_bps=0.0)
            pb._price_cache["BTCUSD"] = (49995.0, 50000.0)
            ok, ticket, _ = pb.execute_signal(_make_signal())
            self.assertTrue(ok)
            self.assertIsNotNone(ticket)
            self.assertEqual(len(pb.get_open_positions()), 1)

            # Simular subida hasta Take Profit (51000)
            closed = pb.update_market_prices({"BTCUSD": (51050.0, 51055.0)})
            self.assertEqual(len(closed), 1)
            self.assertEqual(closed[0]["reason"], "TP")
            self.assertGreater(closed[0]["profit"], 0.0)
            self.assertEqual(len(pb.get_open_positions()), 0)

            acc = pb.get_account_status()
            self.assertGreater(acc["balance"], 500.0)

            # Generar reporte diario
            rep = generate_daily_report(
                Path(tmp) / "reports",
                acc,
                pb.get_recent_history(30),
                [],
                mode_label="SIMULACIÓN",
            )
            self.assertTrue(Path(rep["md_path"]).exists())
            self.assertEqual(rep["readiness"]["light"], "AMARILLO")  # < 30 ops
            self.assertGreater(rep["what_if_real_money"]["start_500_now_usd"], 500.0)

    def test_readiness_green_and_red_thresholds(self):
        good_hist = [{"profit": 8.0}, {"profit": 8.0}, {"profit": -5.0}] * 11  # 33 ops, PF 3.2, DD < 2%
        m_good = compute_performance_metrics(good_hist, initial_balance=500.0)
        self.assertEqual(evaluate_real_money_readiness(m_good)["light"], "VERDE")

        bad_hist = [{"profit": 4.0}] * 10 + [{"profit": -6.0}] * 25
        m_bad = compute_performance_metrics(bad_hist, initial_balance=500.0)
        self.assertEqual(evaluate_real_money_readiness(m_bad)["light"], "ROJO")


class TestTelegramCommanderAndWalkForward(unittest.IsolatedAsyncioTestCase):
    async def test_telegram_auth_and_commands(self):
        with tempfile.TemporaryDirectory() as tmp:
            bridge = MagicMock()
            runner = TradingBotRunner(
                bridge,
                db_path=Path(tmp) / "state.db",
                paper_db_path=Path(tmp) / "paper.db",
                reports_dir=Path(tmp) / "reports",
                config_path=Path(tmp) / "config.json",
            )
            runner.config["simulation_mode"] = True
            runner.config["telegram_chat_id"] = "12345"
            cmd = TelegramCommander(runner)

            # Chat no autorizado -> ignorado
            self.assertIsNone(await cmd.handle_command("/estado", "99999"))

            # Chat autorizado -> responde
            st_msg = await cmd.handle_command("/estado", "12345")
            self.assertIn("ESTADO (SIMULACIÓN)", st_msg)

            mode_msg = await cmd.handle_command("/modo auto", "12345")
            self.assertIn("AUTOMÁTICO", mode_msg)
            self.assertEqual(runner.config["mode"], "auto")

            rep_msg = await cmd.handle_command("/reporte", "12345")
            self.assertIn("REPORTE DIARIO", rep_msg)

    def test_unified_walk_forward_and_monte_carlo(self):
        df_ltf = _make_synthetic_ohlcv(340, "15min", trend=0.08, noise=0.35)
        df_htf = _make_synthetic_ohlcv(260, "1h", trend=0.30, noise=0.40)
        spec = {
            "name": "BTCUSD",
            "path": "crypto",
            "digits": 2,
            "point": 0.01,
            "tick_size": 0.01,
            "tick_value": 0.01,
            "volume_min": 0.01,
            "volume_step": 0.01,
            "volume_max": 10.0,
            "margin_min_lot_usd": 10.0,
            "ask": 100.05,
            "bid": 100.00,
        }
        wf = run_walk_forward("BTCUSD", df_ltf, df_htf, spec, profile_key="m15_pullback_vwap", n_folds=2)
        self.assertEqual(wf["n_folds"], 2)
        self.assertEqual(len(wf["folds"]), 2)

        mc = run_monte_carlo_stress([10, -5, 12, -4, 8, -6, 15, -5, 9, -4], initial_balance=500.0, iterations=100)
        self.assertEqual(mc["iterations"], 100)
        self.assertGreaterEqual(mc["p95_max_dd_pct"], mc["p50_max_dd_pct"])


if __name__ == "__main__":
    unittest.main()
