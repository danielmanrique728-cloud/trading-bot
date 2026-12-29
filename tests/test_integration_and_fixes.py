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
from engine_strategy import LiveSignal, analyze_symbol_snapshot
from excel_tracker import build_excel_tracker
from market_scanner import GlobalMarketScanner, score_universe_symbol
import mt5_bridge
import numpy as np
import pandas as pd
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

    def test_radar1_spread_gatekeeper_and_promotion(self):
        # Construir serie alcista realista con retrocesos sanos (RSI ~55-65) + volumen creciente
        n = 90
        t = np.arange(n, dtype=float)
        times = pd.date_range("2026-12-29 08:00", periods=n, freq="15min")
        close = 100.0 + 0.06 * t + 0.6 * np.sin(t / 3.0)
        # Asegurar última vela cerrada rebotando al alza en zona media (sin sobrecompra)
        close[-4] = close[-5] - 0.35
        close[-3] = close[-4] - 0.25
        close[-2] = close[-3] + 0.45
        open_p = np.roll(close, 1)
        open_p[0] = close[0]
        high = np.maximum(open_p, close) + 0.20
        low = np.minimum(open_p, close) - 0.20
        vol = np.full(n, 100.0)
        vol[-2] = 220.0  # pico de volumen reciente
        df_bull = pd.DataFrame({"time": times, "open": open_p, "high": high, "low": low, "close": close, "tick_volume": vol})

        # 1) Trampa de spread alto (como ADAUSD $6.00 / 0.48%) debe ser vetada
        bad_spec = {"ask": 0.1231, "bid": 0.1225, "digits": 4, "tick_size": 0.0001, "tick_value": 1.0, "volume_min": 0.01}
        cand_bad, reason_bad = score_universe_symbol("ADAUSD", "crypto", df_bull, bad_spec)
        self.assertIsNone(cand_bad)
        self.assertIn("spread", reason_bad)

        # 2) Cohete vertical agotado (Anti-FOMO) debe ser descartado
        rocket_close = np.linspace(100.0, 125.0, n)
        df_rocket = pd.DataFrame({
            "time": times, "open": np.roll(rocket_close, 1), "high": rocket_close + 0.1,
            "low": rocket_close - 0.1, "close": rocket_close, "tick_volume": vol,
        })
        df_rocket.loc[0, "open"] = 100.0
        good_spec = {"ask": float(close[-2]) + 0.05, "bid": float(close[-2]), "digits": 2, "tick_size": 0.01, "tick_value": 1.0, "volume_min": 0.01}
        cand_fomo, reason_fomo = score_universe_symbol("TSLA", "stock", df_rocket, good_spec)
        self.assertIsNone(cand_fomo)
        self.assertEqual(reason_fomo, "sobreextendido_fomo")

        # 3) Acción líquida con spread bajo ($0.05) y tendencia alcista sana debe calificar
        cand_ok, reason_ok = score_universe_symbol("NVDA", "stock", df_bull, good_spec)
        self.assertIsNotNone(cand_ok, f"Debió calificar: {reason_ok}")
        self.assertGreaterEqual(cand_ok.activity_score, 55.0)

        # 4) Escáner general promueve NVDA automáticamente fuera de la watchlist fija
        fake_broker = MagicMock()
        fake_broker.get_available_symbols.return_value = [
            {"name": "ADAUSD", "sector": "crypto", "path": "Crypto\\ADAUSD"},
            {"name": "NVDA", "sector": "stock", "path": "Stocks\\US\\NVDA"},
        ]
        fake_broker.get_symbol_spec.side_effect = lambda s: bad_spec if s == "ADAUSD" else good_spec
        fake_broker.fetch_candles.return_value = df_bull

        scanner = GlobalMarketScanner()
        res = scanner.sweep_universe(fake_broker, base_watchlist=["BTCUSD"], timeframe="M15", max_promoted=4)
        self.assertEqual(res["total_universe"], 2)
        self.assertEqual(res["rejected_spread"], 1)
        self.assertIn("NVDA", res["promoted_symbols"])
        self.assertNotIn("ADAUSD", res["promoted_symbols"])

    def test_amzn_opening_whipsaw_trap_is_now_blocked(self):
        # Reproduce el fallo real de AMZN (16:30 primera vela apertura NY, rango 2.86 ATR, Ask +0.30 sobre cierre)
        n = 260
        times_m15 = pd.date_range("2026-12-24 17:00", periods=n, freq="15min")
        # Forzar últimas velas al horario exacto de apertura 16:30
        times_list = list(times_m15[:-2]) + [pd.Timestamp("2026-12-29 16:30:00"), pd.Timestamp("2026-12-29 16:45:00")]
        close = np.linspace(265.0, 274.0, n)
        open_p = close - 0.1
        high = close + 0.25
        low = open_p - 0.25
        # Inyectar vela gigante de apertura en -2 (rango = 1.71 >> 2.3 * ATR)
        open_p[-2], high[-2], low[-2], close[-2] = 272.98, 274.55, 272.84, 274.06
        df_m15 = pd.DataFrame({
            "time": pd.to_datetime(times_list), "open": open_p, "high": high,
            "low": low, "close": close, "tick_volume": np.full(n, 150.0),
        })
        df_h1 = pd.DataFrame({
            "time": pd.date_range("2026-12-10 00:00", periods=260, freq="1h"),
            "open": np.linspace(255.0, 273.5, 260),
            "high": np.linspace(255.5, 274.5, 260),
            "low": np.linspace(254.5, 273.0, 260),
            "close": np.linspace(255.2, 274.0, 260),
            "tick_volume": np.full(260, 1000.0),
        })
        spec = {
            "name": "AMZN", "path": "Stocks\\US\\AMZN", "digits": 2, "point": 0.01,
            "tick_size": 0.01, "tick_value": 1.0, "volume_min": 0.01, "volume_step": 0.01,
            "volume_max": 100.0, "margin_min_lot_usd": 13.7, "ask": 274.36, "bid": 274.26,
        }
        radar, sig = analyze_symbol_snapshot("AMZN", df_m15, df_h1, spec, 500.0, 1.0, "m15_pullback_vwap", "2026-12-29T14:45:26+00:00")
        self.assertIsNone(sig)
        self.assertIn("apertura", radar["status"].lower())

    def test_compression_dead_chop_blocks_trend_setup(self):
        """Caso real .JP225Cash: compresión lateral con ER < 0.12 NO debe permitir pullbacks tendenciales."""
        from regime_detector import detect_market_regime

        n = 120
        # Oscilación lateral pura en las últimas 25 velas -> Kaufman ER ~ 0.0
        osc = np.array([60650.0 + (20.0 if i % 2 == 0 else -20.0) for i in range(n)])
        feat = pd.DataFrame({
            "close": osc,
            "atr": np.full(n, 85.0),
            "h_adx": np.full(n, 24.5),
            "h_ema20": np.full(n, 60600.0),
            "h_ema50": np.full(n, 60500.0),
            "h_close": np.full(n, 60700.0),
            "was_squeeze": np.full(n, True),
        })
        # Hacer que atr_ratio <= 0.95 en la penúltima vela
        feat.loc[feat.index[-2], "atr"] = 80.0
        reg = detect_market_regime(feat)
        self.assertEqual(reg.regime, "COMPRESSION")
        self.assertLess(reg.efficiency_ratio, 0.12)
        self.assertFalse(reg.allow_trend_setups)
        self.assertTrue(reg.allow_squeeze_setups)

    def test_auto_post_trade_journal_studies_wins_and_losses(self):
        """El diario automático debe estudiar operaciones positivas y negativas, guardar en SQLite y generar Markdown."""
        import asyncio
        from bot_runner import TradingBotRunner

        n = 260
        times_m15 = pd.date_range("2026-12-27 00:00", periods=n, freq="15min")
        close = np.linspace(100.0, 112.0, n)
        df_m15 = pd.DataFrame({
            "time": times_m15,
            "open": close - 0.1,
            "high": close + 0.4,
            "low": close - 0.3,
            "close": close,
            "tick_volume": np.full(n, 200.0),
        })
        df_h1 = pd.DataFrame({
            "time": pd.date_range("2026-12-18 00:00", periods=260, freq="1h"),
            "open": np.linspace(90.0, 111.5, 260),
            "high": np.linspace(90.5, 112.5, 260),
            "low": np.linspace(89.5, 111.0, 260),
            "close": np.linspace(90.2, 112.0, 260),
            "tick_volume": np.full(260, 1000.0),
        })

        fake_broker = MagicMock()
        fake_broker.fetch_candles.side_effect = lambda sym, tf, count=360: df_m15 if tf == "M15" else df_h1
        fake_broker.get_recent_history.return_value = [
            {
                "ticket": 9001, "position_id": 7001, "symbol": "BTCUSD", "direction": "BUY",
                "volume": 0.01, "price_open": 108.0, "price": 111.5, "profit": 7.50,
                "comment": "[tp 111.5]", "open_time_ts": int(times_m15[-10].timestamp()),
                "close_time_ts": int(times_m15[-2].timestamp()), "time": "2026-12-29 15:00 UTC",
            },
            {
                "ticket": 9002, "position_id": 7002, "symbol": ".JP225Cash", "direction": "BUY",
                "volume": 0.04, "price_open": 110.0, "price": 108.0, "profit": -4.84,
                "comment": "[sl 108.0]", "open_time_ts": int(times_m15[-15].timestamp()),
                "close_time_ts": int(times_m15[-5].timestamp()), "time": "2026-12-29 14:00 UTC",
            },
        ]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            runner = TradingBotRunner(
                fake_broker,
                db_path=tmp_p / "state.db",
                paper_db_path=tmp_p / "paper.db",
                reports_dir=tmp_p / "reports",
                config_path=tmp_p / "cfg.json",
            )
            runner.config["simulation_mode"] = False
            runner.config["strategy_profile"] = "m15_pullback_vwap"
            runner.store.upsert_trade_journal(
                position_id=7002,
                symbol=".JP225Cash",
                direction="BUY",
                status="open",
                payload={
                    "symbol": ".JP225Cash", "direction": "BUY", "setup_name": "Pullback + VWAP M15",
                    "score": 8.5, "entry_price": 110.0, "stop_loss": 108.0, "take_profit": 113.0,
                    "estimated_risk_usd": 4.80, "regime_er": 0.052, "regime_label": "Compresión (Squeeze)",
                    "auto_discovered": True, "reasons_es": ["Tendencia H1 alcista"],
                },
            )
            res = asyncio.run(runner.sync_trade_journal(days=14))
            self.assertEqual(res["newly_studied"], 2)
            self.assertEqual(res["summary"]["total_studied"], 2)
            self.assertEqual(res["summary"]["wins"], 1)
            self.assertEqual(res["summary"]["losses"], 1)
            # La segunda ejecución es idempotente (no re-estudia las ya analizadas)
            res2 = asyncio.run(runner.sync_trade_journal(days=14))
            self.assertEqual(res2["newly_studied"], 0)
            # Verificar que se detectó ER < 0.12 en la pérdida y se generó trade_journal.md
            jp = next(e for e in res["entries"] if e["position_id"] == 7002)
            self.assertIn("low_efficiency_chop", jp["tags"])
            self.assertTrue((tmp_p / "reports" / "trade_journal.md").exists())


if __name__ == "__main__":
    unittest.main()
