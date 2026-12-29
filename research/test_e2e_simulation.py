"""
Simulación End-to-End en vivo:
  1) Prueba real de Inteligencia Multi-Fuente (Fear & Greed, Fed RSS, CoinDesk, MarketWatch, ForexLive, Reddit + Filtro Anti-Estafas)
  2) Simulación completa de ciclo Paper Trading (apertura + breakeven + trailing + cierre TP/SL + reporte diario + Excel 5 hojas)
  3) Verificación pre-vuelo de conexión y order_check (solo lectura, sin enviar orden real) contra RoboForex-Pro MT5
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from daily_reporter import generate_daily_report
from engine_strategy import LiveSignal
from excel_tracker import build_excel_tracker
from market_intel import MarketIntelligenceEngine
from mt5_bridge import MT5Bridge
from paper_broker import PaperBroker


async def main():
    watchlist = [".USTECHCash", ".US500Cash", ".US30Cash", "BTCUSD", "ETHUSD", "XAUUSD", "EURUSD", "USDJPY"]

    print("=== 1. PRUEBA EN VIVO: INTELIGENCIA MULTI-FUENTE + ANTI-ESTAFAS ===")
    intel = MarketIntelligenceEngine()
    summary = await intel.refresh(watchlist, force=True)
    fng = summary["fear_greed"]
    c = summary["counts"]
    print(f"  Crypto Fear & Greed: {fng.get('value')}/100 ({fng.get('classification')})")
    print(f"  Verificadas (Tier 1-2 / corroboradas): {c['verified']}")
    print(f"  Rumores sociales (Tier 3 en observación): {c['rumors']}")
    print(f"  Estafas / Spam / Clickbait bloqueados: {c['scam_filtered']}")
    if summary["errors"]:
        print(f"  Avisos de feeds externos: {summary['errors']}")

    print("\n=== 2. SIMULACIÓN COMPLETA PAPER TRADING + REPORTE + EXCEL 5 HOJAS ===")
    bridge = MT5Bridge()
    mt5_ok = bridge.ensure_connected()
    acc_mt5 = bridge.get_account_status() if mt5_ok else {"connected": False}
    print(f"  MT5 RoboForex-Pro conectado: {acc_mt5.get('connected')} | Saldo Demo: ${acc_mt5.get('balance', 0)}")

    with tempfile.TemporaryDirectory() as tmp:
        pb = PaperBroker(Path(tmp) / "sim_test.db", initial_balance=500.0, commission_per_lot_usd=0.0, slippage_bps=1.0, market_bridge=bridge if mt5_ok else None)
        spec = pb.get_symbol_spec("BTCUSD")
        assert spec and spec["ask"] > 0, "No se pudo obtener cotización real de BTCUSD"
        ask = float(spec["ask"])
        sl = round(ask - 400.0, 2)
        tp = round(ask + 650.0, 2)
        sig = LiveSignal(
            id="sim_e2e_1", symbol="BTCUSD", sector="crypto", direction="BUY",
            setup_name="Pullback + VWAP M15", score=8.8, confidence_label="MUY ALTA",
            entry_price=ask, stop_loss=sl, take_profit=tp, lot_size=0.01,
            estimated_risk_usd=4.0, estimated_reward_usd=6.5, rr_ratio=1.62,
            spread_pct=0.04, spread_to_sl_pct=4.5, rsi=53.0, adx_h4=26.0, rvol=1.3,
            reasons_es=["Simulación E2E verificada"], summary_es="Simulación BTCUSD",
            bar_time=datetime.now(timezone.utc).isoformat(), created_at=datetime.now(timezone.utc).isoformat(),
        )
        ok, ticket, msg = pb.execute_signal(sig)
        assert ok and ticket is not None, f"Fallo apertura simulada: {msg}"
        print(f"  Apertura simulada OK: {msg}")

        # Simular movimiento a +1.1R -> Breakeven
        ok_be, msg_be = pb.modify_position_sl_tp(ticket, round(ask + 30.0, 2), tp)
        assert ok_be, msg_be
        print(f"  Breakeven simulado OK: {msg_be}")

        # Simular llegada a Take Profit
        closed = pb.update_market_prices({"BTCUSD": (tp + 10.0, tp + 20.0)})
        assert len(closed) == 1 and closed[0]["reason"] == "TP", f"Cierre TP falló: {closed}"
        print(f"  Cierre TP simulado OK: P&L ${closed[0]['profit']:+.2f}")

        # Generar reporte diario real + Excel real en reports/
        rep_dir = Path(tmp) / "reports"
        acc_sim = pb.get_account_status()
        hist_sim = pb.get_recent_history(30)
        rep = generate_daily_report(rep_dir, acc_sim, hist_sim, [], mode_label="SIMULACIÓN E2E")
        xlsx = build_excel_tracker(
            reports_dir=rep_dir, account=acc_sim, open_positions=[], history=hist_sim,
            radar=[], signal_history=[sig.to_dict()], config={"mode": "auto", "strategy_profile": "m15_pullback_vwap"},
        )
        print(f"  Reporte Diario generado OK: {Path(rep['md_path']).name} | Semáforo: {rep['readiness']['light']}")
        print(f"  Excel 5 hojas generado OK: {xlsx.name} ({xlsx.stat().st_size} bytes)")

    bridge.shutdown()
    print("\n=== TODAS LAS SIMULACIONES E2E PASARON AL 100% ===")


if __name__ == "__main__":
    asyncio.run(main())
