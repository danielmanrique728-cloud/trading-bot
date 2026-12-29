"""Análisis forense completo de las operaciones ejecutadas hoy (MT5 + bot_state.db + velas M15/H1)."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
import sys

import MetaTrader5 as mt5
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine_strategy import prepare_mtf_features
from regime_detector import detect_market_regime


def main():
    db_path = ROOT / "bot_state.db"
    print("=== 1. REGISTRO EN bot_state.db (signal_history y activity_log) ===")
    if db_path.exists():
        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row
        try:
            sigs = conn.execute("SELECT * FROM signal_history ORDER BY seq DESC LIMIT 10").fetchall()
            for s in sigs:
                p = json.loads(s["payload"])
                print(f"\n[SEÑAL #{s['seq']}] status={s['status']} | {p.get('direction')} {p.get('symbol')} | setup={p.get('setup_name')} | score={p.get('score')}")
                print(f"  bar_time={p.get('bar_time')} | created_at={p.get('created_at')} | ticket={p.get('order_ticket')}")
                print(f"  entry={p.get('entry_price')} | SL={p.get('stop_loss')} | TP={p.get('take_profit')} | lots={p.get('lot_size')}")
                print(f"  risk=${p.get('estimated_risk_usd')} | reward=${p.get('estimated_reward_usd')} | RR=1:{p.get('rr_ratio')}")
                print(f"  RSI={p.get('rsi')} | ADX_HTF={p.get('adx_h4')} | RVOL={p.get('rvol')} | spread_pct={p.get('spread_pct')}% | spread/SL={p.get('spread_to_sl_pct')}%")
                print(f"  news_note={p.get('news_note')}")
                print(f"  reasons_es={p.get('reasons_es')}")
                if p.get("error_msg"):
                    print(f"  error_msg={p.get('error_msg')}")

            print("\n--- Últimos 20 eventos de activity_log ---")
            logs = conn.execute("SELECT * FROM activity_log ORDER BY rowid DESC LIMIT 20").fetchall()
            for l in logs:
                d = dict(l)
                print(f"  [{d.get('time', d.get('time_str', ''))}] ({d.get('level', '')}) {d.get('message', '')}")
        finally:
            conn.close()

    print("\n=== 2. OPERACIONES REALES EN MT5 (ABIERTAS Y CERRADAS HOY) ===")
    if not mt5.initialize():
        print("ERROR MT5:", mt5.last_error())
        return
    try:
        acc = mt5.account_info()
        print(f"Balance={acc.balance} | Equity={acc.equity} | ProfitOpen={acc.profit}")

        pos_list = mt5.positions_get() or []
        print(f"Posiciones abiertas ahora: {len(pos_list)}")
        traded_symbols = set()
        for p in pos_list:
            traded_symbols.add(p.symbol)
            print(
                f"  OPEN #{p.ticket} | {p.symbol} | {'BUY' if p.type==0 else 'SELL'} | vol={p.volume} | "
                f"open={p.price_open} | cur={p.price_current} | SL={p.sl} | TP={p.tp} | P&L=${p.profit + p.swap:.2f} | "
                f"time={datetime.fromtimestamp(p.time, tz=timezone.utc)} | comment={p.comment}"
            )

        now = datetime.now(timezone.utc)
        deals = mt5.history_deals_get(now - timedelta(days=2), now + timedelta(days=1)) or []
        print(f"\nDeals últimos 2 días: {len(deals)}")
        for d in deals:
            if d.symbol:
                traded_symbols.add(d.symbol)
            print(
                f"  DEAL #{d.ticket} | order={d.order} | pos={d.position_id} | {d.symbol} | "
                f"type={d.type} | entry={d.entry} | vol={d.volume} | price={d.price} | "
                f"profit=${d.profit:.2f} | swap=${d.swap:.2f} | comm=${d.commission:.2f} | "
                f"time={datetime.fromtimestamp(d.time, tz=timezone.utc)} | comment={d.comment}"
            )

        # 3. Inspeccionar velas M15 y H1 exactas de cada símbolo operado
        for sym in sorted(traded_symbols):
            print(f"\n=== 3. VELAS M15 Y H1 RECIENTES PARA {sym} ===")
            mt5.symbol_select(sym, True)
            info = mt5.symbol_info(sym)
            r_m15 = mt5.copy_rates_from_pos(sym, mt5.TIMEFRAME_M15, 0, 320)
            r_h1 = mt5.copy_rates_from_pos(sym, mt5.TIMEFRAME_H1, 0, 260)
            if r_m15 is None or r_h1 is None:
                continue
            df_m15 = pd.DataFrame(r_m15)
            df_m15["time"] = pd.to_datetime(df_m15["time"], unit="s")
            df_h1 = pd.DataFrame(r_h1)
            df_h1["time"] = pd.to_datetime(df_h1["time"], unit="s")

            feat = prepare_mtf_features(df_m15, df_h1)
            print(f"  Spread actual (pts): {info.spread} | Digits: {info.digits} | Point: {info.point}")
            cols = ["time", "open", "high", "low", "close", "tick_volume", "ema10", "ema20", "vwap", "rsi", "atr", "macd_hist", "rvol", "h_ema20", "h_ema50", "h_ema200", "h_adx"]
            tail = feat[cols].tail(16)
            for r in tail.itertuples(index=False):
                print(
                    f"  {str(r.time)} | O={r.open:.5g} H={r.high:.5g} L={r.low:.5g} C={r.close:.5g} | "
                    f"E10={r.ema10:.5g} E20={r.ema20:.5g} VWAP={r.vwap:.5g} | "
                    f"RSI={r.rsi:.1f} ATR={r.atr:.4g} RVOL={r.rvol:.2f} MACD={r.macd_hist:+.4g} | "
                    f"H1_ADX={r.h_adx:.1f}"
                )

            print(f"\n--- Últimas 10 velas H1 de {sym} ---")
            for r in df_h1.tail(10).itertuples(index=False):
                body_pct = ((r.close - r.open) / max(r.high - r.low, 1e-9)) * 100
                print(f"  {str(r.time)} | O={r.open:.5g} H={r.high:.5g} L={r.low:.5g} C={r.close:.5g} | Vol={r.tick_volume} | Body={body_pct:+.0f}%")
    finally:
        mt5.shutdown()


if __name__ == "__main__":
    main()
