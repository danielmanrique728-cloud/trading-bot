"""
Backtester científico sobre historial REAL de velas descargado de tu servidor RoboForex-Pro MT5.
- Sin lookahead (velas cerradas estrictamente)
- Incluye costo real de spread del bróker
- Simula Stop Loss, Take Profit, Breakeven y Kill Switch diario (3% pérdida máxima/día o 3 pérdidas seguidas)
- Evalúa tanto cuenta de $500 (Demo) como cuenta de $50 (futura Real)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

import MetaTrader5 as mt5
import numpy as np
import pandas as pd

from strategy import StrategyConfig, evaluate_bar, merge_htf_into_ltf


CANDIDATES = [
    # Criptomonedas (bajo spread real)
    "BTCUSD",
    "ETHUSD",
    # Acciones EE. UU. (bajo spread y alta liquidez)
    "NVDA",
    "AAPL",
    "AMZN",
    "GOOGL",
    "INTC",
    "PYPL",
    "ORCL",
    "CSCO",
    "BAC",
    "DIS",
    # Índices EE. UU. y Oro (spread ultrabajo)
    ".USTECHCash",
    ".US500Cash",
    "XAUUSD",
]


def fetch_bars(symbol: str, timeframe: int, count: int) -> Optional[pd.DataFrame]:
    rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, count)
    if rates is None or len(rates) < 100:
        return None
    df = pd.DataFrame(rates)
    df["time"] = pd.to_datetime(df["time"], unit="s")
    return df


def run_backtest_symbol(
    symbol: str,
    df: pd.DataFrame,
    spec: dict,
    cfg: StrategyConfig,
    initial_balance: float = 500.0,
    daily_loss_limit_pct: float = 3.0,
    max_consec_losses: int = 3,
) -> dict:
    balance = initial_balance
    peak = initial_balance
    max_dd_pct = 0.0

    trades = []
    in_trade = None
    last_exit_idx = -999

    current_day = None
    day_start_balance = balance
    day_consec_losses = 0
    day_locked = False

    tick_size = spec["tick_size"]
    tick_value = spec["tick_value"]
    # Usar spread típico realista (el spread histórico de cada vela o el actual si es menor)
    point = spec["point"]
    live_spread_price = spec["spread_price"]

    for i in range(210, len(df) - 1):
        row = df.iloc[i]
        bar_day = row["time"].date()

        if current_day != bar_day:
            current_day = bar_day
            day_start_balance = balance
            day_consec_losses = 0
            day_locked = False

        # 1. Gestionar operación abierta en la vela actual
        if in_trade is not None:
            high = float(row["high"])
            low = float(row["low"])
            t = in_trade
            exit_price = None
            exit_reason = None

            if t["direction"] == "BUY":
                # Conservador: si toca SL y TP en la misma vela, asumimos SL primero
                if low <= t["sl"]:
                    exit_price = t["sl"]
                    exit_reason = "BE" if t["be_moved"] else "SL"
                elif high >= t["tp"]:
                    exit_price = t["tp"]
                    exit_reason = "TP"
                else:
                    # Breakeven al alcanzar +1R
                    if not t["be_moved"] and cfg.breakeven_trigger_r > 0:
                        if high >= t["entry"] + t["sl_dist"] * cfg.breakeven_trigger_r:
                            t["sl"] = t["entry"] + t["spread_price"] * 0.2
                            t["be_moved"] = True
            else:  # SELL
                if high >= t["sl"]:
                    exit_price = t["sl"]
                    exit_reason = "BE" if t["be_moved"] else "SL"
                elif low <= t["tp"]:
                    exit_price = t["tp"]
                    exit_reason = "TP"
                else:
                    if not t["be_moved"] and cfg.breakeven_trigger_r > 0:
                        if low <= t["entry"] - t["sl_dist"] * cfg.breakeven_trigger_r:
                            t["sl"] = t["entry"] - t["spread_price"] * 0.2
                            t["be_moved"] = True

            if exit_price is not None:
                if t["direction"] == "BUY":
                    pnl_price = exit_price - t["entry"]
                else:
                    pnl_price = t["entry"] - exit_price - t["spread_price"]

                pnl_usd = (pnl_price / tick_size) * tick_value * t["lots"]
                balance += pnl_usd
                peak = max(peak, balance)
                dd_pct = ((peak - balance) / peak) * 100.0 if peak > 0 else 0.0
                max_dd_pct = max(max_dd_pct, dd_pct)

                trades.append({
                    "entry_time": t["entry_time"],
                    "exit_time": str(row["time"]),
                    "direction": t["direction"],
                    "lots": t["lots"],
                    "score": t["score"],
                    "pnl_usd": round(pnl_usd, 2),
                    "reason": exit_reason,
                    "balance_after": round(balance, 2),
                })

                if pnl_usd < 0:
                    day_consec_losses += 1
                else:
                    day_consec_losses = 0

                day_dd = ((day_start_balance - balance) / day_start_balance) * 100.0
                if day_dd >= daily_loss_limit_pct or day_consec_losses >= max_consec_losses:
                    day_locked = True

                in_trade = None
                last_exit_idx = i
            continue

        # 2. Si no hay operación abierta, buscar señal nueva
        if day_locked or (i - last_exit_idx) < cfg.cooldown_bars:
            continue

        bar_spread_pts = float(row.get("spread", 0))
        bar_spread_price = bar_spread_pts * point if bar_spread_pts > 0 else live_spread_price
        # Evitar usar un spread irrealmente cero si falta en histórico
        effective_spread = bar_spread_price if bar_spread_price > 0 else live_spread_price

        sig = evaluate_bar(
            symbol=symbol,
            row=row,
            prev=df.iloc[i - 1],
            prev2=df.iloc[i - 2],
            spread_price=effective_spread,
            balance=balance,
            symbol_spec=spec,
            cfg=cfg,
        )
        if sig is not None:
            sl_dist = abs(sig.entry_price - sig.stop_loss)
            in_trade = {
                "entry_time": sig.bar_time,
                "direction": sig.direction,
                "entry": sig.entry_price,
                "sl": sig.stop_loss,
                "tp": sig.take_profit,
                "sl_dist": sl_dist,
                "lots": sig.lot_size,
                "score": sig.score,
                "spread_price": effective_spread,
                "be_moved": False,
            }

    total = len(trades)
    wins = [t for t in trades if t["pnl_usd"] > 0]
    losses = [t for t in trades if t["pnl_usd"] < 0]
    gross_profit = sum(t["pnl_usd"] for t in wins)
    gross_loss = abs(sum(t["pnl_usd"] for t in losses))
    net_profit = balance - initial_balance
    win_rate = (len(wins) / total * 100.0) if total > 0 else 0.0
    pf = (gross_profit / gross_loss) if gross_loss > 0 else (99.0 if gross_profit > 0 else 0.0)

    return {
        "symbol": symbol,
        "initial_balance": initial_balance,
        "final_balance": round(balance, 2),
        "net_profit_usd": round(net_profit, 2),
        "return_pct": round((net_profit / initial_balance) * 100.0, 2),
        "total_trades": total,
        "wins": len(wins),
        "losses": len(losses),
        "breakevens": total - len(wins) - len(losses),
        "win_rate_pct": round(win_rate, 1),
        "profit_factor": round(pf, 2),
        "max_drawdown_pct": round(max_dd_pct, 2),
        "avg_win_usd": round(gross_profit / len(wins), 2) if wins else 0.0,
        "avg_loss_usd": round(-gross_loss / len(losses), 2) if losses else 0.0,
        "date_from": str(df.iloc[210]["time"]),
        "date_to": str(df.iloc[-1]["time"]),
        "bars_m5": len(df),
    }


def main():
    if not mt5.initialize():
        print(f"ERROR MT5: {mt5.last_error()}")
        sys.exit(1)

    try:
        cfg = StrategyConfig()
        results_500 = []
        results_50 = []

        print("=== DESCARGANDO HISTORIAL REAL DE ROBOFOREX-PRO Y CORRIENDO BACKTEST ===")
        for sym in CANDIDATES:
            info = mt5.symbol_info(sym)
            if info is None:
                continue
            mt5.symbol_select(sym, True)

            df_m5 = fetch_bars(sym, mt5.TIMEFRAME_M5, 6000)
            df_m15 = fetch_bars(sym, mt5.TIMEFRAME_M15, 3000)
            df_h1 = fetch_bars(sym, mt5.TIMEFRAME_H1, 1500)
            if df_m5 is None or df_m15 is None:
                print(f"  [OMITIDO] {sym}: historial insuficiente")
                continue

            tick = mt5.symbol_info_tick(sym)
            ask = tick.ask if (tick and tick.ask > 0) else info.ask
            bid = tick.bid if (tick and tick.bid > 0) else info.bid
            margin_min = mt5.order_calc_margin(mt5.ORDER_TYPE_BUY, sym, info.volume_min, ask) if ask > 0 else 0.0

            spec = {
                "digits": info.digits,
                "point": info.point,
                "tick_size": info.trade_tick_size,
                "tick_value": info.trade_tick_value,
                "volume_min": info.volume_min,
                "volume_step": info.volume_step,
                "volume_max": info.volume_max,
                "margin_min_lot_usd": margin_min or 0.0,
                "spread_price": max(ask - bid, info.spread * info.point),
            }

            merged = merge_htf_into_ltf(df_m5, df_m15, df_h1)
            r500 = run_backtest_symbol(sym, merged, spec, cfg, initial_balance=500.0)
            r50 = run_backtest_symbol(sym, merged, spec, cfg, initial_balance=50.0)
            results_500.append(r500)
            results_50.append(r50)

            print(
                f"  {sym:<12} | Velas: {r500['bars_m5']:<5} | Trades: {r500['total_trades']:<3} | "
                f"WR: {r500['win_rate_pct']:>5.1f}% | PF: {r500['profit_factor']:>5.2f} | "
                f"Net($500): ${r500['net_profit_usd']:>+7.2f} ({r500['return_pct']:>+6.2f}%) | "
                f"MaxDD: {r500['max_drawdown_pct']:>5.2f}% | Net($50): ${r50['net_profit_usd']:>+6.2f} ({r50['total_trades']}t)"
            )

        out = {
            "config": cfg.__dict__,
            "results_500": sorted(results_500, key=lambda x: x["profit_factor"], reverse=True),
            "results_50": sorted(results_50, key=lambda x: x["profit_factor"], reverse=True),
        }
        out_path = Path(__file__).parent / "backtest_report.json"
        out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nReporte guardado en: {out_path}")
    finally:
        mt5.shutdown()


if __name__ == "__main__":
    main()
