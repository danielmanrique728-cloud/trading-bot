"""
Backtester Científico Unificado con Walk-Forward y Monte Carlo.
A diferencia de los scripts antiguos de research/, este motor:
  1) Usa EXACTAMENTE el mismo motor de features y señales de producción (`engine_strategy.py`)
     y el mismo detector de régimen (`regime_detector.py`).
  2) Simula costos reales: spread + slippage + comisión por lote + swap nocturno.
  3) Simula la gestión activa real: Breakeven (+1.0R) y Trailing Stop monotónico (+1.5R).
  4) Evalúa Walk-Forward (múltiples ventanas consecutivas) + Stress Test Monte Carlo (500 permutaciones)
     para calcular el Drawdown al percentil 95 (peor escenario estadístico).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
import sys
from typing import Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine_strategy import STRATEGY_PROFILES, analyze_symbol_snapshot, prepare_mtf_features
from regime_detector import detect_market_regime


@dataclass
class BacktestCosts:
    commission_per_lot_usd: float = 7.0
    slippage_bps: float = 1.5
    swap_per_night_usd: float = 0.25


def run_unified_backtest(
    symbol: str,
    df_ltf: pd.DataFrame,
    df_htf: pd.DataFrame,
    spec: dict,
    profile_key: str = "m15_pullback_vwap",
    initial_balance: float = 500.0,
    risk_pct: float = 1.0,
    costs: Optional[BacktestCosts] = None,
    enable_breakeven: bool = True,
    enable_trailing: bool = True,
    use_regime_filter: bool = True,
    daily_max_loss_pct: float = 3.0,
    max_consec_losses: int = 3,
    start_idx: int = 215,
    end_idx: Optional[int] = None,
) -> dict:
    costs = costs or BacktestCosts()
    feat = prepare_mtf_features(df_ltf, df_htf)
    n_bars = len(feat)
    stop_i = min(end_idx or (n_bars - 1), n_bars - 1)
    if stop_i <= start_idx + 10:
        return {"symbol": symbol, "trades": [], "summary": {"total_trades": 0, "roi_pct": 0.0}}

    balance = float(initial_balance)
    peak = balance
    max_dd = 0.0
    trades = []
    pos = None

    cur_day = None
    day_pnl = 0.0
    day_consec = 0
    day_locked = False

    tick_size = float(spec["tick_size"])
    tick_value = float(spec["tick_value"])
    spread_price = max(float(spec["ask"]) - float(spec["bid"]), float(spec.get("point", 0.0001)) * 2)

    for i in range(start_idx, stop_i):
        row = feat.iloc[i]
        bar_day = pd.Timestamp(row["time"]).date()
        if cur_day != bar_day:
            cur_day = bar_day
            day_pnl = 0.0
            day_consec = 0
            day_locked = False

        # 1) Gestionar posición abierta en la vela i
        if pos is not None:
            hi, lo = float(row["high"]), float(row["low"])
            exit_price = None
            reason = None

            if pos["direction"] == "BUY":
                if lo <= pos["sl"]:
                    exit_price = pos["sl"]
                    reason = pos["sl_tag"]
                elif hi >= pos["tp"]:
                    exit_price = pos["tp"]
                    reason = "TP"
                else:
                    profit_r = (hi - pos["entry"]) / pos["init_r"]
                    if enable_breakeven and not pos["be_done"] and profit_r >= 1.0:
                        be_sl = pos["entry"] + 0.08 * pos["init_r"]
                        if be_sl > pos["sl"]:
                            pos["sl"] = be_sl
                            pos["be_done"] = True
                            pos["sl_tag"] = "BE"
                    if enable_trailing and profit_r >= 1.5:
                        cand_sl = hi - 0.8 * pos["init_r"]
                        if cand_sl > pos["entry"] and (cand_sl - pos["sl"]) >= 0.2 * pos["init_r"]:
                            pos["sl"] = cand_sl
                            pos["sl_tag"] = "TRAIL"
            else:
                if hi >= pos["sl"]:
                    exit_price = pos["sl"]
                    reason = pos["sl_tag"]
                elif lo <= pos["tp"]:
                    exit_price = pos["tp"]
                    reason = "TP"
                else:
                    profit_r = (pos["entry"] - lo) / pos["init_r"]
                    if enable_breakeven and not pos["be_done"] and profit_r >= 1.0:
                        be_sl = pos["entry"] - 0.08 * pos["init_r"]
                        if be_sl < pos["sl"]:
                            pos["sl"] = be_sl
                            pos["be_done"] = True
                            pos["sl_tag"] = "BE"
                    if enable_trailing and profit_r >= 1.5:
                        cand_sl = lo + 0.8 * pos["init_r"]
                        if cand_sl < pos["entry"] and (pos["sl"] - cand_sl) >= 0.2 * pos["init_r"]:
                            pos["sl"] = cand_sl
                            pos["sl_tag"] = "TRAIL"

            if exit_price is not None:
                raw_diff = (exit_price - pos["entry"]) if pos["direction"] == "BUY" else (pos["entry"] - exit_price)
                gross = (raw_diff / tick_size) * tick_value * pos["lots"]
                nights = max(0, (bar_day - pos["entry_day"]).days)
                comm = costs.commission_per_lot_usd * pos["lots"]
                swap = costs.swap_per_night_usd * nights
                net = round(gross - comm - swap, 2)

                balance = round(balance + net, 2)
                peak = max(peak, balance)
                dd = ((peak - balance) / peak) * 100.0 if peak > 0 else 0.0
                max_dd = max(max_dd, dd)

                day_pnl += net
                if net < 0:
                    day_consec += 1
                elif net > 0:
                    day_consec = 0

                if (day_pnl < 0 and abs(day_pnl) / max(balance, 1.0) * 100.0 >= daily_max_loss_pct) or day_consec >= max_consec_losses:
                    day_locked = True

                trades.append({
                    "entry_time": pos["entry_time"],
                    "exit_time": str(row["time"]),
                    "direction": pos["direction"],
                    "setup": pos["setup"],
                    "lots": pos["lots"],
                    "net_pnl": net,
                    "reason": reason,
                    "balance_after": balance,
                })
                pos = None
            continue

        if day_locked or balance <= 10.0:
            continue

        # 2) Evaluar señal usando el motor exacto de producción sobre slice hasta i+1 (vela cerrada = i)
        sub_ltf = df_ltf.iloc[: i + 2]
        sub_htf = df_htf[df_htf["time"] <= row["time"]]
        if len(sub_htf) < 60:
            continue

        eff_risk = risk_pct
        if use_regime_filter:
            reg = detect_market_regime(feat.iloc[: i + 2])
            if reg.risk_multiplier <= 0.0:
                continue
            eff_risk = risk_pct * reg.risk_multiplier

        bar_spec = dict(spec)
        bar_close = float(row["close"])
        bar_spec["bid"] = bar_close
        bar_spec["ask"] = bar_close + spread_price

        _, sig = analyze_symbol_snapshot(
            symbol=symbol,
            df_ltf=sub_ltf,
            df_htf=sub_htf,
            spec=bar_spec,
            balance=balance,
            risk_pct=eff_risk,
            profile_key=profile_key,
            created_at_iso=str(row["time"]),
        )
        if sig is None:
            continue

        # Ejecutar en apertura de la siguiente vela + slippage realista
        next_open = float(feat.iloc[i + 1]["open"])
        slip = next_open * (costs.slippage_bps / 10000.0)
        entry = (next_open + spread_price + slip) if sig.direction == "BUY" else (next_open - slip)
        sl_dist = abs(sig.entry_price - sig.stop_loss)
        tp_dist = abs(sig.take_profit - sig.entry_price)
        if sl_dist <= 0:
            continue

        pos = {
            "direction": sig.direction,
            "setup": sig.setup_name,
            "entry": entry,
            "sl": (entry - sl_dist) if sig.direction == "BUY" else (entry + sl_dist),
            "tp": (entry + tp_dist) if sig.direction == "BUY" else (entry - tp_dist),
            "init_r": sl_dist,
            "lots": sig.lot_size,
            "be_done": False,
            "sl_tag": "SL",
            "entry_time": str(feat.iloc[i + 1]["time"]),
            "entry_day": pd.Timestamp(feat.iloc[i + 1]["time"]).date(),
        }

    pnls = [t["net_pnl"] for t in trades]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p < 0]
    gross_w = sum(wins)
    gross_l = abs(sum(losses))
    pf = round(gross_w / gross_l, 2) if gross_l > 0 else (99.0 if gross_w > 0 else 0.0)

    return {
        "symbol": symbol,
        "profile": profile_key,
        "trades": trades,
        "summary": {
            "total_trades": len(trades),
            "win_rate_pct": round(len(wins) / len(trades) * 100.0, 1) if trades else 0.0,
            "net_pnl_usd": round(balance - initial_balance, 2),
            "roi_pct": round((balance - initial_balance) / initial_balance * 100.0, 2),
            "profit_factor": pf,
            "max_drawdown_pct": round(max_dd, 2),
            "final_balance": balance,
        },
    }


def run_monte_carlo_stress(trade_pnls: list[float], initial_balance: float = 500.0, iterations: int = 500, seed: int = 42) -> dict:
    """Permuta el orden de las operaciones para estimar el Drawdown p95 (estrés estadístico)."""
    if len(trade_pnls) < 5:
        return {"iterations": 0, "p50_max_dd_pct": 0.0, "p95_max_dd_pct": 0.0, "ruin_prob_pct": 0.0}

    rng = random.Random(seed)
    dds = []
    ruins = 0
    arr = list(trade_pnls)
    for _ in range(iterations):
        rng.shuffle(arr)
        bal = initial_balance
        peak = bal
        mdd = 0.0
        for p in arr:
            bal += p
            peak = max(peak, bal)
            dd = ((peak - bal) / peak) * 100.0 if peak > 0 else 0.0
            mdd = max(mdd, dd)
        dds.append(mdd)
        if bal <= initial_balance * 0.5:
            ruins += 1

    dds.sort()
    return {
        "iterations": iterations,
        "p50_max_dd_pct": round(float(np.percentile(dds, 50)), 2),
        "p95_max_dd_pct": round(float(np.percentile(dds, 95)), 2),
        "ruin_prob_pct": round((ruins / iterations) * 100.0, 2),
    }


def run_walk_forward(
    symbol: str,
    df_ltf: pd.DataFrame,
    df_htf: pd.DataFrame,
    spec: dict,
    profile_key: str = "m15_pullback_vwap",
    n_folds: int = 3,
    initial_balance: float = 500.0,
) -> dict:
    """Divide la historia en N ventanas consecutivas independientes (Walk-Forward)."""
    total_len = len(df_ltf)
    warmup = 215
    usable = total_len - warmup - 2
    if usable < n_folds * 30:
        res = run_unified_backtest(symbol, df_ltf, df_htf, spec, profile_key=profile_key, initial_balance=initial_balance)
        mc = run_monte_carlo_stress([t["net_pnl"] for t in res["trades"]], initial_balance=initial_balance)
        return {"folds": [res["summary"]], "all_trades": res["trades"], "monte_carlo": mc, "consistent_folds": 1 if res["summary"]["roi_pct"] > 0 else 0}

    fold_size = usable // n_folds
    folds = []
    all_trades = []
    for k in range(n_folds):
        s_idx = warmup + k * fold_size
        e_idx = (warmup + (k + 1) * fold_size) if k < n_folds - 1 else (total_len - 1)
        r = run_unified_backtest(
            symbol, df_ltf, df_htf, spec,
            profile_key=profile_key,
            initial_balance=initial_balance,
            start_idx=s_idx,
            end_idx=e_idx,
        )
        fold_sum = dict(r["summary"])
        fold_sum["fold"] = k + 1
        folds.append(fold_sum)
        all_trades.extend(r["trades"])

    mc = run_monte_carlo_stress([t["net_pnl"] for t in all_trades], initial_balance=initial_balance)
    pos_folds = sum(1 for f in folds if f["roi_pct"] > 0)
    return {
        "symbol": symbol,
        "profile": profile_key,
        "n_folds": n_folds,
        "consistent_folds": pos_folds,
        "folds": folds,
        "monte_carlo": mc,
        "total_trades": len(all_trades),
    }
