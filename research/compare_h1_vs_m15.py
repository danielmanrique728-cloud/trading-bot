"""
Comparativa científica cara a cara:
  Estrategia Actual (H1/H4) vs. Variantes Intradía Rápido (M15/H1 en activos de spread mínimo)
Evaluación estricta In-Sample (60%) y Out-Of-Sample (40%), midiendo también:
- Duración promedio de cada operación (en horas)
- Operaciones por semana
- Ganancia media, pérdida media, Win Rate, Profit Factor, Max Drawdown
- Resultados en $500 (Demo) y $50 (futura cuenta Real)
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

from research_v2 import build_features, load_tf
from strategy import calculate_position_size, compute_intraday_vwap

CACHE_DIR = Path(__file__).parent / "data_cache"

WATCHLIST_H1 = [
    "BTCUSD", "ETHUSD", ".USTECHCash", ".US500Cash",
    "NVDA", "AAPL", "GOOGL", "AMZN", "MSFT", "CSCO", "ORCL", "KO", "PYPL", "BAC", "INTC",
]

WATCHLIST_M15_TIGHT = [
    ".USTECHCash", ".US500Cash", ".US30Cash",
    "BTCUSD", "ETHUSD", "XAUUSD", "EURUSD", "USDJPY",
]


def get_bucket(sym: str, path: str) -> str:
    p = (path or "").lower()
    if "crypto" in p or sym.startswith(("BTC", "ETH")):
        return "crypto"
    if "indices" in p or sym.startswith("."):
        return "index"
    if "forex" in p or sym in ("EURUSD", "GBPUSD", "USDJPY"):
        return "forex"
    if "metal" in p or sym.startswith("XAU"):
        return "metal"
    return "stock"


def run_eval(
    label: str,
    symbols: list[str],
    ltf: str,
    htf: str,
    setup_mode: str,  # "SQUEEZE_BRK20" | "PULLBACK" | "M15_SCALP_VWAP"
    sl_m: float,
    tp_m: float,
    max_hold_bars: int,
    session_filter: bool = False,
    balance_init: float = 500.0,
    risk_pct: float = 1.0,
) -> dict:
    specs = json.loads((CACHE_DIR / "specs.json").read_text(encoding="utf-8"))
    bar_minutes = 15 if ltf == "M15" else 60
    res_periods = {}

    for period in ("IS", "OOS"):
        sub_dfs = {}
        all_times = set()

        for sym in symbols:
            if sym not in specs:
                continue
            dl = load_tf(sym, ltf)
            dh = load_tf(sym, htf)
            if dl is None or dh is None or len(dl) < 500:
                continue
            feat = build_features(dl, dh)
            feat["vwap"] = compute_intraday_vwap(feat)
            split = int(len(feat) * 0.60)
            sub = feat.iloc[205:split].copy() if period == "IS" else feat.iloc[split:].copy()

            o, h, l, c = sub["open"].to_numpy(), sub["high"].to_numpy(), sub["low"].to_numpy(), sub["close"].to_numpy()
            atr = sub["atr"].to_numpy()
            e10, e20 = sub["ema10"].to_numpy(), sub["ema20"].to_numpy()
            rsi, rvol = sub["rsi"].to_numpy(), sub["rvol"].to_numpy()
            macd_h = sub["macd_hist"].to_numpy()
            was_sq = sub["was_squeeze"].to_numpy()
            d20_hi, d20_lo = sub["don20_hi"].to_numpy(), sub["don20_lo"].to_numpy()
            vwap = sub["vwap"].to_numpy()
            h_e20, h_e50, h_e200 = sub["h_ema20"].to_numpy(), sub["h_ema50"].to_numpy(), sub["h_ema200"].to_numpy()
            h_adx, h_cl = sub["h_adx"].to_numpy(), sub["h_close"].to_numpy()

            prev_c, prev_l, prev_h = np.roll(c, 1), np.roll(l, 1), np.roll(h, 1)
            prev_e20, prev_macd = np.roll(e20, 1), np.roll(macd_h, 1)
            prev_d20_hi, prev_d20_lo = np.roll(d20_hi, 1), np.roll(d20_lo, 1)

            bull_m = (h_e20 > h_e50) & (h_cl > h_e50)
            bull_s = bull_m & (h_e50 > h_e200)
            bear_m = (h_e20 < h_e50) & (h_cl < h_e50)
            bear_s = bear_m & (h_e50 < h_e200)

            is_stock = "Stocks" in specs[sym].get("path", "")
            buy = np.zeros(len(sub), dtype=bool)
            sell = np.zeros(len(sub), dtype=bool)

            if setup_mode == "SQUEEZE_BRK20":
                buy |= bull_m & was_sq & (c > e20) & (c > o) & ((c - o) >= 0.4 * atr) & (macd_h > 0) & (macd_h > prev_macd) & (rvol >= 1.15) & (rsi <= 70)
                buy |= bull_m & (h_adx >= 18) & (prev_c <= prev_d20_hi) & (c > d20_hi) & (macd_h > 0) & (rvol >= 1.1) & (rsi >= 52) & (rsi <= 74)
                if not is_stock:
                    sell |= bear_m & was_sq & (c < e20) & (c < o) & ((o - c) >= 0.4 * atr) & (macd_h < 0) & (macd_h < prev_macd) & (rvol >= 1.15) & (rsi >= 30)
                    sell |= bear_m & (h_adx >= 18) & (prev_c >= prev_d20_lo) & (c < d20_lo) & (macd_h < 0) & (rvol >= 1.1) & (rsi >= 26) & (rsi <= 48)
            elif setup_mode == "PULLBACK":
                buy |= bull_s & (h_adx >= 22) & ((l <= e20) | (prev_l <= prev_e20)) & (c > e10) & (c > o) & (macd_h > prev_macd) & (rsi >= 48) & (rsi <= 66) & (rvol >= 1.0)
                if not is_stock:
                    sell |= bear_s & (h_adx >= 22) & ((h >= e20) | (prev_h >= prev_e20)) & (c < e10) & (c < o) & (macd_h < prev_macd) & (rsi >= 34) & (rsi <= 52) & (rvol >= 1.0)
            elif setup_mode == "M15_SCALP_VWAP":
                # Filtro de liquidez y rebote limpio en VWAP/EMA20 a favor de tendencia H1 fuerte
                buy |= bull_s & (h_adx >= 22) & (c > vwap) & ((l <= vwap + 0.3 * atr) | (l <= e20)) & (c > e10) & (c > o) & (macd_h > prev_macd) & (rsi >= 46) & (rsi <= 64) & (rvol >= 1.1)
                if not is_stock:
                    sell |= bear_s & (h_adx >= 22) & (c < vwap) & ((h >= vwap - 0.3 * atr) | (h >= e20)) & (c < e10) & (c < o) & (macd_h < prev_macd) & (rsi >= 36) & (rsi <= 54) & (rvol >= 1.1)

            if session_filter and get_bucket(sym, specs[sym].get("path", "")) != "crypto":
                hours = sub["time"].dt.hour.to_numpy()
                # Horas líquidas Londres + NY (08:00 - 20:00 server/UTC)
                sess_ok = (hours >= 9) & (hours <= 20)
                buy &= sess_ok
                sell &= sess_ok

            sig = np.zeros(len(sub), dtype=np.int8)
            sig[np.nan_to_num(buy, nan=False)] = 1
            sig[np.nan_to_num(sell, nan=False)] = -1
            sig[0] = 0
            sub["sig"] = sig
            sub_dict = {r.time: (r.high, r.low, r.close, r.atr, getattr(r, "spread", 0), r.sig) for r in sub.itertuples(index=False)}
            sub_dfs[sym] = sub_dict
            all_times.update(sub_dict.keys())

        timeline = sorted(all_times)
        bal = balance_init
        peak = bal
        max_dd = 0.0
        open_pos = {}
        trades = []
        durations_h = []
        last_exit = {}

        for ts in timeline:
            for sym in list(open_pos.keys()):
                bar = sub_dfs[sym].get(ts)
                if bar is None:
                    continue
                hi, lo, cl, _, _, _ = bar
                p = open_pos[sym]
                p["bars"] += 1
                ex = None
                if p["dir"] == 1:
                    if lo <= p["sl"]:
                        ex = p["sl"]
                    elif hi >= p["tp"]:
                        ex = p["tp"]
                    elif p["bars"] >= max_hold_bars:
                        ex = cl
                else:
                    if hi >= p["sl"]:
                        ex = p["sl"]
                    elif lo <= p["tp"]:
                        ex = p["tp"]
                    elif p["bars"] >= max_hold_bars:
                        ex = cl
                if ex is not None:
                    sp_spec = specs[sym]
                    pnl_p = (ex - p["entry"]) if p["dir"] == 1 else (p["entry"] - ex - p["sp"])
                    pnl_u = (pnl_p / sp_spec["tick_size"]) * sp_spec["tick_value"] * p["lots"]
                    bal += pnl_u
                    peak = max(peak, bal)
                    max_dd = max(max_dd, (peak - bal) / peak * 100.0 if peak > 0 else 0.0)
                    trades.append(pnl_u)
                    durations_h.append((p["bars"] * bar_minutes) / 60.0)
                    del open_pos[sym]
                    last_exit[sym] = ts

            if len(open_pos) >= 3:
                continue

            buckets_used = {}
            for s in open_pos:
                b = get_bucket(s, specs[s].get("path", ""))
                buckets_used[b] = buckets_used.get(b, 0) + 1

            for sym, sdict in sub_dfs.items():
                if sym in open_pos or len(open_pos) >= 3:
                    continue
                bar = sdict.get(ts)
                if bar is None:
                    continue
                hi, lo, cl, atr, sp_pts, d = bar
                if d == 0 or not np.isfinite(atr) or atr <= 0:
                    continue
                b = get_bucket(sym, specs[sym].get("path", ""))
                if buckets_used.get(b, 0) >= 1:
                    continue
                cooldown_sec = (3 * bar_minutes) * 60
                if sym in last_exit and (ts - last_exit[sym]).total_seconds() < cooldown_sec:
                    continue
                spec = specs[sym]
                sp = sp_pts * spec["point"] if sp_pts > 0 else spec["spread_price"]
                if sp <= 0:
                    sp = spec["spread_price"]
                sl_d = atr * sl_m
                if sp / sl_d > 0.15:
                    continue
                lots, _ = calculate_position_size(
                    bal, risk_pct, sl_d, spec["tick_size"], spec["tick_value"],
                    spec["volume_min"], spec["volume_step"], spec["volume_max"], spec["margin_min_lot_usd"]
                )
                if lots <= 0:
                    continue
                tp_d = atr * tp_m
                entry = (cl + sp) if d == 1 else cl
                sl = (entry - sl_d) if d == 1 else (entry + sl_d)
                tp = (entry + tp_d) if d == 1 else (entry - tp_d)
                open_pos[sym] = {"dir": int(d), "entry": entry, "sl": sl, "tp": tp, "lots": lots, "sp": sp, "bars": 0}
                buckets_used[b] = buckets_used.get(b, 0) + 1

        days_span = max((timeline[-1] - timeline[0]).total_seconds() / 86400.0, 1.0) if len(timeline) >= 2 else 1.0
        weeks = days_span / 7.0
        n = len(trades)
        wins = [x for x in trades if x > 0]
        losses = [x for x in trades if x < 0]
        gp = sum(wins)
        gl = abs(sum(losses))
        pf = gp / gl if gl > 0 else 0.0
        wr = len(wins) / n * 100.0 if n else 0.0
        net = bal - balance_init
        avg_dur = float(np.mean(durations_h)) if durations_h else 0.0
        avg_win = gp / len(wins) if wins else 0.0
        avg_loss = -gl / len(losses) if losses else 0.0
        res_periods[period] = {
            "days": round(days_span, 1),
            "trades": n,
            "trades_per_week": round(n / weeks, 1),
            "avg_hours": round(avg_dur, 1),
            "wr": round(wr, 1),
            "pf": round(pf, 2),
            "net": round(net, 2),
            "ret_pct": round(net / balance_init * 100.0, 2),
            "dd": round(max_dd, 2),
            "avg_win": round(avg_win, 2),
            "avg_loss": round(avg_loss, 2),
        }

    print(f"\n--- {label} (Capital ${balance_init:.0f}) ---")
    for p in ("IS", "OOS"):
        r = res_periods[p]
        print(
            f"  [{p:<3}] {r['days']:>5.1f}d | {r['trades']:>3}t ({r['trades_per_week']:>4.1f}/sem) | "
            f"Duración med: {r['avg_hours']:>4.1f}h | WR: {r['wr']:>5.1f}% | PF: {r['pf']:>4.2f} | "
            f"Net: ${r['net']:>+7.2f} ({r['ret_pct']:>+6.2f}%) | MaxDD: {r['dd']:>5.2f}% | "
            f"AvgWin: ${r['avg_win']:+.2f} / AvgLoss: ${r['avg_loss']:+.2f}"
        )
    return res_periods


def main():
    print("================ COMPARATIVA CARA A CARA: H1 ACTUAL VS M15 RÁPIDO ================")
    # 1. H1 Actuales
    run_eval("1. ACTUAL H1/H4 — Squeeze + Ruptura (15 activos)", WATCHLIST_H1, "H1", "H4", "SQUEEZE_BRK20", 2.0, 3.4, 50, False, 500.0, 1.0)
    run_eval("2. ACTUAL H1/H4 — Pullback Institucional (15 activos)", WATCHLIST_H1, "H1", "H4", "PULLBACK", 2.0, 3.4, 50, False, 500.0, 1.0)

    # 2. M15 Intradía Rápido (spread mínimo)
    run_eval("3. M15/H1 — Squeeze + Ruptura (8 activos spread mínimo)", WATCHLIST_M15_TIGHT, "M15", "H1", "SQUEEZE_BRK20", 2.0, 3.2, 32, True, 500.0, 1.0)
    run_eval("4. M15/H1 — Pullback + VWAP (8 activos spread mínimo)", WATCHLIST_M15_TIGHT, "M15", "H1", "M15_SCALP_VWAP", 2.0, 3.0, 32, True, 500.0, 1.0)
    run_eval("5. M15/H1 — Micro-Scalp rápido (SL 2.0 / TP 1.6 alta WR)", WATCHLIST_M15_TIGHT, "M15", "H1", "M15_SCALP_VWAP", 2.0, 1.6, 24, True, 500.0, 1.0)
    run_eval("6. M15/H1 — Squeeze + Ruptura Micro (SL 1.8 / TP 2.0)", WATCHLIST_M15_TIGHT, "M15", "H1", "SQUEEZE_BRK20", 1.8, 2.0, 24, True, 500.0, 1.0)

    print("\n================ PRUEBA CON FUTURO CAPITAL REAL ($50) ================")
    run_eval("H1 ACTUAL — Squeeze + Ruptura ($50)", WATCHLIST_H1, "H1", "H4", "SQUEEZE_BRK20", 2.0, 3.4, 50, False, 50.0, 1.5)
    run_eval("M15 RÁPIDO — Squeeze + Ruptura ($50)", WATCHLIST_M15_TIGHT, "M15", "H1", "SQUEEZE_BRK20", 2.0, 3.2, 32, True, 50.0, 1.5)
    run_eval("M15 RÁPIDO — Pullback + VWAP ($50)", WATCHLIST_M15_TIGHT, "M15", "H1", "M15_SCALP_VWAP", 2.0, 3.0, 32, True, 50.0, 1.5)


if __name__ == "__main__":
    main()
