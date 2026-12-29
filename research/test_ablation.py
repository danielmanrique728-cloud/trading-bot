"""Ablación individual de cada regla aprendida de AMZN para aplicar SOLO las que mejoran IS y OOS."""
from __future__ import annotations
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine_strategy import get_sector, prepare_mtf_features
from research.benchmark_hardening import load_df, precompute_regime_arrays
from research.unified_backtester import run_monte_carlo_stress
from strategy import calculate_position_size

CACHE_DIR = ROOT / "data_cache"
SYMS_14 = [".USTECHCash", ".US500Cash", ".US30Cash", "BTCUSD", "ETHUSD", "XAUUSD", "EURUSD", "USDJPY", "NVDA", "AAPL", "GOOGL", "AMZN", "ORCL", "INTC"]


def run_one(skip_first_stock_bar: bool, no_giant: bool, wick_max: float, check_room: bool, period: str) -> dict:
    specs = json.loads((CACHE_DIR / "specs.json").read_text(encoding="utf-8"))
    sub_dfs = {}
    all_times = set()

    for sym in SYMS_14:
        if sym not in specs:
            continue
        dl = load_df(sym, "M15")
        dh = load_df(sym, "H1")
        if dl is None or dh is None or len(dl) < 500:
            continue
        feat = prepare_mtf_features(dl, dh)
        rm, at_ok = precompute_regime_arrays(feat)
        feat["reg_rm"] = rm
        feat["reg_trend"] = at_ok
        feat["res16"] = feat["high"].rolling(16).max().shift(1)
        feat["sup16"] = feat["low"].rolling(16).min().shift(1)

        split = int(len(feat) * 0.60)
        sub = feat.iloc[205:split].copy() if period == "IS" else feat.iloc[split:].copy()

        o, h, l, c = sub["open"].to_numpy(), sub["high"].to_numpy(), sub["low"].to_numpy(), sub["close"].to_numpy()
        atr = sub["atr"].to_numpy()
        e10, e20 = sub["ema10"].to_numpy(), sub["ema20"].to_numpy()
        rsi, rvol = sub["rsi"].to_numpy(), sub["rvol"].to_numpy()
        macd_h = sub["macd_hist"].to_numpy()
        vwap = sub["vwap"].to_numpy()
        h_e20, h_e50, h_e200 = sub["h_ema20"].to_numpy(), sub["h_ema50"].to_numpy(), sub["h_ema200"].to_numpy()
        h_adx, h_cl = sub["h_adx"].to_numpy(), sub["h_close"].to_numpy()
        res16, sup16 = sub["res16"].to_numpy(), sub["sup16"].to_numpy()
        prev_macd = np.roll(macd_h, 1)

        bull_s = (h_e20 > h_e50) & (h_cl > h_e50) & (h_e50 > h_e200)
        bear_s = (h_e20 < h_e50) & (h_cl < h_e50) & (h_e50 < h_e200)

        sec = get_sector(sym, specs[sym].get("path", ""))
        is_stock = sec == "stock"

        buy = bull_s & (h_adx >= 22) & (c > vwap) & ((l <= vwap + 0.3 * atr) | (l <= e20)) & (c > e10) & (c > o) & (macd_h > prev_macd) & (rsi >= 46) & (rsi <= 64) & (rvol >= 1.1)
        sell = np.zeros(len(sub), dtype=bool)
        if not is_stock:
            sell = bear_s & (h_adx >= 22) & (c < vwap) & ((h >= vwap - 0.3 * atr) | (h >= e20)) & (c < e10) & (c < o) & (macd_h < prev_macd) & (rsi >= 36) & (rsi <= 54) & (rvol >= 1.1)

        hours = sub["time"].dt.hour.to_numpy()
        mins = sub["time"].dt.minute.to_numpy()
        if sec == "stock":
            sess_ok = (hours >= 16) & (hours <= 22)
            if skip_first_stock_bar:
                # Evitar SOLO los primeros 15-30 min de apertura NY (16:30 y 16:45 MT5)
                sess_ok &= ~((hours == 16) & (mins <= 30))
            buy &= sess_ok
        elif sec != "crypto":
            sess_ok = (hours >= 9) & (hours <= 21)
            buy &= sess_ok
            sell &= sess_ok

        rng = np.maximum(h - l, 1e-9)
        if no_giant:
            buy &= (rng <= 2.3 * atr)
            sell &= (rng <= 2.3 * atr)
        if wick_max < 1.0:
            buy &= ((h - c) / rng) <= wick_max
            sell &= ((c - l) / rng) <= wick_max
        if check_room:
            buy &= np.isnan(res16) | ((res16 - c) >= 0.4 * atr) | (c > res16)
            sell &= np.isnan(sup16) | ((c - sup16) >= 0.4 * atr) | (c < sup16)

        sig = np.zeros(len(sub), dtype=np.int8)
        sig[np.nan_to_num(buy, nan=False)] = 1
        sig[np.nan_to_num(sell, nan=False)] = -1
        sig[0] = 0
        sub["sig"] = sig

        sdict = {r.time: (r.high, r.low, r.close, r.atr, getattr(r, "spread", 0), r.sig, r.reg_rm, r.reg_trend) for r in sub.itertuples(index=False)}
        sub_dfs[sym] = sdict
        all_times.update(sdict.keys())

    timeline = sorted(all_times)
    bal = 500.0
    peak = 500.0
    max_dd = 0.0
    open_pos = {}
    trades = []
    last_exit = {}

    for ts in timeline:
        for sym in list(open_pos.keys()):
            bar = sub_dfs[sym].get(ts)
            if bar is None:
                continue
            hi, lo, cl, _, _, _, _, _ = bar
            p = open_pos[sym]
            p["bars"] += 1
            ex = None
            if p["dir"] == 1:
                if lo <= p["sl"]: ex = p["sl"]
                elif hi >= p["tp"]: ex = p["tp"]
                elif p["bars"] >= 32: ex = cl
            else:
                if hi >= p["sl"]: ex = p["sl"]
                elif lo <= p["tp"]: ex = p["tp"]
                elif p["bars"] >= 32: ex = cl
            if ex is not None:
                sp_spec = specs[sym]
                pnl_p = (ex - p["entry"]) if p["dir"] == 1 else (p["entry"] - ex - p["sp"])
                pnl_u = (pnl_p / sp_spec["tick_size"]) * sp_spec["tick_value"] * p["lots"]
                bal += pnl_u
                peak = max(peak, bal)
                max_dd = max(max_dd, (peak - bal) / peak * 100.0 if peak > 0 else 0.0)
                trades.append(round(pnl_u, 2))
                del open_pos[sym]
                last_exit[sym] = ts

        if len(open_pos) >= 3:
            continue
        buckets = {}
        for s in open_pos:
            b = get_sector(s, specs[s].get("path", ""))
            buckets[b] = buckets.get(b, 0) + 1
        for sym, sdict in sub_dfs.items():
            if sym in open_pos or len(open_pos) >= 3:
                continue
            bar = sdict.get(ts)
            if bar is None: continue
            hi, lo, cl, atr, sp_pts, d, reg_rm, reg_trend = bar
            if d == 0 or not np.isfinite(atr) or atr <= 0 or reg_rm <= 0.0 or (not reg_trend):
                continue
            eff_risk = max(1.0 * reg_rm, 0.25)
            b = get_sector(sym, specs[sym].get("path", ""))
            if buckets.get(b, 0) >= 1: continue
            if sym in last_exit and (ts - last_exit[sym]).total_seconds() < 45 * 60: continue
            spec = specs[sym]
            sp = sp_pts * spec["point"] if sp_pts > 0 else spec["spread_price"]
            if sp <= 0: sp = spec["spread_price"]
            sl_d = atr * 2.0
            if sp / sl_d > 0.15: continue
            lots, _ = calculate_position_size(bal, eff_risk, sl_d, spec["tick_size"], spec["tick_value"], spec["volume_min"], spec["volume_step"], spec["volume_max"], spec["margin_min_lot_usd"])
            if lots <= 0: continue
            tp_d = atr * 3.0
            entry = (cl + sp) if d == 1 else cl
            sl = (entry - sl_d) if d == 1 else (entry + sl_d)
            tp = (entry + tp_d) if d == 1 else (entry - tp_d)
            open_pos[sym] = {"dir": int(d), "entry": entry, "sl": sl, "tp": tp, "lots": lots, "sp": sp, "bars": 0}
            buckets[b] = buckets.get(b, 0) + 1

    n = len(trades)
    wins = [x for x in trades if x > 0]
    losses = [x for x in trades if x < 0]
    pf = round(sum(wins) / abs(sum(losses)), 2) if losses else 0.0
    wr = round(len(wins) / n * 100.0, 1) if n else 0.0
    net = round(bal - 500.0, 2)
    mc = run_monte_carlo_stress(trades, initial_balance=500.0, iterations=500)
    return {"n": n, "wr": wr, "pf": pf, "net": net, "dd": round(max_dd, 2), "mc95": mc["p95_max_dd_pct"]}


def main():
    cases = [
        ("0. Base actual (sin filtros nuevos)", False, False, 1.0, False),
        ("1. Solo Skip 1ra vela NY (16:30)", True, False, 1.0, False),
        ("2. Solo Anti-Vela Gigante (<=2.3 ATR)", False, True, 1.0, False),
        ("3. Solo Anti-Mecha (<=0.35)", False, False, 0.35, False),
        ("4. Solo Espacio Libre Resistencia", False, False, 1.0, True),
        ("5. Skip 1ra vela NY + Anti-Vela Gigante", True, True, 1.0, False),
        ("6. Skip 1ra vela NY + Anti-Vela + Mecha<=0.38", True, True, 0.38, False),
    ]
    for lbl, a, b, c, d in cases:
        ris = run_one(a, b, c, d, "IS")
        roos = run_one(a, b, c, d, "OOS")
        print(
            f"{lbl:<46} | IS: ${ris['net']:>+7.2f} ({ris['n']:>2}t, PF {ris['pf']:>4.2f}, DD {ris['dd']:>4.1f}%) | "
            f"OOS: ${roos['net']:>+7.2f} ({roos['n']:>2}t, WR {roos['wr']:>4.1f}%, PF {roos['pf']:>4.2f}, DD {roos['dd']:>4.1f}%, MC95 {roos['mc95']:>4.1f}%)"
        )


if __name__ == "__main__":
    main()
