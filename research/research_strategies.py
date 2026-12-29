"""
Laboratorio científico ultra-rápido (vectorizado con NumPy) con validación estricta
In-Sample (60%) / Out-Of-Sample (40%) sobre historial REAL de RoboForex-Pro.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

from strategy import compute_adx, compute_atr, compute_ema, compute_intraday_vwap, compute_rsi, calculate_position_size

CACHE_DIR = Path(__file__).parent / "data_cache"


def load_tf(sym: str, tf: str) -> pd.DataFrame | None:
    p = CACHE_DIR / f"{sym}_{tf}.pkl"
    if not p.exists():
        return None
    df = pd.read_pickle(p)
    df["time"] = pd.to_datetime(df["time"], unit="s")
    return df.sort_values("time").reset_index(drop=True)


def add_features(df_ltf: pd.DataFrame, df_htf: pd.DataFrame) -> pd.DataFrame:
    df = df_ltf.copy()
    df["ema9"] = compute_ema(df["close"], 9)
    df["ema21"] = compute_ema(df["close"], 21)
    df["ema50"] = compute_ema(df["close"], 50)
    df["ema200"] = compute_ema(df["close"], 200)
    df["rsi"] = compute_rsi(df["close"], 14)
    df["rsi2"] = compute_rsi(df["close"], 2)
    df["atr"] = compute_atr(df, 14)
    df["adx"] = compute_adx(df, 14)
    df["vwap"] = compute_intraday_vwap(df)

    bb_mid = df["close"].rolling(20).mean()
    bb_std = df["close"].rolling(20).std()
    df["bb_mid"] = bb_mid
    df["bb_upper"] = bb_mid + 2.0 * bb_std
    df["bb_lower"] = bb_mid - 2.0 * bb_std

    df["don_high"] = df["high"].rolling(20).max().shift(1)
    df["don_low"] = df["low"].rolling(20).min().shift(1)
    vol_ma = df["tick_volume"].rolling(20, min_periods=5).mean().replace(0, np.nan)
    df["rvol"] = (df["tick_volume"] / vol_ma).fillna(1.0)

    htf = df_htf.copy()
    htf["h_ema20"] = compute_ema(htf["close"], 20).shift(1)
    htf["h_ema50"] = compute_ema(htf["close"], 50).shift(1)
    htf["h_ema200"] = compute_ema(htf["close"], 200).shift(1)
    htf["h_adx"] = compute_adx(htf, 14).shift(1)
    htf["h_close"] = htf["close"].shift(1)

    return pd.merge_asof(
        df,
        htf[["time", "h_ema20", "h_ema50", "h_ema200", "h_adx", "h_close"]],
        on="time",
        direction="backward",
    )


def gen_signals_vec(df: pd.DataFrame, strat_key: str) -> np.ndarray:
    """Devuelve array int8: +1 = BUY, -1 = SELL, 0 = NONE."""
    n = len(df)
    sig = np.zeros(n, dtype=np.int8)

    o = df["open"].to_numpy()
    h = df["high"].to_numpy()
    l = df["low"].to_numpy()
    c = df["close"].to_numpy()
    ema9 = df["ema9"].to_numpy()
    ema21 = df["ema21"].to_numpy()
    ema50 = df["ema50"].to_numpy()
    ema200 = df["ema200"].to_numpy()
    rsi = df["rsi"].to_numpy()
    rsi2 = df["rsi2"].to_numpy()
    atr = df["atr"].to_numpy()
    vwap = df["vwap"].to_numpy()
    bb_up = df["bb_upper"].to_numpy()
    bb_lo = df["bb_lower"].to_numpy()
    don_hi = df["don_high"].to_numpy()
    don_lo = df["don_low"].to_numpy()
    rvol = df["rvol"].to_numpy()
    h_ema20 = df["h_ema20"].to_numpy()
    h_ema50 = df["h_ema50"].to_numpy()
    h_ema200 = df["h_ema200"].to_numpy()
    h_adx = df["h_adx"].to_numpy()
    h_close = df["h_close"].to_numpy()

    prev_l = np.roll(l, 1)
    prev_h = np.roll(h, 1)
    prev_c = np.roll(c, 1)
    prev_ema21 = np.roll(ema21, 1)
    prev_rsi = np.roll(rsi, 1)
    prev_rsi2 = np.roll(rsi2, 1)
    prev_bb_lo = np.roll(bb_lo, 1)
    prev_bb_up = np.roll(bb_up, 1)
    prev_don_hi = np.roll(don_hi, 1)
    prev_don_lo = np.roll(don_lo, 1)

    if strat_key == "S1":  # Trend Pullback
        buy = (
            (h_adx >= 22) & (h_ema20 > h_ema50) & (h_close > h_ema50) & (ema21 > ema50)
            & ((l <= ema21 + 0.25 * atr) | (prev_l <= prev_ema21 + 0.25 * atr))
            & (c > o) & (c > ema9) & (rsi >= 45) & (rsi <= 64)
        )
        sell = (
            (h_adx >= 22) & (h_ema20 < h_ema50) & (h_close < h_ema50) & (ema21 < ema50)
            & ((h >= ema21 - 0.25 * atr) | (prev_h >= prev_ema21 - 0.25 * atr))
            & (c < o) & (c < ema9) & (rsi >= 36) & (rsi <= 55)
        )
    elif strat_key == "S2":  # Mean Reversion Bollinger + RSI
        buy = (
            (prev_l <= prev_bb_lo) & (c > bb_lo) & (c > o)
            & (prev_rsi <= 33) & (rsi > prev_rsi) & (h_close >= h_ema200 * 0.97)
        )
        sell = (
            (prev_h >= prev_bb_up) & (c < bb_up) & (c < o)
            & (prev_rsi >= 67) & (rsi < prev_rsi) & (h_close <= h_ema200 * 1.03)
        )
    elif strat_key == "S3":  # RSI-2 Connors Dip in H1 Trend
        buy = (
            (h_close > h_ema50) & (h_ema50 > h_ema200) & (c > ema200)
            & (prev_rsi2 < 15) & (c > o) & (c > prev_c)
        )
        sell = (
            (h_close < h_ema50) & (h_ema50 < h_ema200) & (c < ema200)
            & (prev_rsi2 > 85) & (c < o) & (c < prev_c)
        )
    elif strat_key == "S4":  # Donchian Breakout + Volume
        buy = (
            (h_ema20 > h_ema50) & (h_adx >= 20) & (rvol >= 1.25)
            & (prev_c <= prev_don_hi) & (c > don_hi) & (rsi < 72)
        )
        sell = (
            (h_ema20 < h_ema50) & (h_adx >= 20) & (rvol >= 1.25)
            & (prev_c >= prev_don_lo) & (c < don_lo) & (rsi > 28)
        )
    elif strat_key == "S5":  # Adaptive (Trending -> S3/S1 | Ranging -> S2)
        s1_b = (
            (h_adx >= 24) & (h_ema20 > h_ema50) & (h_close > h_ema50) & (ema21 > ema50)
            & ((l <= ema21 + 0.25 * atr) | (prev_l <= prev_ema21 + 0.25 * atr))
            & (c > o) & (c > ema9) & (rsi >= 45) & (rsi <= 64)
        )
        s1_s = (
            (h_adx >= 24) & (h_ema20 < h_ema50) & (h_close < h_ema50) & (ema21 < ema50)
            & ((h >= ema21 - 0.25 * atr) | (prev_h >= prev_ema21 - 0.25 * atr))
            & (c < o) & (c < ema9) & (rsi >= 36) & (rsi <= 55)
        )
        s3_b = (h_adx >= 22) & (h_close > h_ema50) & (h_ema50 > h_ema200) & (c > ema200) & (prev_rsi2 < 15) & (c > o) & (c > prev_c)
        s3_s = (h_adx >= 22) & (h_close < h_ema50) & (h_ema50 < h_ema200) & (c < ema200) & (prev_rsi2 > 85) & (c < o) & (c < prev_c)
        s2_b = (h_adx < 22) & (prev_l <= prev_bb_lo) & (c > bb_lo) & (c > o) & (prev_rsi <= 33) & (rsi > prev_rsi) & (h_close >= h_ema200 * 0.97)
        s2_s = (h_adx < 22) & (prev_h >= prev_bb_up) & (c < bb_up) & (c < o) & (prev_rsi >= 67) & (rsi < prev_rsi) & (h_close <= h_ema200 * 1.03)
        buy = s1_b | s3_b | s2_b
        sell = s1_s | s3_s | s2_s
    elif strat_key == "S6":  # VWAP + EMA200 Pullback Mean-Reversion (Institutional Scalper)
        buy = (
            (c > ema200) & (h_close > h_ema50)
            & (l <= vwap) & (c > vwap) & (c > o) & (rsi >= 40) & (rsi <= 62) & (rvol >= 1.0)
        )
        sell = (
            (c < ema200) & (h_close < h_ema50)
            & (h >= vwap) & (c < vwap) & (c < o) & (rsi >= 38) & (rsi <= 60) & (rvol >= 1.0)
        )
    else:
        return sig

    sig[np.nan_to_num(buy, nan=False)] = 1
    sig[np.nan_to_num(sell, nan=False)] = -1
    sig[:205] = 0
    return sig


def simulate_fast(
    df: pd.DataFrame,
    sigs: np.ndarray,
    spec: dict,
    start_idx: int,
    end_idx: int,
    sl_mult: float,
    tp_mult: float,
    max_hold_bars: int = 48,
    initial_balance: float = 500.0,
    risk_pct: float = 1.0,
) -> dict:
    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    closes = df["close"].to_numpy()
    atrs = df["atr"].to_numpy()
    spreads_pts = df["spread"].to_numpy() if "spread" in df.columns else np.zeros(len(df))

    point = spec["point"]
    live_spread = spec["spread_price"]
    tick_size = spec["tick_size"]
    tick_value = spec["tick_value"]
    vol_min = spec["volume_min"]
    vol_step = spec["volume_step"]
    vol_max = spec["volume_max"]
    margin_min = spec["margin_min_lot_usd"]

    balance = initial_balance
    peak = initial_balance
    max_dd = 0.0
    trades = []

    in_dir = 0
    entry = sl = tp = lots = sp_trade = 0.0
    entry_idx = 0
    last_exit = -999

    s_idx = max(start_idx, 205)
    e_idx = min(end_idx, len(df) - 1)

    for i in range(s_idx, e_idx):
        if in_dir != 0:
            hi = highs[i]
            lo = lows[i]
            cl = closes[i]
            exit_p = None
            if in_dir == 1:
                if lo <= sl:
                    exit_p = sl
                elif hi >= tp:
                    exit_p = tp
                elif (i - entry_idx) >= max_hold_bars:
                    exit_p = cl
            else:
                if hi >= sl:
                    exit_p = sl
                elif lo <= tp:
                    exit_p = tp
                elif (i - entry_idx) >= max_hold_bars:
                    exit_p = cl

            if exit_p is not None:
                pnl_p = (exit_p - entry) if in_dir == 1 else (entry - exit_p - sp_trade)
                pnl_usd = (pnl_p / tick_size) * tick_value * lots
                balance += pnl_usd
                if balance > peak:
                    peak = balance
                dd = (peak - balance) / peak * 100.0 if peak > 0 else 0.0
                if dd > max_dd:
                    max_dd = dd
                trades.append(pnl_usd)
                in_dir = 0
                last_exit = i
            continue

        if i - last_exit < 3:
            continue

        d = sigs[i]
        if d == 0:
            continue

        atr = atrs[i]
        if not np.isfinite(atr) or atr <= 0:
            continue

        sp = spreads_pts[i] * point if spreads_pts[i] > 0 else live_spread
        if sp <= 0:
            sp = live_spread

        sl_dist = atr * sl_mult
        if sp / sl_dist > 0.16:
            continue

        l_sz, _ = calculate_position_size(
            balance=balance,
            risk_pct=risk_pct,
            sl_distance_price=sl_dist,
            tick_size=tick_size,
            tick_value=tick_value,
            volume_min=vol_min,
            volume_step=vol_step,
            volume_max=vol_max,
            margin_per_min_lot=margin_min,
        )
        if l_sz <= 0:
            continue

        cl = closes[i]
        tp_dist = atr * tp_mult
        in_dir = int(d)
        lots = l_sz
        sp_trade = sp
        entry_idx = i
        if in_dir == 1:
            entry = cl + sp
            sl = entry - sl_dist
            tp = entry + tp_dist
        else:
            entry = cl
            sl = entry + sl_dist
            tp = entry - tp_dist

    n = len(trades)
    wins = [x for x in trades if x > 0]
    losses = [x for x in trades if x < 0]
    gp = sum(wins)
    gl = abs(sum(losses))
    pf = gp / gl if gl > 0 else (5.0 if gp > 0 else 0.0)
    wr = len(wins) / n * 100.0 if n > 0 else 0.0
    net = balance - initial_balance
    return {"n": n, "wr": round(wr, 1), "pf": round(pf, 2), "net": round(net, 2), "dd": round(max_dd, 2)}


STRATEGIES = [
    ("S1_Pullback_M15", "M15", "H1", "S1", 1.8, 2.7),
    ("S2_MeanRev_M15", "M15", "H1", "S2", 1.8, 2.0),
    ("S3_RSI2Dip_M15", "M15", "H1", "S3", 1.8, 2.2),
    ("S4_Breakout_M15", "M15", "H1", "S4", 2.0, 3.2),
    ("S5_Adaptive_M15", "M15", "H1", "S5", 1.8, 2.3),
    ("S6_VWAP_M15", "M15", "H1", "S6", 1.8, 2.5),
    ("S2_MeanRev_M5", "M5", "M15", "S2", 2.0, 2.2),
    ("S3_RSI2Dip_M5", "M5", "H1", "S3", 2.0, 2.4),
    ("S5_Adaptive_M5", "M5", "H1", "S5", 2.0, 2.4),
    ("S6_VWAP_M5", "M5", "H1", "S6", 1.8, 2.5),
]


def main():
    specs = json.loads((CACHE_DIR / "specs.json").read_text(encoding="utf-8"))
    # Preload & precompute features per (sym, ltf, htf) once
    feat_cache = {}
    for sym in specs:
        for ltf, htf in (("M15", "H1"), ("M5", "M15"), ("M5", "H1")):
            df_l = load_tf(sym, ltf)
            df_h = load_tf(sym, htf)
            if df_l is not None and df_h is not None and len(df_l) >= 800:
                feat_cache[(sym, ltf, htf)] = add_features(df_l, df_h)

    summary_rows = []
    for name, ltf_tf, htf_tf, skey, sl_m, tp_m in STRATEGIES:
        is_nets, oos_nets = [], []
        is_trades, oos_trades = 0, 0
        oos_pos_syms = 0
        per_sym = {}

        for sym, spec in specs.items():
            merged = feat_cache.get((sym, ltf_tf, htf_tf))
            if merged is None:
                continue
            sigs = gen_signals_vec(merged, skey)
            split = int(len(merged) * 0.60)
            r_is = simulate_fast(merged, sigs, spec, 205, split, sl_m, tp_m)
            r_oos = simulate_fast(merged, sigs, spec, split, len(merged), sl_m, tp_m)
            is_nets.append(r_is["net"])
            oos_nets.append(r_oos["net"])
            is_trades += r_is["n"]
            oos_trades += r_oos["n"]
            if r_oos["net"] > 0 and r_oos["n"] >= 3:
                oos_pos_syms += 1
            per_sym[sym] = {"IS": r_is, "OOS": r_oos}

        tot_is = round(sum(is_nets), 2)
        tot_oos = round(sum(oos_nets), 2)
        print(
            f"{name:<18} | IS: ${tot_is:>+8.2f} ({is_trades:>4}t) | "
            f"OOS: ${tot_oos:>+8.2f} ({oos_trades:>4}t) | Syms OOS>0: {oos_pos_syms}/{len(specs)}"
        )
        summary_rows.append({"name": name, "tot_is": tot_is, "tot_oos": tot_oos, "per_sym": per_sym})

    # Imprimir las 2 mejores estrategias OOS con detalle por símbolo
    for best in sorted(summary_rows, key=lambda x: x["tot_oos"], reverse=True)[:2]:
        print(f"\n=== DETALLE TOP OOS: {best['name']} (IS=${best['tot_is']:+.2f}, OOS=${best['tot_oos']:+.2f}) ===")
        for sym, res in sorted(best["per_sym"].items(), key=lambda kv: kv[1]["OOS"]["net"], reverse=True):
            r_is, r_oos = res["IS"], res["OOS"]
            print(
                f"  {sym:<12} | IS: ${r_is['net']:>+7.2f} (n={r_is['n']:>3}, WR={r_is['wr']:>4.1f}%, PF={r_is['pf']:>4.2f}) | "
                f"OOS: ${r_oos['net']:>+7.2f} (n={r_oos['n']:>3}, WR={r_oos['wr']:>4.1f}%, PF={r_oos['pf']:>4.2f}, DD={r_oos['dd']:>4.1f}%)"
            )


if __name__ == "__main__":
    main()
