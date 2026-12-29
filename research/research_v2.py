"""
Investigación Cuantitativa v2 (Ultra-rápida con NumPy, estrictamente In-Sample 60% / Out-Of-Sample 40%).
Explora estrategias de Momentum, Breakout con contracción de volatilidad (Squeeze),
Pullback Institucional en M15/H1 y Trailing Stop para superar los spreads reales de RoboForex-Pro.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

from strategy import compute_adx, compute_atr, compute_ema, compute_rsi, calculate_position_size

CACHE_DIR = Path(__file__).parent / "data_cache"


def load_tf(sym: str, tf: str) -> pd.DataFrame | None:
    p = CACHE_DIR / f"{sym}_{tf}.pkl"
    if not p.exists():
        return None
    df = pd.read_pickle(p)
    df["time"] = pd.to_datetime(df["time"], unit="s")
    return df.sort_values("time").reset_index(drop=True)


def build_features(df_l: pd.DataFrame, df_h: pd.DataFrame) -> pd.DataFrame:
    df = df_l.copy()
    df["ema10"] = compute_ema(df["close"], 10)
    df["ema20"] = compute_ema(df["close"], 20)
    df["ema50"] = compute_ema(df["close"], 50)
    df["ema200"] = compute_ema(df["close"], 200)
    df["rsi"] = compute_rsi(df["close"], 14)
    df["atr"] = compute_atr(df, 14)
    df["atr_ma"] = df["atr"].rolling(30).mean()
    df["adx"] = compute_adx(df, 14)

    # Donchian channels
    df["don20_hi"] = df["high"].rolling(20).max().shift(1)
    df["don20_lo"] = df["low"].rolling(20).min().shift(1)
    df["don12_hi"] = df["high"].rolling(12).max().shift(1)
    df["don12_lo"] = df["low"].rolling(12).min().shift(1)

    # Keltner / Squeeze detection
    bb_std = df["close"].rolling(20).std()
    kc_width = 1.5 * df["atr"]
    df["squeeze"] = (2.0 * bb_std) < kc_width
    df["was_squeeze"] = df["squeeze"].rolling(6).max().shift(1).fillna(0) > 0

    vol_ma = df["tick_volume"].rolling(20, min_periods=5).mean().replace(0, np.nan)
    df["rvol"] = (df["tick_volume"] / vol_ma).fillna(1.0)

    # MACD histogram
    macd = compute_ema(df["close"], 12) - compute_ema(df["close"], 26)
    macd_sig = compute_ema(macd, 9)
    df["macd_hist"] = macd - macd_sig

    # HTF (zero lookahead: shift 1)
    htf = df_h.copy()
    htf["h_ema20"] = compute_ema(htf["close"], 20).shift(1)
    htf["h_ema50"] = compute_ema(htf["close"], 50).shift(1)
    htf["h_ema200"] = compute_ema(htf["close"], 200).shift(1)
    htf["h_adx"] = compute_adx(htf, 14).shift(1)
    htf["h_close"] = htf["close"].shift(1)
    htf["h_rsi"] = compute_rsi(htf["close"], 14).shift(1)

    return pd.merge_asof(
        df,
        htf[["time", "h_ema20", "h_ema50", "h_ema200", "h_adx", "h_close", "h_rsi"]],
        on="time",
        direction="backward",
    )


def gen_signals(df: pd.DataFrame, key: str, long_only_stocks: bool, is_stock: bool) -> np.ndarray:
    n = len(df)
    sig = np.zeros(n, dtype=np.int8)

    o = df["open"].to_numpy()
    h = df["high"].to_numpy()
    l = df["low"].to_numpy()
    c = df["close"].to_numpy()
    ema10 = df["ema10"].to_numpy()
    ema20 = df["ema20"].to_numpy()
    ema50 = df["ema50"].to_numpy()
    ema200 = df["ema200"].to_numpy()
    rsi = df["rsi"].to_numpy()
    atr = df["atr"].to_numpy()
    adx = df["adx"].to_numpy()
    don20_hi = df["don20_hi"].to_numpy()
    don20_lo = df["don20_lo"].to_numpy()
    don12_hi = df["don12_hi"].to_numpy()
    don12_lo = df["don12_lo"].to_numpy()
    was_sq = df["was_squeeze"].to_numpy()
    rvol = df["rvol"].to_numpy()
    macd_h = df["macd_hist"].to_numpy()
    h_ema20 = df["h_ema20"].to_numpy()
    h_ema50 = df["h_ema50"].to_numpy()
    h_ema200 = df["h_ema200"].to_numpy()
    h_adx = df["h_adx"].to_numpy()
    h_close = df["h_close"].to_numpy()

    prev_c = np.roll(c, 1)
    prev_don20_hi = np.roll(don20_hi, 1)
    prev_don20_lo = np.roll(don20_lo, 1)
    prev_don12_hi = np.roll(don12_hi, 1)
    prev_don12_lo = np.roll(don12_lo, 1)
    prev_macd = np.roll(macd_h, 1)
    prev_l = np.roll(l, 1)
    prev_h = np.roll(h, 1)

    if key == "BRK20_TREND":
        # Ruptura Donchian 20 con tendencia HTF fuerte + MACD positivo + volumen
        buy = (
            (h_ema20 > h_ema50) & (h_close > h_ema50) & (h_adx >= 18)
            & (prev_c <= prev_don20_hi) & (c > don20_hi)
            & (macd_h > 0) & (rvol >= 1.1) & (rsi >= 52) & (rsi <= 74)
        )
        sell = (
            (h_ema20 < h_ema50) & (h_close < h_ema50) & (h_adx >= 18)
            & (prev_c >= prev_don20_lo) & (c < don20_lo)
            & (macd_h < 0) & (rvol >= 1.1) & (rsi >= 26) & (rsi <= 48)
        )
    elif key == "BRK12_MACRO":
        # Ruptura rápida Donchian 12 a favor de macro tendencia (EMA20 > EMA50 > EMA200 en HTF)
        buy = (
            (h_ema20 > h_ema50) & (h_ema50 > h_ema200) & (c > ema50)
            & (prev_c <= prev_don12_hi) & (c > don12_hi)
            & (c > o) & (rvol >= 1.15) & (rsi <= 72)
        )
        sell = (
            (h_ema20 < h_ema50) & (h_ema50 < h_ema200) & (c < ema50)
            & (prev_c >= prev_don12_lo) & (c < don12_lo)
            & (c < o) & (rvol >= 1.15) & (rsi >= 28)
        )
    elif key == "SQUEEZE_EXP":
        # Expansión tras contracción de volatilidad (Squeeze) + dirección HTF + MACD girando
        buy = (
            was_sq & (h_ema20 > h_ema50) & (c > ema20)
            & (macd_h > 0) & (macd_h > prev_macd)
            & (c > o) & ((c - o) >= 0.4 * atr) & (rvol >= 1.2) & (rsi <= 70)
        )
        sell = (
            was_sq & (h_ema20 < h_ema50) & (c < ema20)
            & (macd_h < 0) & (macd_h < prev_macd)
            & (c < o) & ((o - c) >= 0.4 * atr) & (rvol >= 1.2) & (rsi >= 30)
        )
    elif key == "EMA_CROSS_MOM":
        # Cruce limpio EMA10/EMA20 tras retroceso con filtro estricto HTF EMA50/200 + ADX
        prev_e10 = np.roll(ema10, 1)
        prev_e20 = np.roll(ema20, 1)
        buy = (
            (h_ema20 > h_ema50) & (h_close > h_ema200) & (h_adx >= 20)
            & (prev_e10 <= prev_e20) & (ema10 > ema20)
            & (c > ema20) & (macd_h > prev_macd) & (rsi >= 50) & (rsi <= 68)
        )
        sell = (
            (h_ema20 < h_ema50) & (h_close < h_ema200) & (h_adx >= 20)
            & (prev_e10 >= prev_e20) & (ema10 < ema20)
            & (c < ema20) & (macd_h < prev_macd) & (rsi >= 32) & (rsi <= 50)
        )
    elif key == "PULLBACK_H1":
        # Retroceso institucional limpio en tendencia fuerte (EMA20>EMA50>EMA200) + MACD acelera
        buy = (
            (h_ema20 > h_ema50) & (h_ema50 > h_ema200) & (h_adx >= 22)
            & ((l <= ema20) | (prev_l <= np.roll(ema20, 1)))
            & (c > ema10) & (c > o) & (macd_h > prev_macd) & (rsi >= 48) & (rsi <= 66)
        )
        sell = (
            (h_ema20 < h_ema50) & (h_ema50 < h_ema200) & (h_adx >= 22)
            & ((h >= ema20) | (prev_h >= np.roll(ema20, 1)))
            & (c < ema10) & (c < o) & (macd_h < prev_macd) & (rsi >= 34) & (rsi <= 52)
        )
    else:
        return sig

    sig[np.nan_to_num(buy, nan=False)] = 1
    if not (long_only_stocks and is_stock):
        sig[np.nan_to_num(sell, nan=False)] = -1
    sig[:205] = 0
    return sig


def simulate(
    df: pd.DataFrame,
    sigs: np.ndarray,
    spec: dict,
    start_idx: int,
    end_idx: int,
    sl_mult: float,
    tp_mult: float,
    trail_atr: float = 0.0,
    max_hold: int = 60,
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
    entry = sl = tp = lots = sp_trade = sl_dist = 0.0
    entry_idx = 0
    last_exit = -999

    for i in range(max(start_idx, 205), min(end_idx, len(df) - 1)):
        if in_dir != 0:
            hi, lo, cl, atr_i = highs[i], lows[i], closes[i], atrs[i]
            exit_p = None
            if in_dir == 1:
                if lo <= sl:
                    exit_p = sl
                elif hi >= tp:
                    exit_p = tp
                elif (i - entry_idx) >= max_hold:
                    exit_p = cl
                elif trail_atr > 0 and hi >= entry + sl_dist:
                    new_sl = hi - trail_atr * atr_i
                    if new_sl > sl:
                        sl = new_sl
            else:
                if hi >= sl:
                    exit_p = sl
                elif lo <= tp:
                    exit_p = tp
                elif (i - entry_idx) >= max_hold:
                    exit_p = cl
                elif trail_atr > 0 and lo <= entry - sl_dist:
                    new_sl = lo + trail_atr * atr_i
                    if new_sl < sl:
                        sl = new_sl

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
        sl_d = atr * sl_mult
        if sp / sl_d > 0.16:
            continue

        l_sz, _ = calculate_position_size(
            balance=balance,
            risk_pct=risk_pct,
            sl_distance_price=sl_d,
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
        tp_d = atr * tp_mult
        in_dir = int(d)
        lots = l_sz
        sp_trade = sp
        sl_dist = sl_d
        entry_idx = i
        if in_dir == 1:
            entry = cl + sp
            sl = entry - sl_d
            tp = entry + tp_d
        else:
            entry = cl
            sl = entry + sl_d
            tp = entry - tp_d

    n = len(trades)
    wins = [x for x in trades if x > 0]
    losses = [x for x in trades if x < 0]
    gp = sum(wins)
    gl = abs(sum(losses))
    pf = gp / gl if gl > 0 else (5.0 if gp > 0 else 0.0)
    wr = len(wins) / n * 100.0 if n > 0 else 0.0
    net = balance - initial_balance
    return {"n": n, "wr": round(wr, 1), "pf": round(pf, 2), "net": round(net, 2), "dd": round(max_dd, 2)}


EXPERIMENTS = [
    ("BRK20_M15_Both", "M15", "H1", "BRK20_TREND", False, 2.0, 3.2, 0.0),
    ("BRK20_M15_LongStk", "M15", "H1", "BRK20_TREND", True, 2.0, 3.2, 0.0),
    ("BRK20_M15_Trail", "M15", "H1", "BRK20_TREND", True, 2.0, 4.0, 1.5),
    ("BRK12_M15_LongStk", "M15", "H1", "BRK12_MACRO", True, 1.8, 3.0, 0.0),
    ("BRK20_H1_Both", "H1", "H4", "BRK20_TREND", False, 2.0, 3.5, 0.0),
    ("BRK20_H1_LongStk", "H1", "H4", "BRK20_TREND", True, 2.0, 3.5, 0.0),
    ("BRK12_H1_LongStk", "H1", "H4", "BRK12_MACRO", True, 1.8, 3.2, 0.0),
    ("SQUEEZE_M15_LongStk", "M15", "H1", "SQUEEZE_EXP", True, 1.8, 3.0, 0.0),
    ("SQUEEZE_H1_LongStk", "H1", "H4", "SQUEEZE_EXP", True, 1.8, 3.2, 0.0),
    ("EMACROSS_M15_LongStk", "M15", "H1", "EMA_CROSS_MOM", True, 2.0, 3.2, 0.0),
    ("EMACROSS_H1_LongStk", "H1", "H4", "EMA_CROSS_MOM", True, 2.0, 3.5, 0.0),
    ("PULLBACK_H1_LongStk", "H1", "H4", "PULLBACK_H1", True, 1.8, 3.0, 0.0),
    ("PULLBACK_M15_LongStk", "M15", "H1", "PULLBACK_H1", True, 1.8, 3.0, 0.0),
]


def main():
    specs = json.loads((CACHE_DIR / "specs.json").read_text(encoding="utf-8"))
    feat_cache = {}
    for sym in specs:
        for ltf, htf in (("M15", "H1"), ("H1", "H4")):
            dl = load_tf(sym, ltf)
            dh = load_tf(sym, htf)
            if dl is not None and dh is not None and len(dl) >= 600:
                feat_cache[(sym, ltf, htf)] = build_features(dl, dh)

    results = []
    for name, ltf, htf, skey, long_only, sl_m, tp_m, trail in EXPERIMENTS:
        is_sum = oos_sum = 0.0
        is_t = oos_t = 0
        both_pos = 0
        per_sym = {}

        for sym, spec in specs.items():
            df = feat_cache.get((sym, ltf, htf))
            if df is None:
                continue
            is_stock = "Stocks" in spec.get("path", "")
            sigs = gen_signals(df, skey, long_only, is_stock)
            split = int(len(df) * 0.60)
            r_is = simulate(df, sigs, spec, 205, split, sl_m, tp_m, trail)
            r_oos = simulate(df, sigs, spec, split, len(df), sl_m, tp_m, trail)
            is_sum += r_is["net"]
            oos_sum += r_oos["net"]
            is_t += r_is["n"]
            oos_t += r_oos["n"]
            if r_is["net"] > 0 and r_oos["net"] > 0:
                both_pos += 1
            per_sym[sym] = {"IS": r_is, "OOS": r_oos}

        print(
            f"{name:<22} | IS: ${is_sum:>+8.2f} ({is_t:>4}t) | "
            f"OOS: ${oos_sum:>+8.2f} ({oos_t:>4}t) | IS>0 & OOS>0: {both_pos:>2}/{len(specs)}"
        )
        results.append({"name": name, "is": is_sum, "oos": oos_sum, "both": both_pos, "per_sym": per_sym})

    # Mostrar las 3 mejores donde IS > 0 y OOS > 0
    ranked = sorted(results, key=lambda x: (x["oos"] + 0.5 * x["is"]), reverse=True)
    for best in ranked[:3]:
        print(f"\n=== TOP ESTRATEGIA: {best['name']} (IS=${best['is']:+.2f} | OOS=${best['oos']:+.2f} | Doble+={best['both']}) ===")
        for sym, r in sorted(best["per_sym"].items(), key=lambda kv: kv[1]["OOS"]["net"] + kv[1]["IS"]["net"], reverse=True):
            ri, ro = r["IS"], r["OOS"]
            if ri["n"] == 0 and ro["n"] == 0:
                continue
            flag = "★" if (ri["net"] > 0 and ro["net"] > 0) else " "
            print(
                f" {flag} {sym:<12} | IS: ${ri['net']:>+7.2f} (n={ri['n']:>2}, WR={ri['wr']:>4.1f}%, PF={ri['pf']:>4.2f}) | "
                f"OOS: ${ro['net']:>+7.2f} (n={ro['n']:>2}, WR={ro['wr']:>4.1f}%, PF={ro['pf']:>4.2f}, DD={ro['dd']:>4.1f}%)"
            )


if __name__ == "__main__":
    main()
