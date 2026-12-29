"""Prueba histórica real de .JP225Cash y .DE40Cash en RoboForex-Pro por franja horaria y régimen."""
from __future__ import annotations
from pathlib import Path
import sys
import MetaTrader5 as mt5
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine_strategy import prepare_mtf_features
from research.test_jp225_ablation import precompute_regime_variant


def test_symbol(sym: str):
    mt5.symbol_select(sym, True)
    r_m15 = mt5.copy_rates_from_pos(sym, mt5.TIMEFRAME_M15, 0, 5000)
    r_h1 = mt5.copy_rates_from_pos(sym, mt5.TIMEFRAME_H1, 0, 1500)
    if r_m15 is None or r_h1 is None:
        print(f"{sym}: sin datos")
        return
    dl = pd.DataFrame(r_m15)
    dl["time"] = pd.to_datetime(dl["time"], unit="s")
    dh = pd.DataFrame(r_h1)
    dh["time"] = pd.to_datetime(dh["time"], unit="s")

    feat = prepare_mtf_features(dl, dh)
    for comp_mode in ["always", "never", "er25"]:
        rm, at_ok = precompute_regime_variant(feat, comp_mode, 0.0)
        o, h, l, c = feat["open"].to_numpy(), feat["high"].to_numpy(), feat["low"].to_numpy(), feat["close"].to_numpy()
        atr = feat["atr"].to_numpy()
        e10, e20 = feat["ema10"].to_numpy(), feat["ema20"].to_numpy()
        rsi, rvol = feat["rsi"].to_numpy(), feat["rvol"].to_numpy()
        macd_h = feat["macd_hist"].to_numpy()
        vwap = feat["vwap"].to_numpy()
        h_e20, h_e50, h_e200 = feat["h_ema20"].to_numpy(), feat["h_ema50"].to_numpy(), feat["h_ema200"].to_numpy()
        h_adx, h_cl = feat["h_adx"].to_numpy(), feat["h_close"].to_numpy()
        prev_macd = np.roll(macd_h, 1)
        rng = np.maximum(h - l, 1e-9)
        bull_s = (h_e20 > h_e50) & (h_cl > h_e50) & (h_e50 > h_e200)
        bear_s = (h_e20 < h_e50) & (h_cl < h_e50) & (h_e50 < h_e200)

        buy = bull_s & (h_adx >= 22) & (rng <= 2.3 * atr) & (c > vwap) & ((l <= vwap + 0.3 * atr) | (l <= e20)) & (c > e10) & (c > o) & (macd_h > prev_macd) & (rsi >= 46) & (rsi <= 64) & (rvol >= 1.1) & (rm > 0) & at_ok
        sell = bear_s & (h_adx >= 22) & (rng <= 2.3 * atr) & (c < vwap) & ((h >= vwap - 0.3 * atr) | (h >= e20)) & (c < e10) & (c < o) & (macd_h < prev_macd) & (rsi >= 36) & (rsi <= 54) & (rvol >= 1.1) & (rm > 0) & at_ok

        hours = feat["time"].dt.hour.to_numpy()
        # Simular trade por trade sin solapamiento
        by_bucket = {"Asia (02-08 MT5)": [], "Europa (09-15 MT5)": [], "NY (16-21 MT5)": []}
        i = 210
        n = len(feat)
        while i < n - 35:
            d = 1 if buy[i] else (-1 if sell[i] else 0)
            if d == 0:
                i += 1
                continue
            hr = int(hours[i])
            if 2 <= hr <= 8:
                bname = "Asia (02-08 MT5)"
            elif 9 <= hr <= 15:
                bname = "Europa (09-15 MT5)"
            elif 16 <= hr <= 21:
                bname = "NY (16-21 MT5)"
            else:
                i += 1
                continue
            entry = c[i]
            sl_d = 2.0 * atr[i]
            tp_d = 3.0 * atr[i]
            res_r = 0.0
            exit_j = i + 32
            for j in range(i + 1, min(i + 33, n)):
                if d == 1:
                    if l[j] <= entry - sl_d:
                        res_r = -1.0; exit_j = j; break
                    if h[j] >= entry + tp_d:
                        res_r = 1.5; exit_j = j; break
                else:
                    if h[j] >= entry + sl_d:
                        res_r = -1.0; exit_j = j; break
                    if l[j] <= entry - tp_d:
                        res_r = 1.5; exit_j = j; break
            else:
                res_r = ((c[exit_j] - entry) / sl_d) if d == 1 else ((entry - c[exit_j]) / sl_d)
            by_bucket[bname].append(res_r)
            i = exit_j + 3

        parts = []
        tot = []
        for k, vals in by_bucket.items():
            tot.extend(vals)
            wr = (sum(1 for x in vals if x > 0) / len(vals) * 100) if vals else 0.0
            parts.append(f"{k}: {len(vals)}t, {sum(vals):+.1f}R ({wr:.0f}% WR)")
        print(f"{sym:<12} | comp={comp_mode:<6} | TOTAL={sum(tot):>+5.1f}R ({len(tot):>2}t) | " + " | ".join(parts))


def main():
    if not mt5.initialize():
        print("MT5 init failed")
        return
    try:
        for s in [".JP225Cash", ".DE40Cash", ".US500Cash", ".USTECHCash"]:
            test_symbol(s)
    finally:
        mt5.shutdown()


if __name__ == "__main__":
    main()
