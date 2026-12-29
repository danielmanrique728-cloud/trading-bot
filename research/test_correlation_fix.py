"""Verifica el efecto del límite de correlación por sector (máx 1 Stock, 1 Crypto, 1 Índice)
y compara combinaciones de setups en H1 (Pullback, Squeeze, Breakout) en IS y OOS."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from research_v2 import build_features, load_tf
from strategy import calculate_position_size

CACHE_DIR = Path(__file__).parent / "data_cache"
WATCHLIST = [
    "BTCUSD", "ETHUSD",
    ".USTECHCash", ".US500Cash",
    "NVDA", "AAPL", "GOOGL", "AMZN", "MSFT", "CSCO", "ORCL", "KO", "PYPL", "BAC", "INTC",
]


def get_bucket(sym: str, path: str) -> str:
    if "Crypto" in path:
        return "crypto"
    if "Indices" in path:
        return "index"
    return "stock"


def test_combo(allowed_setups: tuple[str, ...], sl_m: float, tp_m: float, max_per_bucket: int = 1, balance_init: float = 500.0, risk_pct: float = 1.0):
    specs = json.loads((CACHE_DIR / "specs.json").read_text(encoding="utf-8"))
    dfs = {}
    for sym in WATCHLIST:
        if sym not in specs:
            continue
        dl = load_tf(sym, "H1")
        dh = load_tf(sym, "H4")
        if dl is None or dh is None or len(dl) < 500:
            continue
        dfs[sym] = build_features(dl, dh)

    for period in ("IS", "OOS"):
        # Precompute signals per sym for this period
        sub_dfs = {}
        all_times = set()
        for sym, feat in dfs.items():
            split = int(len(feat) * 0.60)
            sub = feat.iloc[205:split].copy() if period == "IS" else feat.iloc[split:].copy()
            # Precompute setup flags vectorized
            o, h, l, c = sub["open"].to_numpy(), sub["high"].to_numpy(), sub["low"].to_numpy(), sub["close"].to_numpy()
            atr = sub["atr"].to_numpy()
            e10, e20, e50, e200 = sub["ema10"].to_numpy(), sub["ema20"].to_numpy(), sub["ema50"].to_numpy(), sub["ema200"].to_numpy()
            rsi, rvol = sub["rsi"].to_numpy(), sub["rvol"].to_numpy()
            macd_h = sub["macd_hist"].to_numpy()
            was_sq = sub["was_squeeze"].to_numpy()
            d20_hi, d20_lo = sub["don20_hi"].to_numpy(), sub["don20_lo"].to_numpy()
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

            if "SQUEEZE" in allowed_setups:
                buy |= bull_m & was_sq & (c > e20) & (c > o) & ((c - o) >= 0.4 * atr) & (macd_h > 0) & (macd_h > prev_macd) & (rvol >= 1.15) & (rsi <= 70)
                if not is_stock:
                    sell |= bear_m & was_sq & (c < e20) & (c < o) & ((o - c) >= 0.4 * atr) & (macd_h < 0) & (macd_h < prev_macd) & (rvol >= 1.15) & (rsi >= 30)
            if "BRK20" in allowed_setups:
                buy |= bull_m & (h_adx >= 18) & (prev_c <= prev_d20_hi) & (c > d20_hi) & (macd_h > 0) & (rvol >= 1.1) & (rsi >= 52) & (rsi <= 74)
                if not is_stock:
                    sell |= bear_m & (h_adx >= 18) & (prev_c >= prev_d20_lo) & (c < d20_lo) & (macd_h < 0) & (rvol >= 1.1) & (rsi >= 26) & (rsi <= 48)
            if "PULLBACK" in allowed_setups:
                buy |= bull_s & (h_adx >= 22) & ((l <= e20) | (prev_l <= prev_e20)) & (c > e10) & (c > o) & (macd_h > prev_macd) & (rsi >= 48) & (rsi <= 66) & (rvol >= 1.0)
                if not is_stock:
                    sell |= bear_s & (h_adx >= 22) & ((h >= e20) | (prev_h >= prev_e20)) & (c < e10) & (c < o) & (macd_h < prev_macd) & (rsi >= 34) & (rsi <= 52) & (rvol >= 1.0)

            sig = np.zeros(len(sub), dtype=np.int8)
            sig[np.nan_to_num(buy, nan=False)] = 1
            sig[np.nan_to_num(sell, nan=False)] = -1
            sig[0] = 0
            sub["sig"] = sig
            sub_dict = {row.time: (row.high, row.low, row.close, row.atr, getattr(row, "spread", 0), row.sig) for row in sub.itertuples(index=False)}
            sub_dfs[sym] = sub_dict
            all_times.update(sub_dict.keys())

        timeline = sorted(all_times)
        bal = balance_init
        peak = bal
        max_dd = 0.0
        open_pos = {}
        trades = []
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
                    elif p["bars"] >= 50:
                        ex = cl
                else:
                    if hi >= p["sl"]:
                        ex = p["sl"]
                    elif lo <= p["tp"]:
                        ex = p["tp"]
                    elif p["bars"] >= 50:
                        ex = cl
                if ex is not None:
                    sp_spec = specs[sym]
                    pnl_p = (ex - p["entry"]) if p["dir"] == 1 else (p["entry"] - ex - p["sp"])
                    pnl_u = (pnl_p / sp_spec["tick_size"]) * sp_spec["tick_value"] * p["lots"]
                    bal += pnl_u
                    peak = max(peak, bal)
                    max_dd = max(max_dd, (peak - bal) / peak * 100.0 if peak > 0 else 0.0)
                    trades.append(pnl_u)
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
                if buckets_used.get(b, 0) >= max_per_bucket:
                    continue
                if sym in last_exit and (ts - last_exit[sym]).total_seconds() < 3 * 3600:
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

        n = len(trades)
        wins = [x for x in trades if x > 0]
        losses = [x for x in trades if x < 0]
        pf = sum(wins) / abs(sum(losses)) if losses else 0.0
        wr = len(wins) / n * 100.0 if n else 0.0
        net = bal - balance_init
        label = "+".join(allowed_setups)
        print(
            f"{label:<22} SL={sl_m} TP={tp_m} [{period:<3}] ${balance_init:<3.0f} | "
            f"Trades={n:<3} | WR={wr:>5.1f}% | PF={pf:>4.2f} | Net=${net:>+7.2f} ({net/balance_init*100:>+6.2f}%) | MaxDD={max_dd:>5.2f}%"
        )


def main():
    for setups in [("SQUEEZE", "BRK20"), ("SQUEEZE", "BRK20", "PULLBACK"), ("BRK20",), ("SQUEEZE",), ("PULLBACK",)]:
        test_combo(setups, sl_m=2.0, tp_m=3.4, max_per_bucket=1, balance_init=500.0, risk_pct=1.0)
    print("-" * 105)
    test_combo(("SQUEEZE", "BRK20"), sl_m=2.0, tp_m=3.4, max_per_bucket=1, balance_init=50.0, risk_pct=1.5)
    test_combo(("SQUEEZE", "BRK20", "PULLBACK"), sl_m=1.9, tp_m=3.2, max_per_bucket=1, balance_init=50.0, risk_pct=1.5)


if __name__ == "__main__":
    main()
