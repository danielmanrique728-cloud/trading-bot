"""
Simulación científica A/B + Monte Carlo sobre el 100% del historial REAL de RoboForex-Pro (data_cache/).
Usa exactamente prepare_mtf_features + detect_market_regime + reglas exactas de Breakeven (+1.0R)
y Trailing Stop (+1.5R, distancia 0.8R) de bot_runner.py para medir con precisión matemática
qué configuración es más rentable y segura.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine_strategy import STRATEGY_PROFILES, get_sector, prepare_mtf_features
from regime_detector import compute_kaufman_er
from research.unified_backtester import run_monte_carlo_stress
from strategy import calculate_position_size

CACHE_DIR = ROOT / "data_cache"
M15_SYMS = [".USTECHCash", ".US500Cash", ".US30Cash", "BTCUSD", "ETHUSD", "XAUUSD", "EURUSD", "USDJPY"]
H1_SYMS = ["BTCUSD", "ETHUSD", ".USTECHCash", ".US500Cash", "NVDA", "AAPL", "GOOGL", "AMZN", "MSFT", "CSCO", "ORCL", "KO", "PYPL", "BAC", "INTC"]


def load_df(sym: str, tf: str) -> pd.DataFrame | None:
    p = CACHE_DIR / f"{sym}_{tf}.pkl"
    if not p.exists():
        return None
    df = pd.read_pickle(p)
    df["time"] = pd.to_datetime(df["time"], unit="s")
    return df.sort_values("time").reset_index(drop=True)


def precompute_regime_arrays(feat: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Replica exactamente detect_market_regime() sobre cada vela cerrada (vectorizado/rápido)."""
    n = len(feat)
    risk_mult = np.ones(n, dtype=float)
    allow_trend = np.ones(n, dtype=bool)

    closes = feat["close"].to_numpy(dtype=float)
    atrs = feat["atr"].to_numpy(dtype=float)
    h_adx = feat["h_adx"].to_numpy(dtype=float)
    h_e20 = feat["h_ema20"].to_numpy(dtype=float)
    h_e50 = feat["h_ema50"].to_numpy(dtype=float)
    h_cl = feat["h_close"].to_numpy(dtype=float)
    was_sq = feat["was_squeeze"].to_numpy(dtype=bool)
    avg_atr = pd.Series(atrs).rolling(50, min_periods=10).mean().to_numpy(dtype=float)

    for i in range(60, n):
        cur_atr = atrs[i]
        av = avg_atr[i]
        atr_ratio = (cur_atr / av) if (np.isfinite(av) and av > 1e-12) else 1.0
        adx = h_adx[i] if np.isfinite(h_adx[i]) else 0.0
        seg = closes[i - 20 : i + 1]
        net_ch = abs(seg[-1] - seg[0])
        tot_p = float(np.sum(np.abs(np.diff(seg))))
        er = (net_ch / tot_p) if tot_p > 1e-12 else 0.0
        bull = (h_e20[i] > h_e50[i]) and (h_cl[i] > h_e50[i])
        bear = (h_e20[i] < h_e50[i]) and (h_cl[i] < h_e50[i])

        if atr_ratio >= 2.4:
            risk_mult[i] = 0.0
            allow_trend[i] = False
        elif atr_ratio >= 1.75:
            risk_mult[i] = 0.5
            allow_trend[i] = True
        elif was_sq[i] and atr_ratio <= 0.95:
            risk_mult[i] = 1.0
            allow_trend[i] = True
        elif adx >= 20.0 and er >= 0.25 and (bull or bear):
            risk_mult[i] = 1.0
            allow_trend[i] = True
        else:
            risk_mult[i] = 0.6
            allow_trend[i] = False

    return risk_mult, allow_trend


def run_portfolio_ab(profile_key: str, syms: list[str], enable_be: bool, enable_trail: bool, use_regime: bool, period: str = "OOS") -> dict:
    specs = json.loads((CACHE_DIR / "specs.json").read_text(encoding="utf-8"))
    prof = STRATEGY_PROFILES[profile_key]
    ltf, htf = prof["ltf"], prof["htf"]
    sl_m, tp_m = prof["sl_atr"], prof["tp_atr"]
    bar_min = 15 if ltf == "M15" else 60
    max_hold = 32 if ltf == "M15" else 50

    sub_dfs = {}
    all_times = set()

    for sym in syms:
        if sym not in specs:
            continue
        dl = load_df(sym, ltf)
        dh = load_df(sym, htf)
        if dl is None or dh is None or len(dl) < 500:
            continue
        feat = prepare_mtf_features(dl, dh)
        rm, at_ok = precompute_regime_arrays(feat)
        feat["reg_rm"] = rm
        feat["reg_trend"] = at_ok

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
        prev_c, prev_macd = np.roll(c, 1), np.roll(macd_h, 1)
        prev_d20_hi, prev_d20_lo = np.roll(d20_hi, 1), np.roll(d20_lo, 1)

        bull_m = (h_e20 > h_e50) & (h_cl > h_e50)
        bull_s = bull_m & (h_e50 > h_e200)
        bear_m = (h_e20 < h_e50) & (h_cl < h_e50)
        bear_s = bear_m & (h_e50 < h_e200)

        sec = get_sector(sym, specs[sym].get("path", ""))
        is_stock = sec == "stock"

        buy = np.zeros(len(sub), dtype=bool)
        sell = np.zeros(len(sub), dtype=bool)
        is_squeeze_sig = np.zeros(len(sub), dtype=bool)

        if "M15_VWAP" in prof["setups"]:
            buy |= bull_s & (h_adx >= 22) & (c > vwap) & ((l <= vwap + 0.3 * atr) | (l <= e20)) & (c > e10) & (c > o) & (macd_h > prev_macd) & (rsi >= 46) & (rsi <= 64) & (rvol >= 1.1)
            if not is_stock:
                sell |= bear_s & (h_adx >= 22) & (c < vwap) & ((h >= vwap - 0.3 * atr) | (h >= e20)) & (c < e10) & (c < o) & (macd_h < prev_macd) & (rsi >= 36) & (rsi <= 54) & (rvol >= 1.1)
        if "SQUEEZE" in prof["setups"]:
            sq_b = bull_m & was_sq & (c > e20) & (c > o) & ((c - o) >= 0.4 * atr) & (macd_h > 0) & (macd_h > prev_macd) & (rvol >= 1.15) & (rsi <= 70)
            buy |= sq_b
            is_squeeze_sig |= sq_b
            if not is_stock:
                sq_s = bear_m & was_sq & (c < e20) & (c < o) & ((o - c) >= 0.4 * atr) & (macd_h < 0) & (macd_h < prev_macd) & (rvol >= 1.15) & (rsi >= 30)
                sell |= sq_s
                is_squeeze_sig |= sq_s
        if "BRK20" in prof["setups"]:
            buy |= bull_m & (h_adx >= 18) & (prev_c <= prev_d20_hi) & (c > d20_hi) & (macd_h > 0) & (rvol >= 1.1) & (rsi >= 52) & (rsi <= 74)
            if not is_stock:
                sell |= bear_m & (h_adx >= 18) & (prev_c >= prev_d20_lo) & (c < d20_lo) & (macd_h < 0) & (rvol >= 1.1) & (rsi >= 26) & (rsi <= 48)

        if prof.get("session_filter") and sec != "crypto":
            hours = sub["time"].dt.hour.to_numpy()
            sess_ok = (hours >= 9) & (hours <= 20)
            buy &= sess_ok
            sell &= sess_ok

        sig = np.zeros(len(sub), dtype=np.int8)
        sig[np.nan_to_num(buy, nan=False)] = 1
        sig[np.nan_to_num(sell, nan=False)] = -1
        sig[0] = 0
        sub["sig"] = sig
        sub["is_sq_sig"] = is_squeeze_sig

        sdict = {
            r.time: (r.high, r.low, r.close, r.atr, getattr(r, "spread", 0), r.sig, r.reg_rm, r.reg_trend, r.is_sq_sig)
            for r in sub.itertuples(index=False)
        }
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
            hi, lo, cl, _, _, _, _, _, _ = bar
            p = open_pos[sym]
            p["bars"] += 1
            ex = None
            if p["dir"] == 1:
                if lo <= p["sl"]:
                    ex = p["sl"]
                elif hi >= p["tp"]:
                    ex = p["tp"]
                elif p["bars"] >= max_hold:
                    ex = cl
                else:
                    pr = (hi - p["entry"]) / p["init_r"]
                    if enable_be and not p["be"] and pr >= 1.0:
                        be_sl = p["entry"] + 0.08 * p["init_r"]
                        if be_sl > p["sl"]:
                            p["sl"] = be_sl
                            p["be"] = True
                    if enable_trail and pr >= 1.5:
                        cand = hi - 0.8 * p["init_r"]
                        if cand > p["entry"] and (cand - p["sl"]) >= 0.2 * p["init_r"]:
                            p["sl"] = cand
            else:
                if hi >= p["sl"]:
                    ex = p["sl"]
                elif lo <= p["tp"]:
                    ex = p["tp"]
                elif p["bars"] >= max_hold:
                    ex = cl
                else:
                    pr = (p["entry"] - lo) / p["init_r"]
                    if enable_be and not p["be"] and pr >= 1.0:
                        be_sl = p["entry"] - 0.08 * p["init_r"]
                        if be_sl < p["sl"]:
                            p["sl"] = be_sl
                            p["be"] = True
                    if enable_trail and pr >= 1.5:
                        cand = lo + 0.8 * p["init_r"]
                        if cand < p["entry"] and (p["sl"] - cand) >= 0.2 * p["init_r"]:
                            p["sl"] = cand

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
            if bar is None:
                continue
            hi, lo, cl, atr, sp_pts, d, reg_rm, reg_trend, is_sq_sig = bar
            if d == 0 or not np.isfinite(atr) or atr <= 0:
                continue

            eff_risk = 1.0
            if use_regime:
                if reg_rm <= 0.0:
                    continue
                if (not reg_trend) and (not is_sq_sig):
                    continue
                eff_risk = max(1.0 * reg_rm, 0.25)

            b = get_sector(sym, specs[sym].get("path", ""))
            if buckets.get(b, 0) >= 1:
                continue
            if sym in last_exit and (ts - last_exit[sym]).total_seconds() < 3 * bar_min * 60:
                continue
            spec = specs[sym]
            sp = sp_pts * spec["point"] if sp_pts > 0 else spec["spread_price"]
            if sp <= 0:
                sp = spec["spread_price"]
            sl_d = atr * sl_m
            if sp / sl_d > 0.15:
                continue
            lots, _ = calculate_position_size(
                bal, eff_risk, sl_d, spec["tick_size"], spec["tick_value"],
                spec["volume_min"], spec["volume_step"], spec["volume_max"], spec["margin_min_lot_usd"]
            )
            if lots <= 0:
                continue
            tp_d = atr * tp_m
            entry = (cl + sp) if d == 1 else cl
            sl = (entry - sl_d) if d == 1 else (entry + sl_d)
            tp = (entry + tp_d) if d == 1 else (entry - tp_d)
            open_pos[sym] = {"dir": int(d), "entry": entry, "sl": sl, "tp": tp, "init_r": sl_d, "lots": lots, "sp": sp, "bars": 0, "be": False}
            buckets[b] = buckets.get(b, 0) + 1

    n = len(trades)
    wins = [x for x in trades if x > 0]
    losses = [x for x in trades if x < 0]
    pf = round(sum(wins) / abs(sum(losses)), 2) if losses else (99.0 if wins else 0.0)
    wr = round(len(wins) / n * 100.0, 1) if n else 0.0
    net = round(bal - 500.0, 2)
    mc = run_monte_carlo_stress(trades, initial_balance=500.0, iterations=500)
    return {"n": n, "wr": wr, "pf": pf, "net": net, "dd": round(max_dd, 2), "mc95": mc["p95_max_dd_pct"]}


def main():
    configs = [
        ("A: Base (sin BE/Trail/Regime)", False, False, False),
        ("B: Full Hardening (BE+Trail+Regime)", True, True, True),
        ("C: Solo BE + Trail (sin Regime)", True, True, False),
        ("D: Solo Regime (sin BE/Trail)", False, False, True),
        ("E: Solo Trail +1.5R (sin BE/Regime)", False, True, False),
    ]
    for prof, syms in [("m15_pullback_vwap", M15_SYMS), ("squeeze_brk20", H1_SYMS)]:
        print(f"\n================ A/B TEST REAL ROBOFOREX-PRO: {prof} ($500) ================")
        for label, be, tr, reg in configs:
            ris = run_portfolio_ab(prof, syms, be, tr, reg, "IS")
            roos = run_portfolio_ab(prof, syms, be, tr, reg, "OOS")
            print(
                f"  {label:<36} | IS: ${ris['net']:>+7.2f} ({ris['n']:>3}t, PF {ris['pf']:>4.2f}, DD {ris['dd']:>4.1f}%) | "
                f"OOS: ${roos['net']:>+7.2f} ({roos['n']:>3}t, WR {roos['wr']:>4.1f}%, PF {roos['pf']:>4.2f}, DD {roos['dd']:>4.1f}%, MC95 {roos['mc95']:>4.1f}%)"
            )


if __name__ == "__main__":
    main()
