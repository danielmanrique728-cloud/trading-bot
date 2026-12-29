"""Inspección profunda de la compra en .JP225Cash (#600096302284) y sus indicadores exactos."""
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
from regime_detector import detect_market_regime


def compute_di(df: pd.DataFrame, period: int = 14):
    h, l, c = df["high"], df["low"], df["close"]
    up = h.diff()
    dn = -l.diff()
    pdm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index)
    mdm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index)
    tr = pd.concat([(h - l), (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / period, adjust=False).mean()
    pdi = 100.0 * pdm.ewm(alpha=1.0 / period, adjust=False).mean() / atr.replace(0, np.nan)
    mdi = 100.0 * mdm.ewm(alpha=1.0 / period, adjust=False).mean() / atr.replace(0, np.nan)
    return pdi, mdi


def main():
    if not mt5.initialize():
        print("MT5 init failed:", mt5.last_error())
        return
    try:
        sym = ".JP225Cash"
        mt5.symbol_select(sym, True)
        r_m15 = mt5.copy_rates_from_pos(sym, mt5.TIMEFRAME_M15, 0, 400)
        r_h1 = mt5.copy_rates_from_pos(sym, mt5.TIMEFRAME_H1, 0, 300)
        df_m15 = pd.DataFrame(r_m15)
        df_m15["time"] = pd.to_datetime(df_m15["time"], unit="s")
        df_h1 = pd.DataFrame(r_h1)
        df_h1["time"] = pd.to_datetime(df_h1["time"], unit="s")

        df_h1["ema20"] = df_h1["close"].ewm(span=20, adjust=False).mean()
        df_h1["ema50"] = df_h1["close"].ewm(span=50, adjust=False).mean()
        df_h1["ema200"] = df_h1["close"].ewm(span=200, adjust=False).mean()
        df_h1["pdi"], df_h1["mdi"] = compute_di(df_h1, 14)

        feat = prepare_mtf_features(df_m15, df_h1)
        sig_idx = feat.index[feat["time"] == pd.Timestamp("2026-12-29 17:15:00")]
        if len(sig_idx) == 0:
            print("Bar 17:15 not found")
            return
        idx = int(sig_idx[0])

        print("=== CONTEXTO M15 ALREDEDOR DE LA SEÑAL (14:00 - 20:45 MT5) ===")
        sub = feat.iloc[max(0, idx - 13) : idx + 15]
        for i, r in sub.iterrows():
            mark = " <-- SEÑAL" if i == idx else (" <-- ENTRADA" if i == idx + 1 else "")
            rng_atr = (r["high"] - r["low"]) / r["atr"] if r["atr"] > 0 else 0
            print(
                f"{str(r['time'])} | O={r['open']:.0f} H={r['high']:.0f} L={r['low']:.0f} C={r['close']:.0f} "
                f"| rng={rng_atr:.2f}ATR | E10={r['ema10']:.0f} E20={r['ema20']:.0f} VWAP={r['vwap']:.0f} "
                f"| RSI={r['rsi']:.1f} RVOL={r['rvol']:.2f} MACD={r['macd_hist']:+.1f} | H_ADX={r['h_adx']:.1f}{mark}"
            )

        # Régimen exacto al momento de la señal (slice hasta idx+2 porque detect_market_regime usa iloc[-2])
        reg = detect_market_regime(feat.iloc[: idx + 2].copy())
        print("\n=== REGIME DETECTOR EN EL MOMENTO DE ENTRADA ===")
        print(reg)

        # Contexto H1 desde 02:00 hasta 20:00 (20 velas H1)
        print("\n=== CONTEXTO H1 DE .JP225Cash (últimas 24 horas antes de la señal y después) ===")
        h_sub = df_h1[df_h1["time"] >= pd.Timestamp("2026-12-28 22:00:00")].copy()
        for r in h_sub.itertuples(index=False):
            slope20 = ""
            mark = " <-- HORA SEÑAL (H1 CERRADA 16:00 usada)" if r.time == pd.Timestamp("2026-12-29 16:00:00") else ""
            print(
                f"{str(r.time)} | O={r.open:.0f} H={r.high:.0f} L={r.low:.0f} C={r.close:.0f} "
                f"| E20={r.ema20:.0f} E50={r.ema50:.0f} E200={r.ema200:.0f} | +DI={r.pdi:.1f} -DI={r.mdi:.1f} | Vol={r.tick_volume}{mark}"
            )

        # MFE y MAE durante la vida del trade (17:30 a 20:35)
        entry = 60739.0
        sl = 60543.8
        tp = 61031.8
        init_r = entry - sl
        during = feat[(feat["time"] >= pd.Timestamp("2026-12-29 17:30:00")) & (feat["time"] <= pd.Timestamp("2026-12-29 20:35:00"))]
        mfe_px = float(during["high"].max())
        mae_px = float(during["low"].min())
        mfe_r = (mfe_px - entry) / init_r
        mae_r = (mae_px - entry) / init_r
        print("\n=== MFE / MAE DEL TRADE ===")
        print(f"Entry={entry} | SL={sl} | TP={tp} | 1R={init_r:.1f} pts")
        print(f"MFE (Máximo a favor): {mfe_px:.1f} (+{mfe_px-entry:.1f} pts = +{mfe_r:.2f}R)")
        print(f"MAE (Máximo en contra): {mae_px:.1f} ({mae_px-entry:.1f} pts = {mae_r:.2f}R)")

        # Comparar con .US500Cash y .USTECHCash a la misma hora!
        for idx_sym in [".US500Cash", ".USTECHCash"]:
            mt5.symbol_select(idx_sym, True)
            rr = mt5.copy_rates_from_pos(idx_sym, mt5.TIMEFRAME_H1, 0, 20)
            if rr is not None:
                d = pd.DataFrame(rr)
                d["time"] = pd.to_datetime(d["time"], unit="s")
                sub_u = d[d["time"] >= pd.Timestamp("2026-12-29 14:00:00")]
                print(f"\n=== CORRELACIÓN {idx_sym} (H1 14:00-20:00) ===")
                for r in sub_u.itertuples(index=False):
                    print(f"  {str(r.time)} | O={r.open:.1f} H={r.high:.1f} L={r.low:.1f} C={r.close:.1f}")
    finally:
        mt5.shutdown()


if __name__ == "__main__":
    main()
