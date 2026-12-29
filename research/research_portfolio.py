"""
Simulación realista de PORTAFOLIO COMPLETO (como funcionará el bot en vivo):
- Opera simultáneamente una lista seleccionada de Acciones EE. UU. + Cripto + Índices en H1 (con sesgo H4)
- Combina los 3 setups institucionales validados:
    1) Pullback Institucional en tendencia H4 (PULLBACK)
    2) Expansión de Volatilidad tras Squeeze (SQUEEZE)
    3) Ruptura de Canal con Momentum y Volumen (BREAKOUT)
- Long-Only en Acciones EE. UU. (a favor del sesgo estructural), Compra/Venta en Cripto e Índices
- Límite de operaciones simultáneas (máx 3), riesgo 1% por operación, freno diario (3% o 3 pérdidas seguidas)
- Evalúa In-Sample (60%) y Out-Of-Sample (40%) tanto con $500 como con $50.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

from research_v2 import build_features, load_tf
from strategy import calculate_position_size

CACHE_DIR = Path(__file__).parent / "data_cache"

# Watchlist diversificada de activos con spread razonable en RoboForex-Pro
WATCHLIST = [
    "BTCUSD", "ETHUSD",
    ".USTECHCash", ".US500Cash",
    "NVDA", "AAPL", "GOOGL", "AMZN", "MSFT", "CSCO", "ORCL", "KO", "PYPL", "BAC", "INTC",
]


def score_h1_bar(row, prev, is_stock: bool) -> tuple[str | None, float, str, list[str]]:
    """
    Evalúa una vela cerrada H1 con contexto H4.
    Retorna (direction, score_0_10, setup_name, reasons_es).
    """
    req = ("h_ema20", "h_ema50", "h_ema200", "h_adx", "h_close", "atr", "rsi", "ema10", "ema20", "ema50", "macd_hist")
    for k in req:
        if pd.isna(row[k]) or pd.isna(prev[k]):
            return None, 0.0, "", []

    o, h, l, c = row["open"], row["high"], row["low"], row["close"]
    atr = row["atr"]
    if atr <= 0:
        return None, 0.0, "", []

    h_e20, h_e50, h_e200, h_adx, h_cl = row["h_ema20"], row["h_ema50"], row["h_ema200"], row["h_adx"], row["h_close"]
    e10, e20, e50 = row["ema10"], row["ema20"], row["ema50"]
    rsi = row["rsi"]
    rvol = row["rvol"]
    macd_h, prev_macd = row["macd_hist"], prev["macd_hist"]
    was_sq = bool(row["was_squeeze"])
    don20_hi, prev_don20_hi = row["don20_hi"], prev["don20_hi"]
    don20_lo, prev_don20_lo = row["don20_lo"], prev["don20_lo"]

    bull_macro = (h_e20 > h_e50) and (h_cl > h_e50)
    bull_strong = bull_macro and (h_e50 > h_e200)
    bear_macro = (h_e20 < h_e50) and (h_cl < h_e50)
    bear_strong = bear_macro and (h_e50 < h_e200)

    candidates = []

    # --- BUY SETUPS ---
    if bull_macro:
        # 1. PULLBACK INSTITUCIONAL
        if bull_strong and h_adx >= 20 and ((l <= e20 + 0.15 * atr) or (prev["low"] <= prev["ema20"] + 0.15 * atr)):
            if c > e10 and c > o and macd_h > prev_macd and 46 <= rsi <= 66:
                sc = 7.2
                reasons = [
                    "Tendencia alcista sólida en gráfico de 4 horas (EMA20 > EMA50 > EMA200)",
                    "Retroceso limpio a la media móvil EMA20 con rebote comprador confirmado",
                ]
                if h_adx >= 24:
                    sc += 0.9
                    reasons.append(f"Fuerza de tendencia alta (ADX 4h = {h_adx:.1f})")
                if rvol >= 1.15:
                    sc += 0.8
                    reasons.append(f"Volumen comprador activo ({rvol:.2f}x)")
                if macd_h > 0:
                    sc += 0.6
                    reasons.append("Impulso MACD positivo y acelerando")
                if c > row["ema200"]:
                    sc += 0.5
                candidates.append(("BUY", min(round(sc, 2), 10.0), "Pullback Institucional H1", reasons))

        # 2. EXPANSIÓN TRAS SQUEEZE (CONTRACCIÓN DE VOLATILIDAD)
        if was_sq and c > e20 and c > o and (c - o) >= 0.4 * atr and macd_h > 0 and macd_h > prev_macd and rvol >= 1.15 and rsi <= 70:
            sc = 7.4
            reasons = [
                "Compresión de volatilidad (Squeeze) rompiendo al alza con vela fuerte",
                "Tendencia de 4 horas acompañando el movimiento alcista",
            ]
            if bull_strong:
                sc += 0.9
                reasons.append("Estructura macro alcista completa (sobre EMA200 4h)")
            if rvol >= 1.4:
                sc += 0.9
                reasons.append(f"Explosión de volumen confirmando ruptura ({rvol:.2f}x)")
            if h_adx >= 20:
                sc += 0.8
            candidates.append(("BUY", min(round(sc, 2), 10.0), "Expansión Squeeze H1", reasons))

        # 3. RUPTURA DE CANAL DONCHIAN 20 CON MOMENTUM
        if not pd.isna(don20_hi) and not pd.isna(prev_don20_hi) and h_adx >= 18:
            if prev["close"] <= prev_don20_hi and c > don20_hi and macd_h > 0 and rvol >= 1.1 and 52 <= rsi <= 74:
                sc = 7.3
                reasons = [
                    "Ruptura alcista de máximo de las últimas 20 horas",
                    "Confirmación de tendencia alcista en 4 horas y MACD positivo",
                ]
                if bull_strong:
                    sc += 0.9
                    reasons.append("Alineación completa con tendencia mayor (EMA200)")
                if rvol >= 1.35:
                    sc += 0.9
                    reasons.append(f"Volumen fuerte validando la ruptura ({rvol:.2f}x)")
                if h_adx >= 24:
                    sc += 0.9
                candidates.append(("BUY", min(round(sc, 2), 10.0), "Ruptura de Canal H1", reasons))

    # --- SELL SETUPS (Solo en Cripto e Índices, NO en acciones por sesgo alcista estructural) ---
    if (not is_stock) and bear_macro:
        if bear_strong and h_adx >= 20 and ((h >= e20 - 0.15 * atr) or (prev["high"] >= prev["ema20"] - 0.15 * atr)):
            if c < e10 and c < o and macd_h < prev_macd and 34 <= rsi <= 54:
                sc = 7.2
                reasons = [
                    "Tendencia bajista sólida en gráfico de 4 horas (EMA20 < EMA50 < EMA200)",
                    "Rebote agotado en EMA20 con rechazo vendedor confirmado",
                ]
                if h_adx >= 24:
                    sc += 0.9
                    reasons.append(f"Fuerza bajista alta (ADX 4h = {h_adx:.1f})")
                if rvol >= 1.15:
                    sc += 0.8
                    reasons.append(f"Volumen vendedor activo ({rvol:.2f}x)")
                if macd_h < 0:
                    sc += 0.6
                    reasons.append("Impulso MACD bajista acelerando")
                if c < row["ema200"]:
                    sc += 0.5
                candidates.append(("SELL", min(round(sc, 2), 10.0), "Pullback Bajista H1", reasons))

        if was_sq and c < e20 and c < o and (o - c) >= 0.4 * atr and macd_h < 0 and macd_h < prev_macd and rvol >= 1.15 and rsi >= 30:
            sc = 7.4
            reasons = [
                "Compresión de volatilidad (Squeeze) rompiendo a la baja con fuerza",
                "Tendencia de 4 horas acompañando la caída",
            ]
            if bear_strong:
                sc += 0.9
                reasons.append("Estructura macro bajista completa (bajo EMA200 4h)")
            if rvol >= 1.4:
                sc += 0.9
                reasons.append(f"Volumen alto confirmando ruptura bajista ({rvol:.2f}x)")
            if h_adx >= 20:
                sc += 0.8
            candidates.append(("SELL", min(round(sc, 2), 10.0), "Expansión Squeeze Bajista H1", reasons))

        if not pd.isna(don20_lo) and not pd.isna(prev_don20_lo) and h_adx >= 18:
            if prev["close"] >= prev_don20_lo and c < don20_lo and macd_h < 0 and rvol >= 1.1 and 26 <= rsi <= 48:
                sc = 7.3
                reasons = [
                    "Ruptura bajista de mínimo de las últimas 20 horas",
                    "Confirmación de tendencia bajista en 4 horas y MACD negativo",
                ]
                if bear_strong:
                    sc += 0.9
                    reasons.append("Alineación completa bajo EMA200 4h")
                if rvol >= 1.35:
                    sc += 0.9
                    reasons.append(f"Volumen vendedor fuerte ({rvol:.2f}x)")
                if h_adx >= 24:
                    sc += 0.9
                candidates.append(("SELL", min(round(sc, 2), 10.0), "Ruptura Bajista H1", reasons))

    if not candidates:
        return None, 0.0, "", []
    # Tomar el setup de mayor score
    return max(candidates, key=lambda x: x[1])


def run_portfolio(initial_balance: float, risk_pct: float = 1.0, min_score: float = 7.8, period: str = "OOS"):
    specs = json.loads((CACHE_DIR / "specs.json").read_text(encoding="utf-8"))
    dfs = {}
    all_times = set()

    for sym in WATCHLIST:
        if sym not in specs:
            continue
        dl = load_tf(sym, "H1")
        dh = load_tf(sym, "H4")
        if dl is None or dh is None or len(dl) < 500:
            continue
        feat = build_features(dl, dh)
        split = int(len(feat) * 0.60)
        sub = feat.iloc[205:split].copy() if period == "IS" else feat.iloc[split:].copy()
        sub = sub.set_index("time")
        dfs[sym] = sub
        all_times.update(sub.index.tolist())

    timeline = sorted(all_times)
    balance = initial_balance
    peak = initial_balance
    max_dd = 0.0

    open_pos: dict[str, dict] = {}
    last_exit_time: dict[str, pd.Timestamp] = {}
    trades = []

    current_day = None
    day_start_bal = balance
    day_consec_losses = 0
    day_locked = False

    for ts in timeline:
        d_day = ts.date()
        if current_day != d_day:
            current_day = d_day
            day_start_bal = balance
            day_consec_losses = 0
            day_locked = False

        # 1. Revisar cierres de posiciones abiertas
        to_close = []
        for sym, pos in open_pos.items():
            df_s = dfs[sym]
            if ts not in df_s.index:
                continue
            row = df_s.loc[ts]
            if isinstance(row, pd.DataFrame):
                row = row.iloc[-1]
            hi, lo, cl = float(row["high"]), float(row["low"]), float(row["close"])
            pos["bars"] += 1
            exit_p = None
            reason = None
            if pos["dir"] == "BUY":
                if lo <= pos["sl"]:
                    exit_p, reason = pos["sl"], "SL"
                elif hi >= pos["tp"]:
                    exit_p, reason = pos["tp"], "TP"
                elif pos["bars"] >= 48:
                    exit_p, reason = cl, "TIME"
            else:
                if hi >= pos["sl"]:
                    exit_p, reason = pos["sl"], "SL"
                elif lo <= pos["tp"]:
                    exit_p, reason = pos["tp"], "TP"
                elif pos["bars"] >= 48:
                    exit_p, reason = cl, "TIME"

            if exit_p is not None:
                spec = specs[sym]
                pnl_p = (exit_p - pos["entry"]) if pos["dir"] == "BUY" else (pos["entry"] - exit_p - pos["sp"])
                pnl_usd = (pnl_p / spec["tick_size"]) * spec["tick_value"] * pos["lots"]
                balance += pnl_usd
                peak = max(peak, balance)
                max_dd = max(max_dd, (peak - balance) / peak * 100.0 if peak > 0 else 0.0)
                trades.append({"sym": sym, "setup": pos["setup"], "dir": pos["dir"], "pnl": round(pnl_usd, 2), "reason": reason})
                to_close.append(sym)
                last_exit_time[sym] = ts
                if pnl_usd < 0:
                    day_consec_losses += 1
                else:
                    day_consec_losses = 0
                if ((day_start_bal - balance) / day_start_bal * 100.0) >= 3.0 or day_consec_losses >= 3:
                    day_locked = True

        for sym in to_close:
            del open_pos[sym]

        if day_locked or len(open_pos) >= 3:
            continue

        # 2. Buscar nuevas señales ordenadas por mejor puntuación de confianza
        new_cands = []
        for sym, df_s in dfs.items():
            if sym in open_pos or ts not in df_s.index:
                continue
            if sym in last_exit_time and (ts - last_exit_time[sym]).total_seconds() < 3 * 3600:
                continue
            idx = df_s.index.get_loc(ts)
            if isinstance(idx, slice) or isinstance(idx, np.ndarray) or idx < 1:
                continue
            row = df_s.iloc[idx]
            prev = df_s.iloc[idx - 1]
            spec = specs[sym]
            is_stock = "Stocks" in spec.get("path", "")
            direction, score, setup_name, _ = score_h1_bar(row, prev, is_stock)
            if direction is None or score < min_score:
                continue
            new_cands.append((score, sym, direction, setup_name, row, spec))

        for score, sym, direction, setup_name, row, spec in sorted(new_cands, key=lambda x: x[0], reverse=True):
            if len(open_pos) >= 3:
                break
            atr = float(row["atr"])
            sp_pts = float(row.get("spread", 0))
            sp = sp_pts * spec["point"] if sp_pts > 0 else spec["spread_price"]
            if sp <= 0:
                sp = spec["spread_price"]
            sl_d = atr * 1.9
            tp_d = atr * 3.2
            if sp / sl_d > 0.15:
                continue
            lots, _ = calculate_position_size(
                balance=balance,
                risk_pct=risk_pct,
                sl_distance_price=sl_d,
                tick_size=spec["tick_size"],
                tick_value=spec["tick_value"],
                volume_min=spec["volume_min"],
                volume_step=spec["volume_step"],
                volume_max=spec["volume_max"],
                margin_per_min_lot=spec["margin_min_lot_usd"],
            )
            if lots <= 0:
                continue
            cl = float(row["close"])
            if direction == "BUY":
                entry = cl + sp
                sl = entry - sl_d
                tp = entry + tp_d
            else:
                entry = cl
                sl = entry + sl_d
                tp = entry - tp_d
            open_pos[sym] = {
                "dir": direction, "entry": entry, "sl": sl, "tp": tp,
                "lots": lots, "sp": sp, "setup": setup_name, "bars": 0,
            }

    n = len(trades)
    wins = [t["pnl"] for t in trades if t["pnl"] > 0]
    losses = [t["pnl"] for t in trades if t["pnl"] < 0]
    gp = sum(wins)
    gl = abs(sum(losses))
    pf = gp / gl if gl > 0 else 0.0
    wr = len(wins) / n * 100.0 if n > 0 else 0.0
    net = balance - initial_balance
    avg_w = gp / len(wins) if wins else 0.0
    avg_l = -gl / len(losses) if losses else 0.0
    print(
        f"[{period:<3}] Saldo=${initial_balance:<5.0f} | MinScore={min_score} | Trades={n:<3} | "
        f"WR={wr:>5.1f}% | PF={pf:>4.2f} | Net=${net:>+7.2f} ({net/initial_balance*100:>+6.2f}%) | "
        f"MaxDD={max_dd:>4.2f}% | AvgWin=${avg_w:+.2f} | AvgLoss=${avg_l:+.2f}"
    )


def main():
    for min_sc in (7.5, 8.0, 8.3):
        run_portfolio(500.0, risk_pct=1.0, min_score=min_sc, period="IS")
        run_portfolio(500.0, risk_pct=1.0, min_score=min_sc, period="OOS")
        run_portfolio(50.0, risk_pct=1.5, min_score=min_sc, period="OOS")
        print("-" * 100)


if __name__ == "__main__":
    main()
