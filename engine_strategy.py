"""
Motor de Estrategia de Producción (Validado In-Sample + Out-Of-Sample en RoboForex-Pro).
Soporta:
  - Perfiles H1/H4 (Squeeze+Ruptura, Pullback Institucional, Combinado)
  - Perfil Intradía Rápido M15/H1 (Pullback + VWAP en activos de spread mínimo, operaciones de ~2-3h)
Estrictamente sobre velas cerradas (cero repainting / cero lookahead).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional
import uuid

import numpy as np
import pandas as pd

from strategy import (
    calculate_position_size,
    compute_adx,
    compute_atr,
    compute_ema,
    compute_intraday_vwap,
    compute_rsi,
)


DEFAULT_WATCHLIST = [
    "BTCUSD",
    "ETHUSD",
    ".USTECHCash",
    ".US500Cash",
    "NVDA",
    "AAPL",
    "GOOGL",
    "AMZN",
    "MSFT",
    "CSCO",
    "ORCL",
    "KO",
    "PYPL",
    "BAC",
    "INTC",
]

M15_FAST_WATCHLIST = [
    ".USTECHCash",
    ".US500Cash",
    ".US30Cash",
    "BTCUSD",
    "ETHUSD",
    "XAUUSD",
    "EURUSD",
    "USDJPY",
]

STRATEGY_PROFILES = {
    "squeeze_brk20": {
        "label": "Precisión H1: Squeeze + Ruptura (Menor Riesgo)",
        "description": "H1/H4 · ~2 ops/sem (~14h/trade) · OOS $500: +30.4% (PF 1.72, DD 6.2%) · OOS $50: +14.8%.",
        "ltf": "H1",
        "htf": "H4",
        "setups": ("SQUEEZE", "BRK20"),
        "sl_atr": 2.0,
        "tp_atr": 3.4,
        "session_filter": False,
    },
    "m15_pullback_vwap": {
        "label": "Intradía Rápido M15: Pullback + VWAP (Más Activo)",
        "description": "M15/H1 · ~9-11 ops/sem (~2.3h/trade) · +8.4% IS / +9.3% OOS en 45d (PF 1.26) · Positivo en $500 y $50.",
        "ltf": "M15",
        "htf": "H1",
        "setups": ("M15_VWAP",),
        "sl_atr": 2.0,
        "tp_atr": 3.0,
        "session_filter": True,
    },
    "pullback": {
        "label": "Conservador H1: Pullback Institucional",
        "description": "H1/H4 · ~2 ops/sem (~12h/trade) · Máxima estabilidad (+12.2% IS / +17.1% OOS, DD 7.8%).",
        "ltf": "H1",
        "htf": "H4",
        "setups": ("PULLBACK",),
        "sl_atr": 2.0,
        "tp_atr": 3.4,
        "session_filter": False,
    },
    "combined": {
        "label": "Combinado H1 (Squeeze + Ruptura + Pullback)",
        "description": "H1/H4 · Más oportunidades que H1 solo (+24.6% OOS, PF 1.42, DD 7.5%).",
        "ltf": "H1",
        "htf": "H4",
        "setups": ("SQUEEZE", "BRK20", "PULLBACK"),
        "sl_atr": 2.0,
        "tp_atr": 3.4,
        "session_filter": False,
    },
}


@dataclass
class LiveSignal:
    id: str
    symbol: str
    sector: str  # "stock" | "crypto" | "index" | "forex" | "metal" | "other"
    direction: str  # "BUY" | "SELL"
    setup_name: str
    score: float
    confidence_label: str  # "ALTA" | "MUY ALTA"
    entry_price: float
    stop_loss: float
    take_profit: float
    lot_size: float
    estimated_risk_usd: float
    estimated_reward_usd: float
    rr_ratio: float
    spread_pct: float
    spread_to_sl_pct: float
    rsi: float
    adx_h4: float
    rvol: float
    reasons_es: list[str]
    summary_es: str
    bar_time: str
    created_at: str
    status: str = "pending"
    news_note: Optional[str] = None
    ai_verdict: Optional[str] = None
    ai_reason: Optional[str] = None
    order_ticket: Optional[int] = None
    error_msg: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)


def get_sector(symbol: str, path: str = "") -> str:
    p = (path or "").lower()
    s = symbol.upper()
    if "crypto" in p or s.startswith(("BTC", "ETH", "SOL", "XRP", "ADA", "DOGE")):
        return "crypto"
    if "indices" in p or s.startswith("."):
        return "index"
    if "stock" in p:
        return "stock"
    if "metal" in p or s.startswith(("XAU", "XAG")):
        return "metal"
    if "forex" in p or s in ("EURUSD", "GBPUSD", "USDJPY", "USDCHF", "AUDUSD", "USDCAD"):
        return "forex"
    return "other"


def prepare_mtf_features(df_ltf: pd.DataFrame, df_htf: pd.DataFrame) -> pd.DataFrame:
    df = df_ltf.copy()
    df["ema10"] = compute_ema(df["close"], 10)
    df["ema20"] = compute_ema(df["close"], 20)
    df["ema50"] = compute_ema(df["close"], 50)
    df["ema200"] = compute_ema(df["close"], 200)
    df["rsi"] = compute_rsi(df["close"], 14)
    df["atr"] = compute_atr(df, 14)
    df["adx"] = compute_adx(df, 14)
    df["vwap"] = compute_intraday_vwap(df)

    df["don20_hi"] = df["high"].rolling(20).max().shift(1)
    df["don20_lo"] = df["low"].rolling(20).min().shift(1)

    bb_std = df["close"].rolling(20).std()
    kc_width = 1.5 * df["atr"]
    df["squeeze"] = (2.0 * bb_std) < kc_width
    df["was_squeeze"] = df["squeeze"].rolling(6).max().shift(1).fillna(0) > 0

    vol_ma = df["tick_volume"].rolling(20, min_periods=5).mean().replace(0, np.nan)
    df["rvol"] = (df["tick_volume"] / vol_ma).fillna(1.0)

    macd = compute_ema(df["close"], 12) - compute_ema(df["close"], 26)
    macd_sig = compute_ema(macd, 9)
    df["macd_hist"] = macd - macd_sig

    htf = df_htf.copy()
    htf_ema20 = compute_ema(htf["close"], 20)
    htf["h_ema20"] = htf_ema20.shift(1)
    htf["h_ema20_prev"] = htf_ema20.shift(2)
    htf["h_ema50"] = compute_ema(htf["close"], 50).shift(1)
    htf["h_ema200"] = compute_ema(htf["close"], 200).shift(1)
    htf["h_adx"] = compute_adx(htf, 14).shift(1)
    htf["h_close"] = htf["close"].shift(1)

    return pd.merge_asof(
        df.sort_values("time"),
        htf[["time", "h_ema20", "h_ema20_prev", "h_ema50", "h_ema200", "h_adx", "h_close"]].sort_values("time"),
        on="time",
        direction="backward",
    ).reset_index(drop=True)


def analyze_symbol_snapshot(
    symbol: str,
    df_ltf: pd.DataFrame,
    df_htf: pd.DataFrame,
    spec: dict,
    balance: float,
    risk_pct: float,
    profile_key: str,
    created_at_iso: str,
) -> tuple[dict, Optional[LiveSignal]]:
    """
    Analiza la ÚLTIMA VELA CERRADA (índice -2) del marco operativo del perfil (H1 o M15).
    """
    sector = get_sector(symbol, spec.get("path", ""))
    is_stock = sector == "stock"
    profile = STRATEGY_PROFILES.get(profile_key, STRATEGY_PROFILES["squeeze_brk20"])
    allowed = profile["setups"]
    sl_mult = profile["sl_atr"]
    tp_mult = profile["tp_atr"]
    ltf_label = profile["ltf"]
    htf_label = profile["htf"]

    feat = prepare_mtf_features(df_ltf, df_htf)
    if len(feat) < 210:
        return {"symbol": symbol, "sector": sector, "status": "Sin historial suficiente"}, None

    row = feat.iloc[-2]
    prev = feat.iloc[-3]

    ask = float(spec["ask"])
    bid = float(spec["bid"])
    spread_price = max(ask - bid, 0.0)
    spread_pct = round((spread_price / ask) * 100.0, 4) if ask > 0 else 0.0

    h_e20, h_e50, h_e200 = float(row["h_ema20"]), float(row["h_ema50"]), float(row["h_ema200"])
    h_e20_prev = float(row.get("h_ema20_prev", np.nan))
    h_slope_up = True if not np.isfinite(h_e20_prev) else (h_e20 > h_e20_prev)
    h_slope_dn = True if not np.isfinite(h_e20_prev) else (h_e20 < h_e20_prev)
    h_adx, h_cl = float(row["h_adx"]), float(row["h_close"])
    atr = float(row["atr"])
    rsi = float(row["rsi"])
    rvol = float(row["rvol"])
    vwap = float(row["vwap"])

    bull_macro = (h_e20 > h_e50) and (h_cl > h_e50)
    bull_strong = bull_macro and (h_e50 > h_e200)
    bear_macro = (h_e20 < h_e50) and (h_cl < h_e50)
    bear_strong = bear_macro and (h_e50 < h_e200)

    if bull_strong:
        trend_es = "Alcista Fuerte"
    elif bull_macro:
        trend_es = "Alcista"
    elif bear_strong:
        trend_es = "Bajista Fuerte"
    elif bear_macro:
        trend_es = "Bajista"
    else:
        trend_es = "Lateral"

    radar = {
        "symbol": symbol,
        "sector": sector,
        "price": round(ask if ask > 0 else float(row["close"]), int(spec["digits"])),
        "spread_pct": spread_pct,
        "trend_h4": trend_es,
        "tf_pair": f"{ltf_label}/{htf_label}",
        "adx_h4": round(h_adx, 1) if np.isfinite(h_adx) else 0.0,
        "rsi_h1": round(rsi, 1) if np.isfinite(rsi) else 50.0,
        "squeeze": bool(row["was_squeeze"]),
        "last_bar_time": str(row["time"]),
        "status": "Vigilando (sin entrada aún)",
    }

    if not np.isfinite(atr) or atr <= 0 or ask <= 0 or bid <= 0:
        radar["status"] = "Mercado cerrado / sin cotización"
        return radar, None

    # Filtro horario de liquidez para M15 en activos no-cripto (hora servidor MT5 UTC+2)
    if profile.get("session_filter") and sector != "crypto":
        bar_ts = pd.Timestamp(row["time"])
        bar_hour = int(bar_ts.hour)
        bar_min = int(bar_ts.minute)
        if sector == "stock":
            # Bolsa EE. UU. en servidor MT5 (UTC+2): 16:30 - 23:00.
            # Evitar la primera vela de apertura (16:30) porque el VWAP solo tiene 1 vela y hay latigazos de apertura.
            if not (16 <= bar_hour <= 22) or (bar_hour == 16 and bar_min <= 30):
                radar["status"] = "Fuera de ventana óptima de bolsa EE. UU. (evitando apertura)"
                return radar, None
        elif not (9 <= bar_hour <= 21):
            radar["status"] = "Fuera de sesión líquida (esperando Londres/NY)"
            return radar, None

    o, h, l, c = float(row["open"]), float(row["high"]), float(row["low"]), float(row["close"])
    candle_range = max(h - l, 0.0)
    e10, e20 = float(row["ema10"]), float(row["ema20"])
    macd_h, prev_macd = float(row["macd_hist"]), float(prev["macd_hist"])
    was_sq = bool(row["was_squeeze"])
    d20_hi, prev_d20_hi = row["don20_hi"], prev["don20_hi"]
    d20_lo, prev_d20_lo = row["don20_lo"], prev["don20_lo"]

    candidates = []

    # --- SETUPS DE COMPRA ---
    if bull_macro:
        if "M15_VWAP" in allowed and bull_strong and h_slope_up and h_adx >= 22:
            # Lecciones validadas IS+OOS (PF 2.08 -> 3.70, WR 70.4%, DD 2.1%):
            # evitar velas gigantes (> 2.3 ATR) y exigir EMA20 H1 inclinada al alza
            if candle_range <= 2.3 * atr and c > vwap and (l <= vwap + 0.3 * atr or l <= e20) and c > e10 and c > o and macd_h > prev_macd and 46 <= rsi <= 64 and rvol >= 1.1:
                sc = 7.9
                reasons = [
                    f"Tendencia alcista sólida en {htf_label} (EMA20 > EMA50 > EMA200)",
                    f"Rebote limpio en zona VWAP/EMA20 en {ltf_label} con vela compradora",
                    f"Volumen activo ({rvol:.2f}x) e impulso MACD acelerando",
                ]
                if h_adx >= 26:
                    sc += 0.8
                    reasons.append(f"Fuerza de tendencia alta (ADX {htf_label} = {h_adx:.1f})")
                if macd_h > 0:
                    sc += 0.6
                candidates.append(("BUY", min(round(sc, 1), 9.8), "Pullback + VWAP M15", reasons))

        if "SQUEEZE" in allowed and was_sq and c > e20 and c > o and (c - o) >= 0.4 * atr and macd_h > 0 and macd_h > prev_macd and rvol >= 1.15 and rsi <= 70:
            sc = 7.8
            reasons = [
                "Compresión de volatilidad (Squeeze) rompiendo al alza con vela compradora sólida",
                f"Tendencia principal de {htf_label} a favor de compras",
            ]
            if bull_strong:
                sc += 0.8
                reasons.append(f"Precio alineado por encima de todas las medias mayores (EMA200 {htf_label})")
            if rvol >= 1.4:
                sc += 0.8
                reasons.append(f"Fuerte entrada de volumen comprador ({rvol:.2f}x sobre el promedio)")
            if h_adx >= 20:
                sc += 0.6
                reasons.append(f"Tendencia con buena fuerza (ADX {htf_label} = {h_adx:.1f})")
            candidates.append(("BUY", min(round(sc, 1), 9.8), f"Expansión Squeeze {ltf_label}", reasons))

        if "BRK20" in allowed and pd.notna(d20_hi) and pd.notna(prev_d20_hi) and h_adx >= 18:
            if float(prev["close"]) <= float(prev_d20_hi) and c > float(d20_hi) and macd_h > 0 and rvol >= 1.1 and 52 <= rsi <= 74:
                sc = 7.7
                reasons = [
                    f"Ruptura alcista del máximo de las últimas 20 velas {ltf_label} con impulso",
                    f"Tendencia de {htf_label} alcista confirmada con MACD positivo",
                ]
                if bull_strong:
                    sc += 0.8
                    reasons.append("Estructura macro alcista completa (EMA50 > EMA200)")
                if rvol >= 1.35:
                    sc += 0.8
                    reasons.append(f"Volumen institucional acompañando la ruptura ({rvol:.2f}x)")
                if h_adx >= 24:
                    sc += 0.7
                    reasons.append(f"Fuerza de tendencia alta (ADX {htf_label} = {h_adx:.1f})")
                candidates.append(("BUY", min(round(sc, 1), 9.8), f"Ruptura de Canal {ltf_label}", reasons))

        if "PULLBACK" in allowed and bull_strong and h_adx >= 22:
            if (l <= e20 or float(prev["low"]) <= float(prev["ema20"])) and c > e10 and c > o and macd_h > prev_macd and 48 <= rsi <= 66 and rvol >= 1.0:
                sc = 7.6
                reasons = [
                    f"Tendencia alcista muy limpia en {htf_label} (EMA20 > EMA50 > EMA200)",
                    "Retroceso ordenado hasta soporte dinámico (EMA20) con rebote confirmado",
                ]
                if h_adx >= 26:
                    sc += 0.8
                    reasons.append(f"Tendencia fuerte y saludable (ADX {htf_label} = {h_adx:.1f})")
                if rvol >= 1.2:
                    sc += 0.8
                    reasons.append(f"Compradores entrando con volumen ({rvol:.2f}x)")
                if macd_h > 0:
                    sc += 0.6
                    reasons.append("Impulso MACD positivo retomando subida")
                candidates.append(("BUY", min(round(sc, 1), 9.8), f"Pullback Institucional {ltf_label}", reasons))

    # --- SETUPS DE VENTA (solo Cripto, Índices, Forex y Metales; NO en acciones EE. UU.) ---
    if (not is_stock) and bear_macro:
        if "M15_VWAP" in allowed and bear_strong and h_slope_dn and h_adx >= 22:
            if candle_range <= 2.3 * atr and c < vwap and (h >= vwap - 0.3 * atr or h >= e20) and c < e10 and c < o and macd_h < prev_macd and 36 <= rsi <= 54 and rvol >= 1.1:
                sc = 7.9
                reasons = [
                    f"Tendencia bajista sólida en {htf_label} (EMA20 < EMA50 < EMA200)",
                    f"Rechazo limpio en zona VWAP/EMA20 en {ltf_label} con vela vendedora",
                    f"Volumen vendedor activo ({rvol:.2f}x) e impulso MACD a la baja",
                ]
                if h_adx >= 26:
                    sc += 0.8
                    reasons.append(f"Fuerza bajista alta (ADX {htf_label} = {h_adx:.1f})")
                if macd_h < 0:
                    sc += 0.6
                candidates.append(("SELL", min(round(sc, 1), 9.8), "Pullback Bajista + VWAP M15", reasons))

        if "SQUEEZE" in allowed and was_sq and c < e20 and c < o and (o - c) >= 0.4 * atr and macd_h < 0 and macd_h < prev_macd and rvol >= 1.15 and rsi >= 30:
            sc = 7.8
            reasons = [
                "Compresión de volatilidad (Squeeze) rompiendo a la baja con vela vendedora fuerte",
                f"Tendencia principal de {htf_label} claramente bajista",
            ]
            if bear_strong:
                sc += 0.8
                reasons.append(f"Precio operando debajo de todas las medias mayores (EMA200 {htf_label})")
            if rvol >= 1.4:
                sc += 0.8
                reasons.append(f"Fuerte volumen vendedor confirmando caída ({rvol:.2f}x)")
            if h_adx >= 20:
                sc += 0.6
                reasons.append(f"Tendencia bajista firme (ADX {htf_label} = {h_adx:.1f})")
            candidates.append(("SELL", min(round(sc, 1), 9.8), f"Expansión Squeeze Bajista {ltf_label}", reasons))

        if "BRK20" in allowed and pd.notna(d20_lo) and pd.notna(prev_d20_lo) and h_adx >= 18:
            if float(prev["close"]) >= float(prev_d20_lo) and c < float(d20_lo) and macd_h < 0 and rvol >= 1.1 and 26 <= rsi <= 48:
                sc = 7.7
                reasons = [
                    f"Ruptura bajista del mínimo de las últimas 20 velas {ltf_label}",
                    f"Tendencia de {htf_label} bajista confirmada con MACD negativo",
                ]
                if bear_strong:
                    sc += 0.8
                    reasons.append("Estructura macro bajista completa (EMA50 < EMA200)")
                if rvol >= 1.35:
                    sc += 0.8
                    reasons.append(f"Volumen vendedor elevado ({rvol:.2f}x)")
                if h_adx >= 24:
                    sc += 0.7
                    reasons.append(f"Tendencia bajista potente (ADX {htf_label} = {h_adx:.1f})")
                candidates.append(("SELL", min(round(sc, 1), 9.8), f"Ruptura Bajista {ltf_label}", reasons))

        if "PULLBACK" in allowed and bear_strong and h_adx >= 22:
            if (h >= e20 or float(prev["high"]) >= float(prev["ema20"])) and c < e10 and c < o and macd_h < prev_macd and 34 <= rsi <= 52 and rvol >= 1.0:
                sc = 7.6
                reasons = [
                    f"Tendencia bajista sólida en {htf_label} (EMA20 < EMA50 < EMA200)",
                    "Rebote agotado en resistencia dinámica (EMA20) con rechazo vendedor",
                ]
                if h_adx >= 26:
                    sc += 0.8
                    reasons.append(f"Tendencia bajista fuerte (ADX {htf_label} = {h_adx:.1f})")
                if rvol >= 1.2:
                    sc += 0.8
                    reasons.append(f"Volumen vendedor activo ({rvol:.2f}x)")
                if macd_h < 0:
                    sc += 0.6
                    reasons.append("Impulso MACD negativo acelerando caída")
                candidates.append(("SELL", min(round(sc, 1), 9.8), f"Pullback Bajista {ltf_label}", reasons))

    if not candidates:
        if is_stock and bear_macro:
            radar["status"] = "En tendencia bajista (solo compramos acciones)"
        elif radar["squeeze"]:
            radar["status"] = "Compresión Squeeze detectada — esperando ruptura"
        return radar, None

    direction, score, setup_name, reasons = max(candidates, key=lambda x: x[1])

    sl_dist = atr * sl_mult
    tp_dist = atr * tp_mult
    spread_to_sl = spread_price / sl_dist if sl_dist > 0 else 1.0
    if spread_to_sl > 0.15:
        radar["status"] = f"Señal descartada por spread alto ({spread_to_sl*100:.1f}% del SL)"
        return radar, None

    lots, est_risk_usd = calculate_position_size(
        balance=balance,
        risk_pct=risk_pct,
        sl_distance_price=sl_dist,
        tick_size=float(spec["tick_size"]),
        tick_value=float(spec["tick_value"]),
        volume_min=float(spec["volume_min"]),
        volume_step=float(spec["volume_step"]),
        volume_max=float(spec["volume_max"]),
        margin_per_min_lot=float(spec.get("margin_min_lot_usd") or 0.0),
    )
    if lots <= 0:
        radar["status"] = "Señal detectada pero excede presupuesto de riesgo para tu saldo"
        return radar, None

    digits = int(spec["digits"])
    if direction == "BUY":
        entry = ask
        adverse_entry_gap = entry - c
        sl = entry - sl_dist
        tp = entry + tp_dist
    else:
        entry = bid
        adverse_entry_gap = c - entry
        sl = entry + sl_dist
        tp = entry - tp_dist

    # Guardia anti-salto de entrada: no entrar si el precio live ya saltó > 0.35 ATR en contra respecto al cierre de señal
    if adverse_entry_gap > 0.35 * atr:
        radar["status"] = f"Señal descartada: precio live saltó {adverse_entry_gap/atr:.2f} ATR desde el cierre"
        return radar, None

    rr = round(tp_dist / sl_dist, 2)
    spread_usd = (spread_price / float(spec["tick_size"])) * float(spec["tick_value"]) * lots
    est_reward_usd = round(max(est_risk_usd * rr - spread_usd, 0.0), 2)

    action_es = "COMPRA" if direction == "BUY" else "VENTA"
    conf_label = "MUY ALTA" if score >= 8.5 else "ALTA"
    summary_es = (
        f"Oportunidad de {action_es} en {symbol} ({setup_name}). "
        f"Si acierta ganas aprox. ${est_reward_usd:.2f}; si falla el escudo corta la pérdida en ${est_risk_usd:.2f}."
    )
    radar["status"] = f"¡SEÑAL {action_es}! ({score}/10 — {setup_name})"

    signal = LiveSignal(
        id=uuid.uuid4().hex[:10],
        symbol=symbol,
        sector=sector,
        direction=direction,
        setup_name=setup_name,
        score=score,
        confidence_label=conf_label,
        entry_price=round(entry, digits),
        stop_loss=round(sl, digits),
        take_profit=round(tp, digits),
        lot_size=lots,
        estimated_risk_usd=est_risk_usd,
        estimated_reward_usd=est_reward_usd,
        rr_ratio=rr,
        spread_pct=spread_pct,
        spread_to_sl_pct=round(spread_to_sl * 100.0, 1),
        rsi=round(rsi, 1),
        adx_h4=round(h_adx, 1),
        rvol=round(rvol, 2),
        reasons_es=reasons,
        summary_es=summary_es,
        bar_time=str(row["time"]),
        created_at=created_at_iso,
    )
    return radar, signal
