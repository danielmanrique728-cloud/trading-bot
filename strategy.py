"""
Motor de Análisis Técnico de Precisión (Confluencia Multi-Temporal).
Compartido entre el backtester y el bot en vivo para garantizar
exactamente el mismo comportamiento en pruebas históricas y en vivo.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Optional

import numpy as np
import pandas as pd


@dataclass
class StrategyConfig:
    # Score mínimo (0-10) para generar una señal válida
    min_score: float = 7.5
    # Fuerza mínima de tendencia en marco superior (ADX)
    min_adx_htf: float = 20.0
    # Multiplicadores ATR para Stop Loss y Take Profit
    sl_atr_mult: float = 1.6
    tp_atr_mult: float = 2.6  # Relación Riesgo/Beneficio base ~1 : 1.625
    # Porcentaje máximo de la cuenta a arriesgar por operación
    risk_pct: float = 1.0
    # Límite máximo del spread como fracción de la distancia al SL
    max_spread_to_sl_ratio: float = 0.18
    # Rango saludable de RSI para evitar comprar en techo o vender en piso
    rsi_buy_min: float = 42.0
    rsi_buy_max: float = 65.0
    rsi_sell_min: float = 35.0
    rsi_sell_max: float = 58.0
    # Mover SL a breakeven cuando la operación alcance esta fracción de R
    breakeven_trigger_r: float = 1.0
    # Cooldown en velas M5 entre señales del mismo símbolo
    cooldown_bars: int = 6


@dataclass
class TradeSignal:
    symbol: str
    direction: str  # "BUY" o "SELL"
    score: float  # 0.0 - 10.0
    setup_name: str
    entry_price: float
    stop_loss: float
    take_profit: float
    atr: float
    rsi: float
    adx_htf: float
    rvol: float
    spread_cost_ratio: float
    rr_ratio: float
    lot_size: float
    estimated_risk_usd: float
    estimated_reward_usd: float
    reasons_es: list[str]
    summary_es: str
    bar_time: str

    def to_dict(self) -> dict:
        return asdict(self)


def compute_ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    # Cuando avg_loss == 0 y avg_gain > 0 (subida pura sin retrocesos), RSI = 100.0
    rsi = rsi.where(~((avg_loss == 0.0) & (avg_gain > 0.0)), 100.0)
    rsi = rsi.where(~((avg_loss == 0.0) & (avg_gain == 0.0)), 50.0)
    return rsi


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high_low = df["high"] - df["low"]
    high_close = (df["high"] - df["close"].shift(1)).abs()
    low_close = (df["low"] - df["close"].shift(1)).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()


def compute_adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    up_move = df["high"].diff()
    down_move = -df["low"].diff()

    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    atr = compute_atr(df, period)
    plus_di = 100.0 * pd.Series(plus_dm, index=df.index).ewm(alpha=1.0 / period, adjust=False).mean() / atr.replace(0.0, np.nan)
    minus_di = 100.0 * pd.Series(minus_dm, index=df.index).ewm(alpha=1.0 / period, adjust=False).mean() / atr.replace(0.0, np.nan)

    dx = (100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)).fillna(0.0)
    return dx.ewm(alpha=1.0 / period, adjust=False).mean()


def compute_intraday_vwap(df: pd.DataFrame) -> pd.Series:
    typical_price = (df["high"] + df["low"] + df["close"]) / 3.0
    vol = df["tick_volume"].replace(0, 1).astype(float)
    day_key = df["time"].dt.floor("D")
    cum_pv = (typical_price * vol).groupby(day_key).cumsum()
    cum_vol = vol.groupby(day_key).cumsum()
    return cum_pv / cum_vol


def prepare_ltf_indicators(df_m5: pd.DataFrame) -> pd.DataFrame:
    df = df_m5.copy()
    df["ema9"] = compute_ema(df["close"], 9)
    df["ema21"] = compute_ema(df["close"], 21)
    df["ema50"] = compute_ema(df["close"], 50)
    df["ema200"] = compute_ema(df["close"], 200)
    df["rsi"] = compute_rsi(df["close"], 14)
    df["atr"] = compute_atr(df, 14)
    df["adx"] = compute_adx(df, 14)
    df["vwap"] = compute_intraday_vwap(df)
    vol_ma = df["tick_volume"].rolling(20, min_periods=5).mean().replace(0, np.nan)
    df["rvol"] = (df["tick_volume"] / vol_ma).fillna(1.0)
    df["swing_low_10"] = df["low"].rolling(10, min_periods=5).min()
    df["swing_high_10"] = df["high"].rolling(10, min_periods=5).max()
    return df


def prepare_htf_indicators(df_htf: pd.DataFrame) -> pd.DataFrame:
    df = df_htf.copy()
    df["htf_ema20"] = compute_ema(df["close"], 20)
    df["htf_ema50"] = compute_ema(df["close"], 50)
    df["htf_ema200"] = compute_ema(df["close"], 200)
    df["htf_adx"] = compute_adx(df, 14)
    df["htf_rsi"] = compute_rsi(df["close"], 14)
    return df


def merge_htf_into_ltf(df_m5: pd.DataFrame, df_m15: pd.DataFrame, df_h1: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """
    Alinea marcos superiores (M15 y H1) sobre cada vela M5 usando merge_asof
    SIN lookahead: solo se usan velas superiores ya cerradas antes del cierre de M5.
    """
    ltf = prepare_ltf_indicators(df_m5).sort_values("time").reset_index(drop=True)
    m15 = prepare_htf_indicators(df_m15).sort_values("time").reset_index(drop=True)

    # Shift M15 by 1 bar so we strictly use the LAST COMPLETED M15 bar (zero lookahead!)
    m15_cols = ["htf_ema20", "htf_ema50", "htf_ema200", "htf_adx", "htf_rsi", "close"]
    m15_shifted = m15[["time"]].copy()
    for c in m15_cols:
        m15_shifted[f"m15_{c.replace('htf_', '')}"] = m15[c].shift(1)

    merged = pd.merge_asof(ltf, m15_shifted, on="time", direction="backward")

    if df_h1 is not None and len(df_h1) > 50:
        h1 = prepare_htf_indicators(df_h1).sort_values("time").reset_index(drop=True)
        h1_shifted = pd.DataFrame({
            "time": h1["time"],
            "h1_ema20": h1["htf_ema20"].shift(1),
            "h1_ema50": h1["htf_ema50"].shift(1),
            "h1_close": h1["close"].shift(1),
            "h1_adx": h1["htf_adx"].shift(1),
        })
        merged = pd.merge_asof(merged, h1_shifted, on="time", direction="backward")
    else:
        merged["h1_ema20"] = merged["m15_ema20"]
        merged["h1_ema50"] = merged["m15_ema50"]
        merged["h1_close"] = merged["m15_close"]
        merged["h1_adx"] = merged["m15_adx"]

    return merged


def calculate_position_size(
    balance: float,
    risk_pct: float,
    sl_distance_price: float,
    tick_size: float,
    tick_value: float,
    volume_min: float,
    volume_step: float,
    volume_max: float,
    margin_per_min_lot: float,
    max_margin_pct: float = 0.25,
) -> tuple[float, float]:
    """
    Calcula el tamaño exacto de lote para no exceder risk_pct del saldo
    ni usar más de max_margin_pct del margen libre.
    Retorna (lot_size, estimated_risk_usd).
    """
    if sl_distance_price <= 0 or tick_size <= 0 or tick_value <= 0 or balance <= 0:
        return 0.0, 0.0

    risk_budget_usd = balance * (risk_pct / 100.0)
    loss_per_one_lot = (sl_distance_price / tick_size) * tick_value
    if loss_per_one_lot <= 0:
        return 0.0, 0.0

    raw_lots = risk_budget_usd / loss_per_one_lot

    # Limitar también por margen disponible (nunca usar >25% de la cuenta en margen)
    if margin_per_min_lot > 0 and volume_min > 0:
        margin_per_one_lot = margin_per_min_lot / volume_min
        max_lots_by_margin = (balance * max_margin_pct) / margin_per_one_lot
        raw_lots = min(raw_lots, max_lots_by_margin)

    # Redondear hacia abajo al múltiplo de volume_step
    steps = np.floor(raw_lots / volume_step)
    lots = round(steps * volume_step, 6)

    if lots < volume_min:
        # Verificar si el lote mínimo respeta al menos 1.8x del presupuesto de riesgo y el límite de margen
        min_lot_risk = loss_per_one_lot * volume_min
        if min_lot_risk <= risk_budget_usd * 1.6 and (margin_per_min_lot <= balance * max_margin_pct):
            lots = volume_min
        else:
            return 0.0, 0.0

    lots = min(lots, volume_max)
    est_risk = round(loss_per_one_lot * lots, 2)
    return lots, est_risk


def evaluate_bar(
    symbol: str,
    row: pd.Series,
    prev: pd.Series,
    prev2: pd.Series,
    spread_price: float,
    balance: float,
    symbol_spec: dict,
    cfg: StrategyConfig,
) -> Optional[TradeSignal]:
    """
    Evalúa la vela cerrada más reciente (row) con sus 2 velas previas.
    Devuelve TradeSignal si alcanza confluencia de alta precisión (>= cfg.min_score),
    o None si no hay oportunidad clara.
    """
    required = ("ema9", "ema21", "ema50", "rsi", "atr", "vwap", "m15_ema20", "m15_ema50", "m15_adx")
    for k in required:
        if pd.isna(row.get(k)) or pd.isna(prev.get(k)):
            return None

    atr = float(row["atr"])
    close = float(row["close"])
    open_p = float(row["open"])
    high = float(row["high"])
    low = float(row["low"])
    if atr <= 0 or close <= 0:
        return None

    m15_adx = float(row["m15_adx"])
    h1_adx = float(row.get("h1_adx", m15_adx)) if not pd.isna(row.get("h1_adx")) else m15_adx
    rsi = float(row["rsi"])
    rvol = float(row["rvol"]) if not pd.isna(row.get("rvol")) else 1.0

    # Filtro 1: Evitar mercados muertos/laterales sin dirección
    if m15_adx < cfg.min_adx_htf:
        return None

    # Filtro 2: Determinar sesgo direccional estricto en M15 + H1
    m15_bull = (row["m15_ema20"] > row["m15_ema50"]) and (row["m15_close"] > row["m15_ema50"])
    m15_bear = (row["m15_ema20"] < row["m15_ema50"]) and (row["m15_close"] < row["m15_ema50"])

    h1_bull = (row["h1_ema20"] >= row["h1_ema50"]) and (row["h1_close"] >= row["h1_ema50"])
    h1_bear = (row["h1_ema20"] <= row["h1_ema50"]) and (row["h1_close"] <= row["h1_ema50"])

    direction = None
    if m15_bull and h1_bull and row["ema21"] > row["ema50"]:
        direction = "BUY"
    elif m15_bear and h1_bear and row["ema21"] < row["ema50"]:
        direction = "SELL"
    else:
        return None

    # Filtro 3: Verificar patrón de retroceso + rechazo/confirmación en M5 (NO perseguir velas estiradas)
    candle_range = max(high - low, 1e-9)
    body = abs(close - open_p)
    ema9 = float(row["ema9"])
    ema21 = float(row["ema21"])
    vwap = float(row["vwap"])

    score = 0.0
    reasons: list[str] = []

    if direction == "BUY":
        # Retroceso reciente hacia zona EMA9 / EMA21 / VWAP en esta vela o la anterior
        touched_zone = (
            low <= ema21 + 0.35 * atr
            or prev["low"] <= prev["ema21"] + 0.35 * atr
            or low <= vwap + 0.35 * atr
        )
        # Confirmación alcista real: cierra verde, por encima de EMA9 y con cuerpo sólido
        bullish_confirm = (
            close > open_p
            and close > ema9
            and close > ema21
            and (close - low) / candle_range >= 0.55
            and body >= 0.25 * atr
        )
        # No comprar si ya está demasiado lejos de EMA21 (> 1.8 ATR)
        not_overextended = (close - ema21) <= 1.8 * atr
        # RSI en zona sana (con espacio para subir)
        rsi_ok = cfg.rsi_buy_min <= rsi <= cfg.rsi_buy_max and rsi > float(prev["rsi"])

        if not (touched_zone and bullish_confirm and not_overextended and rsi_ok):
            return None

        # Sistema de puntuación de confluencia (0 - 10)
        score += 2.5  # Alineación M15 + H1 + M5
        reasons.append("Tendencia alcista alineada en gráficos de 5m, 15m y 1h")

        if close > vwap:
            score += 1.5
            reasons.append("Precio operando por encima del VWAP institucional")
        elif abs(close - vwap) <= 0.5 * atr:
            score += 0.8
            reasons.append("Precio rebotando justo en la zona del VWAP")

        if m15_adx >= 25.0:
            score += 1.5
            reasons.append(f"Fuerza de tendencia sólida (ADX 15m = {m15_adx:.1f})")
        else:
            score += 0.9
            reasons.append(f"Tendencia moderada activa (ADX 15m = {m15_adx:.1f})")

        # Rebote limpio con mecha inferior o envolvente
        lower_wick = min(open_p, close) - low
        if lower_wick >= 0.35 * candle_range or close > float(prev["high"]):
            score += 1.5
            reasons.append("Vela de confirmación fuerte rechazando la zona de soporte")
        else:
            score += 0.8
            reasons.append("Vela alcista retomando control sobre la media rápida")

        # Volumen relativo
        if rvol >= 1.2:
            score += 1.5
            reasons.append(f"Volumen superior al promedio ({rvol:.2f}x)")
        elif rvol >= 0.85:
            score += 0.8
            reasons.append(f"Volumen saludable ({rvol:.2f}x)")

        # RSI en punto dulce (48-60)
        if 48.0 <= rsi <= 60.0:
            score += 1.0
            reasons.append(f"Impulso sano sin sobrecompra (RSI = {rsi:.1f})")
        else:
            score += 0.5

        # Estructura limpia: close > ema200 si existe
        if not pd.isna(row.get("ema200")) and close > float(row["ema200"]):
            score += 0.5

        # Niveles exactos: SL basado en ATR y mínimo reciente
        entry = close + spread_price  # Compra entra en Ask
        raw_sl = min(low - 0.3 * atr, entry - cfg.sl_atr_mult * atr)
        # Limitar SL máximo a 2.2 ATR para no distorsionar riesgo
        sl_dist = min(max(entry - raw_sl, cfg.sl_atr_mult * atr * 0.85), 2.2 * atr)
        sl = entry - sl_dist
        tp_dist = sl_dist * (cfg.tp_atr_mult / cfg.sl_atr_mult)
        tp = entry + tp_dist

    else:  # SELL
        touched_zone = (
            high >= ema21 - 0.35 * atr
            or prev["high"] >= prev["ema21"] - 0.35 * atr
            or high >= vwap - 0.35 * atr
        )
        bearish_confirm = (
            close < open_p
            and close < ema9
            and close < ema21
            and (high - close) / candle_range >= 0.55
            and body >= 0.25 * atr
        )
        not_overextended = (ema21 - close) <= 1.8 * atr
        rsi_ok = cfg.rsi_sell_min <= rsi <= cfg.rsi_sell_max and rsi < float(prev["rsi"])

        if not (touched_zone and bearish_confirm and not_overextended and rsi_ok):
            return None

        score += 2.5
        reasons.append("Tendencia bajista alineada en gráficos de 5m, 15m y 1h")

        if close < vwap:
            score += 1.5
            reasons.append("Precio operando por debajo del VWAP institucional")
        elif abs(close - vwap) <= 0.5 * atr:
            score += 0.8
            reasons.append("Precio rechazado justo en la zona del VWAP")

        if m15_adx >= 25.0:
            score += 1.5
            reasons.append(f"Fuerza de tendencia bajista sólida (ADX 15m = {m15_adx:.1f})")
        else:
            score += 0.9
            reasons.append(f"Tendencia bajista moderada (ADX 15m = {m15_adx:.1f})")

        upper_wick = high - max(open_p, close)
        if upper_wick >= 0.35 * candle_range or close < float(prev["low"]):
            score += 1.5
            reasons.append("Vela de rechazo bajista fuerte desde resistencia dinámica")
        else:
            score += 0.8
            reasons.append("Vela bajista retomando caída bajo la media rápida")

        if rvol >= 1.2:
            score += 1.5
            reasons.append(f"Volumen vendedor superior al promedio ({rvol:.2f}x)")
        elif rvol >= 0.85:
            score += 0.8
            reasons.append(f"Volumen activo ({rvol:.2f}x)")

        if 40.0 <= rsi <= 52.0:
            score += 1.0
            reasons.append(f"Impulso bajista sano sin sobreventa (RSI = {rsi:.1f})")
        else:
            score += 0.5

        if not pd.isna(row.get("ema200")) and close < float(row["ema200"]):
            score += 0.5

        entry = close  # Venta entra en Bid
        raw_sl = max(high + 0.3 * atr, entry + cfg.sl_atr_mult * atr)
        sl_dist = min(max(raw_sl - entry, cfg.sl_atr_mult * atr * 0.85), 2.2 * atr)
        sl = entry + sl_dist
        tp_dist = sl_dist * (cfg.tp_atr_mult / cfg.sl_atr_mult)
        tp = entry - tp_dist

    score = round(min(score, 10.0), 2)
    if score < cfg.min_score:
        return None

    # Guardia anti-spread inflado: nunca operar si el spread devora demasiado del recorrido
    spread_ratio = spread_price / sl_dist if sl_dist > 0 else 1.0
    if spread_ratio > cfg.max_spread_to_sl_ratio:
        return None

    # Cálculo exacto del lote seguro
    lots, est_risk_usd = calculate_position_size(
        balance=balance,
        risk_pct=cfg.risk_pct,
        sl_distance_price=sl_dist,
        tick_size=symbol_spec["tick_size"],
        tick_value=symbol_spec["tick_value"],
        volume_min=symbol_spec["volume_min"],
        volume_step=symbol_spec["volume_step"],
        volume_max=symbol_spec.get("volume_max", 100.0),
        margin_per_min_lot=symbol_spec["margin_min_lot_usd"] or 0.0,
    )
    if lots <= 0:
        return None

    rr = round(tp_dist / sl_dist, 2)
    # Descontar spread estimado de la ganancia neta
    spread_usd = (spread_price / symbol_spec["tick_size"]) * symbol_spec["tick_value"] * lots
    est_reward_usd = round(max(est_risk_usd * rr - spread_usd, 0.0), 2)
    if est_reward_usd <= spread_usd * 2.0:
        return None

    digits = int(symbol_spec.get("digits", 2))
    action_es = "Compra" if direction == "BUY" else "Venta"
    summary_es = (
        f"{action_es} de alta precisión en {symbol} (confianza {score}/10). "
        f"{reasons[0]}; {reasons[1].lower()}. "
        f"Riesgo protegido: ${est_risk_usd:.2f} | Ganancia objetivo: ${est_reward_usd:.2f}."
    )

    return TradeSignal(
        symbol=symbol,
        direction=direction,
        score=score,
        setup_name="Retroceso Multi-Temporal + VWAP/EMA",
        entry_price=round(entry, digits),
        stop_loss=round(sl, digits),
        take_profit=round(tp, digits),
        atr=round(atr, digits + 2),
        rsi=round(rsi, 2),
        adx_htf=round(m15_adx, 2),
        rvol=round(rvol, 2),
        spread_cost_ratio=round(spread_ratio, 4),
        rr_ratio=rr,
        lot_size=lots,
        estimated_risk_usd=est_risk_usd,
        estimated_reward_usd=est_reward_usd,
        reasons_es=reasons,
        summary_es=summary_es,
        bar_time=str(row["time"]),
    )
