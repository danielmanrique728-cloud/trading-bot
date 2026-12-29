"""
Detector Adaptativo de Régimen de Mercado (Market Regime Detector).
Clasifica el estado real de cada activo usando velas cerradas (cero lookahead):
  - TRENDING_BULL / TRENDING_BEAR: tendencia limpia (ADX alto + EMAs alineadas + eficiencia direccional)
  - RANGING: mercado lateral / sin dirección (ADX bajo + baja eficiencia)
  - HIGH_VOLATILITY: expansión anómala de volatilidad (ATR actual >> media histórica)
  - COMPRESSION: volatilidad comprimida (ideal para rupturas Squeeze)

Permite al motor de trading adaptar el tamaño de riesgo (ej. reducir 50% en alta volatilidad)
o bloquear estrategias tendenciales en mercados puramente laterales.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import numpy as np
import pandas as pd


@dataclass
class RegimeAssessment:
    regime: str  # TRENDING_BULL | TRENDING_BEAR | RANGING | HIGH_VOLATILITY | COMPRESSION
    label_es: str
    adx: float
    atr_ratio: float  # ATR actual / ATR promedio 50 velas
    efficiency_ratio: float  # Kaufman ER (0=ruido lateral, 1=tendencia pura)
    risk_multiplier: float  # 0.0 (no operar) .. 1.0 (riesgo normal)
    allow_trend_setups: bool
    allow_squeeze_setups: bool
    note_es: str

    def to_dict(self) -> dict:
        return asdict(self)


def compute_kaufman_er(close: pd.Series, window: int = 20) -> float:
    if len(close) < window + 2:
        return 0.5
    seg = close.iloc[-(window + 1):].to_numpy(dtype=float)
    net_change = abs(seg[-1] - seg[0])
    total_path = float(np.sum(np.abs(np.diff(seg))))
    if total_path <= 1e-12:
        return 0.0
    return round(min(max(net_change / total_path, 0.0), 1.0), 3)


def detect_market_regime(feat: pd.DataFrame) -> RegimeAssessment:
    """
    Evalúa la última vela cerrada (índice -2) de un DataFrame con features MTF
    producido por `prepare_mtf_features`.
    """
    if feat is None or len(feat) < 60:
        return RegimeAssessment(
            regime="RANGING",
            label_es="Sin datos suficientes",
            adx=0.0,
            atr_ratio=1.0,
            efficiency_ratio=0.0,
            risk_multiplier=0.5,
            allow_trend_setups=False,
            allow_squeeze_setups=False,
            note_es="Historial insuficiente para evaluar régimen.",
        )

    closed = feat.iloc[:-1]
    row = closed.iloc[-1]

    adx = float(row.get("h_adx", row.get("adx", 0.0)) or 0.0)
    if not np.isfinite(adx):
        adx = 0.0

    atr_series = closed["atr"].dropna()
    cur_atr = float(row.get("atr", 0.0) or 0.0)
    avg_atr = float(atr_series.tail(50).mean()) if len(atr_series) >= 10 else cur_atr
    atr_ratio = round(cur_atr / avg_atr, 2) if avg_atr > 1e-12 else 1.0

    er = compute_kaufman_er(closed["close"], window=20)
    was_sq = bool(row.get("was_squeeze", False))

    h_e20 = float(row.get("h_ema20", 0.0) or 0.0)
    h_e50 = float(row.get("h_ema50", 0.0) or 0.0)
    h_cl = float(row.get("h_close", 0.0) or 0.0)
    bull = h_e20 > h_e50 and h_cl > h_e50
    bear = h_e20 < h_e50 and h_cl < h_e50

    # 1. Volatilidad extrema: proteger capital reduciendo riesgo a la mitad (o bloqueando si > 2.5x)
    if atr_ratio >= 2.4:
        return RegimeAssessment(
            regime="HIGH_VOLATILITY",
            label_es="Volatilidad Extrema",
            adx=round(adx, 1),
            atr_ratio=atr_ratio,
            efficiency_ratio=er,
            risk_multiplier=0.0,
            allow_trend_setups=False,
            allow_squeeze_setups=False,
            note_es=f"ATR {atr_ratio}x sobre el promedio: mercado errático, entradas bloqueadas.",
        )

    if atr_ratio >= 1.75:
        return RegimeAssessment(
            regime="HIGH_VOLATILITY",
            label_es="Volatilidad Alta",
            adx=round(adx, 1),
            atr_ratio=atr_ratio,
            efficiency_ratio=er,
            risk_multiplier=0.5,
            allow_trend_setups=True,
            allow_squeeze_setups=True,
            note_es=f"ATR {atr_ratio}x elevado: riesgo reducido automáticamente al 50%.",
        )

    # 2. Compresión de volatilidad (Squeeze)
    # Lección validada IS+OOS (PF OOS 2.40 -> 3.70, DD 3.9% -> 2.1%):
    # En compresión solo se permiten pullbacks tendenciales si hay dirección mínima real (ER >= 0.12).
    # Si ER < 0.12 (rango lateral muerto / ruido puro), solo se permiten rupturas Squeeze.
    if was_sq and atr_ratio <= 0.95:
        allow_trend_in_comp = bool(er >= 0.12)
        note_comp = (
            f"Volatilidad comprimida con dirección sana (ER={er:.2f}): entorno óptimo para rupturas o pullbacks."
            if allow_trend_in_comp
            else f"Compresión lateral sin dirección (ER={er:.2f} < 0.12): pullbacks tendenciales bloqueados, solo rupturas Squeeze."
        )
        return RegimeAssessment(
            regime="COMPRESSION",
            label_es="Compresión (Squeeze)" if allow_trend_in_comp else "Compresión Lateral (Sin Dirección)",
            adx=round(adx, 1),
            atr_ratio=atr_ratio,
            efficiency_ratio=er,
            risk_multiplier=1.0,
            allow_trend_setups=allow_trend_in_comp,
            allow_squeeze_setups=True,
            note_es=note_comp,
        )

    # 3. Tendencia saludable
    if adx >= 20.0 and er >= 0.25 and (bull or bear):
        is_bull = bull
        return RegimeAssessment(
            regime="TRENDING_BULL" if is_bull else "TRENDING_BEAR",
            label_es="Tendencia Alcista" if is_bull else "Tendencia Bajista",
            adx=round(adx, 1),
            atr_ratio=atr_ratio,
            efficiency_ratio=er,
            risk_multiplier=1.0,
            allow_trend_setups=True,
            allow_squeeze_setups=True,
            note_es=f"Tendencia limpia (ADX={adx:.1f}, eficiencia={er:.2f}): entorno óptimo.",
        )

    # 4. Mercado lateral / ruido
    return RegimeAssessment(
        regime="RANGING",
        label_es="Lateral / Ruido",
        adx=round(adx, 1),
        atr_ratio=atr_ratio,
        efficiency_ratio=er,
        risk_multiplier=0.6,
        allow_trend_setups=False,
        allow_squeeze_setups=True,
        note_es=f"Mercado sin tendencia clara (ADX={adx:.1f}, ER={er:.2f}): solo rupturas confirmadas.",
    )
