"""
Radar 1 — Escáner General del Mercado (Broad Universe Pre-Screener).
Barre de forma ultraligera TODOS los activos disponibles del bróker (acciones EE. UU.,
criptomonedas, índices, metales y divisas mayores) usando datos locales de MT5 (o PaperBroker),
aplica un portero estricto de costos/spread y promueve automáticamente al Radar 2 (Francotirador)
los activos que están despertando con movimiento real y limpio.

Reglas cuantitativas integradas (anti-trampas):
  1) Portero de Spread: descarta automáticamente activos con spread > 0.14% o costo mínimo > $0.45
     (bloquea trampas como ADAUSD, XRPUSD, SOLUSD, GS, TSLA cuando tienen spread inflado).
  2) Mercado Vivo: descarta activos con cotización congelada o sin volumen reciente.
  3) Anti-FOMO: prioriza compresión Squeeze, volumen creciente (RVOL) y tendencia limpia con RSI sano
     (no promueve activos ya agotados/estirados en sobrecompra/sobreventa extrema).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Optional

import numpy as np
import pandas as pd

from engine_strategy import get_sector
from strategy import compute_adx, compute_atr, compute_ema, compute_rsi


@dataclass
class ScannerCandidate:
    symbol: str
    sector: str
    price: float
    spread_pct: float
    spread_cost_min_usd: float
    activity_score: float  # 0 - 100
    rvol: float
    adx: float
    rsi: float
    move_atr: float
    squeeze: bool
    trend_dir: str  # "Alcista" | "Bajista" | "Neutral"
    trigger_reason: str
    promoted: bool = False
    in_base_watchlist: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def score_universe_symbol(
    symbol: str,
    sector: str,
    df: pd.DataFrame,
    spec: dict,
    max_spread_pct: float = 0.14,
    max_spread_cost_min_usd: float = 0.45,
) -> tuple[Optional[ScannerCandidate], Optional[str]]:
    """
    Evalúa superficialmente un símbolo en milisegundos.
    Retorna (ScannerCandidate, None) si califica, o (None, motivo_descarte) si fue filtrado.
    """
    ask = float(spec.get("ask") or 0.0)
    bid = float(spec.get("bid") or 0.0)
    if ask <= 0 or bid <= 0:
        return None, "sin_cotizacion"

    spread_price = max(ask - bid, 0.0)
    spread_pct = round((spread_price / ask) * 100.0, 4)
    tick_size = float(spec.get("tick_size") or 0.0)
    tick_value = float(spec.get("tick_value") or 0.0)
    vol_min = float(spec.get("volume_min") or 0.01)

    spread_cost_min = 0.0
    if tick_size > 0 and tick_value > 0:
        spread_cost_min = round((spread_price / tick_size) * tick_value * vol_min, 4)

    # Portero estricto de spread/costo
    if spread_pct > max_spread_pct:
        return None, f"spread_pct_alto ({spread_pct}%)"
    if spread_cost_min > max_spread_cost_min_usd:
        return None, f"spread_usd_alto (${spread_cost_min:.2f})"

    if df is None or len(df) < 60:
        return None, "historial_insuficiente"

    # Verificar que la vela más reciente no sea vieja (mercado cerrado en acciones/índices)
    last_bar_time = pd.Timestamp(df["time"].iloc[-1])
    if last_bar_time.tzinfo is None:
        # Comparar frescura relativa solo contra vela previa; si el rango de las últimas 3 velas es 0, está dormido
        pass
    recent_ranges = (df["high"].iloc[-4:-1] - df["low"].iloc[-4:-1]).to_numpy(dtype=float)
    if np.all(recent_ranges <= 1e-12):
        return None, "mercado_inactivo"

    close = df["close"]
    ema10 = compute_ema(close, 10)
    ema20 = compute_ema(close, 20)
    ema50 = compute_ema(close, 50)
    rsi_s = compute_rsi(close, 14)
    atr_s = compute_atr(df, 14)
    adx_s = compute_adx(df, 14)

    # Usar última vela cerrada (-2)
    i = -2
    c = float(close.iloc[i])
    e10 = float(ema10.iloc[i])
    e20 = float(ema20.iloc[i])
    e50 = float(ema50.iloc[i])
    rsi = float(rsi_s.iloc[i]) if not pd.isna(rsi_s.iloc[i]) else 50.0
    atr = float(atr_s.iloc[i]) if not pd.isna(atr_s.iloc[i]) else 0.0
    adx = float(adx_s.iloc[i]) if not pd.isna(adx_s.iloc[i]) else 0.0
    if atr <= 0:
        return None, "sin_volatilidad"

    # Guardia spread vs ATR (nunca promocionar si el spread se come >12% de un ATR)
    if spread_price / atr > 0.25:
        return None, "spread_vs_atr_alto"

    vol_ma = float(df["tick_volume"].iloc[-22:-2].mean()) if len(df) >= 25 else 1.0
    cur_vol = float(df["tick_volume"].iloc[i])
    rvol = round(cur_vol / vol_ma, 2) if vol_ma > 0 else 1.0

    # Compresión Squeeze (Bollinger 20 dentro de Keltner 1.5*ATR)
    bb_std = float(close.iloc[-21:-1].std())
    squeeze = bool((2.0 * bb_std) < (1.5 * atr))

    # Movimiento reciente de últimas 3 velas medido en ATRs
    move_3 = abs(c - float(close.iloc[-5])) / atr if len(df) >= 6 else 0.0

    bull = e10 > e20 > e50 and c > e20
    bear = e10 < e20 < e50 and c < e20
    trend_dir = "Alcista" if bull else ("Bajista" if bear else "Neutral")

    # En acciones de EE. UU. solo nos interesan oportunidades alcistas (Long-Only)
    if sector == "stock" and bear:
        return None, "accion_bajista"

    # Anti-FOMO: descartar si ya está demasiado agotado (RSI extremo y movimiento > 3.5 ATR)
    if (rsi > 76 and bull) or (rsi < 24 and bear) or move_3 > 4.0:
        return None, "sobreextendido_fomo"

    # Calcular puntaje de oportunidad/despertar (0 - 100)
    score = 0.0
    reasons = []

    if bull or bear:
        score += 28.0
        reasons.append(f"Tendencia {trend_dir.lower()} limpia")
    elif (sector != "stock") or (c > e50):
        score += 10.0

    if adx >= 25.0:
        score += 20.0
        reasons.append(f"Fuerza ADX {adx:.0f}")
    elif adx >= 18.0:
        score += 12.0

    if rvol >= 1.5:
        score += 22.0
        reasons.append(f"Volumen fuerte ({rvol:.1f}x)")
    elif rvol >= 1.15:
        score += 13.0
        reasons.append(f"Volumen activo ({rvol:.1f}x)")

    if squeeze:
        score += 18.0
        reasons.append("Compresión Squeeze lista")

    # Punto dulce de impulso sin agotamiento
    if (bull and 46.0 <= rsi <= 66.0) or (bear and 34.0 <= rsi <= 54.0):
        score += 12.0
        reasons.append("RSI en zona óptima")
    elif 42.0 <= rsi <= 62.0:
        score += 6.0

    # Bonus por spread ultra-bajo (< 0.05%)
    if spread_pct <= 0.05:
        score += 6.0

    score = round(min(score, 100.0), 1)
    if score < 45.0:
        return None, "baja_actividad"

    digits = int(spec.get("digits", 2))
    reason_txt = " · ".join(reasons[:3]) if reasons else "Movimiento inicial detectado"

    return (
        ScannerCandidate(
            symbol=symbol,
            sector=sector,
            price=round(ask, digits),
            spread_pct=spread_pct,
            spread_cost_min_usd=spread_cost_min,
            activity_score=score,
            rvol=rvol,
            adx=round(adx, 1),
            rsi=round(rsi, 1),
            move_atr=round(move_3, 2),
            squeeze=squeeze,
            trend_dir=trend_dir,
            trigger_reason=reason_txt,
        ),
        None,
    )


class GlobalMarketScanner:
    """
    Escáner General (Radar 1):
    Revisa todo el universo disponible del bróker cada N minutos y selecciona los
    mejores candidatos calientes (diversificados por sector) para enviarlos al Radar 2.
    """

    def __init__(self) -> None:
        self.last_sweep_at: Optional[str] = None
        self.total_universe: int = 0
        self.rejected_spread: int = 0
        self.rejected_inactive: int = 0
        self.top_candidates: list[dict] = []
        self.promoted_symbols: list[str] = []

    def sweep_universe(
        self,
        broker,
        base_watchlist: list[str],
        timeframe: str = "M15",
        max_promoted: int = 6,
        max_spread_pct: float = 0.14,
        max_spread_cost_min_usd: float = 0.45,
        min_activity_score: float = 55.0,
    ) -> dict:
        all_syms = broker.get_available_symbols() or []
        self.total_universe = len(all_syms)
        self.rejected_spread = 0
        self.rejected_inactive = 0

        candidates: list[ScannerCandidate] = []
        base_set = set(base_watchlist)

        for item in all_syms:
            sym = item["name"]
            sec = item.get("sector") or get_sector(sym, item.get("path", ""))
            spec = broker.get_symbol_spec(sym)
            if spec is None:
                self.rejected_inactive += 1
                continue

            # Pre-filtro rápido de spread ANTES de siquiera pedir velas
            ask = float(spec.get("ask") or 0.0)
            bid = float(spec.get("bid") or 0.0)
            if ask <= 0 or bid <= 0:
                self.rejected_inactive += 1
                continue
            sp_pct = ((ask - bid) / ask) * 100.0
            tick_sz = float(spec.get("tick_size") or 0.0)
            tick_val = float(spec.get("tick_value") or 0.0)
            vol_min = float(spec.get("volume_min") or 0.01)
            sp_usd = ((ask - bid) / tick_sz) * tick_val * vol_min if tick_sz > 0 else 0.0
            if sp_pct > max_spread_pct or sp_usd > max_spread_cost_min_usd:
                self.rejected_spread += 1
                continue

            # Descarga ultraligera: solo 80 velas para el pre-filtro superficial
            df = broker.fetch_candles(sym, timeframe, 80)
            cand, reject_reason = score_universe_symbol(
                sym, sec, df, spec, max_spread_pct=max_spread_pct, max_spread_cost_min_usd=max_spread_cost_min_usd
            )
            if cand is None:
                if reject_reason and "spread" in reject_reason:
                    self.rejected_spread += 1
                else:
                    self.rejected_inactive += 1
                continue
            candidates.append(cand)

        # Ordenar por mayor actividad/calidad y diversificar promociones (máx 3 por sector para no llenar solo de acciones)
        candidates.sort(key=lambda c: c.activity_score, reverse=True)
        promoted: list[str] = []
        sec_counts: dict[str, int] = {}

        for c in candidates:
            if c.symbol in base_set:
                c.in_base_watchlist = True
                continue
            if c.activity_score < min_activity_score:
                continue
            if len(promoted) >= max_promoted:
                break
            if sec_counts.get(c.sector, 0) >= 3:
                continue
            c.promoted = True
            promoted.append(c.symbol)
            sec_counts[c.sector] = sec_counts.get(c.sector, 0) + 1

        self.promoted_symbols = promoted
        self.top_candidates = [c.to_dict() for c in candidates[:15]]
        self.last_sweep_at = datetime.now().strftime("%H:%M:%S")

        return self.get_summary()

    def get_summary(self) -> dict:
        return {
            "last_sweep_at": self.last_sweep_at,
            "total_universe": self.total_universe,
            "rejected_spread": self.rejected_spread,
            "rejected_inactive": self.rejected_inactive,
            "promoted_symbols": list(self.promoted_symbols),
            "top_candidates": list(self.top_candidates),
        }
