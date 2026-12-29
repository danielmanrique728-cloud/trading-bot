"""
Diario Forense y Estudio Automático Post-Operación (Trade Learning Journal).
Cada vez que se cierra una transacción —positiva o negativa— este módulo analiza automáticamente:
  1. Por qué decidió entrar el bot (setup, tendencia H1, régimen, eficiencia ER, volumen, noticias, Radar 1 vs Lista fija).
  2. Qué ocurrió después de entrar (MFE máximo a favor, MAE máximo en contra, duración, si el volumen murió o aceleró).
  3. Diagnóstico de patrones estructurados y lección accionable en español claro (tanto para aciertos como para fallos).
Persiste los estudios en SQLite (via StateStore) y en reports/trade_journal.md.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from engine_strategy import LiveSignal, get_sector, prepare_mtf_features
from regime_detector import compute_kaufman_er, detect_market_regime


TAG_LABELS_ES: dict[str, str] = {
    "clean_follow_through": "Impulso limpio hasta objetivo",
    "strong_h1_trend": "Tendencia H1 fuerte y alineada",
    "healthy_efficiency": "Dirección limpia (ER >= 0.12)",
    "volume_confirmation": "Volumen acompañó tras la entrada",
    "low_efficiency_chop": "Rango lateral muerto (ER < 0.12)",
    "flat_h1_ema20": "EMA20 H1 plana o contra tendencia",
    "oversized_signal_bar": "Vela de señal gigante (> 2.3 ATR)",
    "ny_open_whipsaw": "Latigazo de apertura NY (1ra vela)",
    "adverse_entry_gap": "Salto adverso entre cierre y precio live",
    "volume_dried_up": "Volumen se secó tras la entrada",
    "reversed_after_profit": "Llegó a ir ganando (+0.6R+) y se devolvió",
    "immediate_reversal": "Reversión inmediata sin impulso (MFE < 0.4R)",
    "off_watchlist_auto": "Activo descubierto por Radar 1 (Auto)",
    "valid_setup_normal_stop": "Setup técnicamente válido (stop estadístico normal)",
}


def build_entry_context(
    sig: LiveSignal,
    feat: Optional[pd.DataFrame] = None,
    regime_info: Any = None,
    auto_discovered: bool = False,
) -> dict[str, Any]:
    """Captura el estado exacto del gráfico, régimen y decisión en el instante de abrir la operación."""
    ctx: dict[str, Any] = {
        "signal_id": sig.id,
        "symbol": sig.symbol,
        "sector": sig.sector,
        "direction": sig.direction,
        "setup_name": sig.setup_name,
        "score": sig.score,
        "entry_price": sig.entry_price,
        "stop_loss": sig.stop_loss,
        "take_profit": sig.take_profit,
        "lot_size": sig.lot_size,
        "estimated_risk_usd": sig.estimated_risk_usd,
        "estimated_reward_usd": sig.estimated_reward_usd,
        "rr_ratio": sig.rr_ratio,
        "rsi": sig.rsi,
        "adx_htf": sig.adx_h4,
        "rvol": sig.rvol,
        "spread_pct": sig.spread_pct,
        "spread_to_sl_pct": sig.spread_to_sl_pct,
        "bar_time": sig.bar_time,
        "created_at": sig.created_at,
        "news_note": sig.news_note or "",
        "reasons_es": list(sig.reasons_es or []),
        "summary_es": sig.summary_es,
        "auto_discovered": bool(auto_discovered),
    }

    if regime_info is not None:
        ctx["regime"] = getattr(regime_info, "regime", None)
        ctx["regime_label"] = getattr(regime_info, "label_es", None)
        ctx["regime_er"] = float(getattr(regime_info, "efficiency_ratio", 0.0) or 0.0)
        ctx["regime_atr_ratio"] = float(getattr(regime_info, "atr_ratio", 1.0) or 1.0)

    if feat is not None and len(feat) >= 3:
        row = feat.iloc[-2]
        atr = float(row.get("atr", 0.0) or 0.0)
        h = float(row.get("high", 0.0) or 0.0)
        l = float(row.get("low", 0.0) or 0.0)
        c = float(row.get("close", 0.0) or 0.0)
        if atr > 0:
            ctx["atr"] = round(atr, 5)
            ctx["candle_range_atr"] = round((h - l) / atr, 2)
            gap = (sig.entry_price - c) if sig.direction == "BUY" else (c - sig.entry_price)
            ctx["adverse_entry_gap_atr"] = round(gap / atr, 2)
        h_e20 = float(row.get("h_ema20", np.nan))
        h_e20_prev = float(row.get("h_ema20_prev", np.nan))
        if np.isfinite(h_e20) and np.isfinite(h_e20_prev):
            ctx["h_ema20_slope"] = round(h_e20 - h_e20_prev, 5)

    return ctx


def _parse_ts_naive_utc(val: Any) -> Optional[pd.Timestamp]:
    if val is None or val == "":
        return None
    if isinstance(val, (int, float)) and val > 0:
        return pd.Timestamp(datetime.fromtimestamp(float(val), tz=timezone.utc).replace(tzinfo=None))
    try:
        ts = pd.Timestamp(val)
        if ts.tzinfo is not None:
            ts = ts.tz_convert("UTC").tz_localize(None)
        return ts
    except Exception:
        return None


def _detect_exit_reason(trade: dict[str, Any], pnl_usd: float) -> str:
    comment = str(trade.get("comment") or "").lower()
    cr = str(trade.get("close_reason") or "").upper()
    if cr == "TP" or "[tp" in comment:
        return "Take Profit (Objetivo)"
    if cr == "SL" or "[sl" in comment:
        return "Stop Loss (Escudo)"
    if "manual" in comment or cr == "MANUAL":
        return "Cierre Manual"
    if "tiempo" in comment or cr == "TIME":
        return "Cierre por Tiempo"
    return "Objetivo / Ganancia" if pnl_usd > 0 else "Stop / Protección"


def study_closed_trade(
    trade: dict[str, Any],
    entry_ctx: Optional[dict[str, Any]],
    broker: Any,
    ltf_tf: str = "M15",
    htf_tf: str = "H1",
    base_watchlist: Optional[list[str]] = None,
) -> dict[str, Any]:
    """
    Ejecuta el estudio forense completo de una operación recién cerrada (positiva o negativa).
    """
    ctx = dict(entry_ctx or {})
    position_id = int(trade.get("position_id") or trade.get("ticket") or 0)
    symbol = str(trade.get("symbol") or ctx.get("symbol") or "")
    direction = str(trade.get("direction") or ctx.get("direction") or "BUY").upper()
    pnl_usd = round(float(trade.get("profit", 0.0)), 2)
    entry_price = float(trade.get("price_open") or ctx.get("entry_price") or 0.0)
    close_price = float(trade.get("price") or 0.0)
    sl_price = float(ctx.get("stop_loss") or 0.0)
    tp_price = float(ctx.get("take_profit") or 0.0)
    volume = float(trade.get("volume") or ctx.get("lot_size") or 0.0)
    sector = str(ctx.get("sector") or trade.get("sector") or get_sector(symbol))

    if pnl_usd > 0.05:
        outcome = "WIN"
    elif pnl_usd < -0.05:
        outcome = "LOSS"
    else:
        outcome = "BREAKEVEN"

    exit_reason = _detect_exit_reason(trade, pnl_usd)

    # Calcular riesgo 1R en precio y múltiplo R real obtenido
    init_r_price = abs(entry_price - sl_price) if (entry_price > 0 and sl_price > 0) else 0.0
    est_risk_usd = float(ctx.get("estimated_risk_usd") or 0.0)
    r_multiple = None
    if est_risk_usd > 0:
        r_multiple = round(pnl_usd / est_risk_usd, 2)
    elif init_r_price > 0 and close_price > 0:
        diff = (close_price - entry_price) if direction == "BUY" else (entry_price - close_price)
        r_multiple = round(diff / init_r_price, 2)

    open_ts = _parse_ts_naive_utc(trade.get("open_time_ts") or ctx.get("created_at"))
    close_ts = _parse_ts_naive_utc(trade.get("close_time_ts") or trade.get("closed_at") or trade.get("time"))
    bar_ts = _parse_ts_naive_utc(ctx.get("bar_time"))

    duration_min: Optional[int] = None
    if open_ts is not None and close_ts is not None and close_ts >= open_ts:
        duration_min = int(round((close_ts - open_ts).total_seconds() / 60.0))

    # Descargar velas M15/H1 del bróker para medir MFE, MAE, ER, volumen y estructura real
    mfe_r: Optional[float] = None
    mae_r: Optional[float] = None
    mfe_price: Optional[float] = None
    mae_price: Optional[float] = None
    entry_er: Optional[float] = ctx.get("regime_er")
    entry_regime: Optional[str] = ctx.get("regime_label") or ctx.get("regime")
    candle_range_atr: Optional[float] = ctx.get("candle_range_atr")
    adverse_gap_atr: Optional[float] = ctx.get("adverse_entry_gap_atr")
    h_ema20_slope: Optional[float] = ctx.get("h_ema20_slope")
    post_rvol_avg: Optional[float] = None
    bars_in_trade: int = 0

    try:
        df_ltf = broker.fetch_candles(symbol, ltf_tf, 360) if broker is not None else None
        df_htf = broker.fetch_candles(symbol, htf_tf, 260) if broker is not None else None
    except Exception:
        df_ltf, df_htf = None, None

    if df_ltf is not None and df_htf is not None and len(df_ltf) >= 60:
        feat = prepare_mtf_features(df_ltf, df_htf)
        times = pd.to_datetime(feat["time"])
        if times.dt.tz is not None:
            times = times.dt.tz_convert("UTC").dt.tz_localize(None)
        feat = feat.copy()
        feat["time_naive"] = times

        # Localizar la vela exacta de señal (bar_time) o la más cercana a open_ts
        sig_idx: Optional[int] = None
        if bar_ts is not None:
            exact = feat.index[feat["time_naive"] == bar_ts]
            if len(exact) > 0:
                sig_idx = int(exact[0])
        if sig_idx is None and open_ts is not None:
            before = feat.index[feat["time_naive"] <= open_ts]
            if len(before) > 0:
                sig_idx = max(0, int(before[-1]) - 1)

        if sig_idx is not None and sig_idx >= 20:
            row = feat.iloc[sig_idx]
            atr = float(row.get("atr", 0.0) or 0.0)
            if atr > 0:
                if candle_range_atr is None:
                    candle_range_atr = round(float(row["high"] - row["low"]) / atr, 2)
                if adverse_gap_atr is None and entry_price > 0:
                    gap = (entry_price - float(row["close"])) if direction == "BUY" else (float(row["close"]) - entry_price)
                    adverse_gap_atr = round(gap / atr, 2)
                if init_r_price <= 0:
                    init_r_price = 2.0 * atr

            if entry_er is None:
                entry_er = compute_kaufman_er(feat["close"].iloc[: sig_idx + 1], window=20)
            if entry_regime is None and sig_idx + 2 <= len(feat):
                reg = detect_market_regime(feat.iloc[: sig_idx + 2].copy())
                entry_regime = reg.label_es
                if entry_er is None:
                    entry_er = reg.efficiency_ratio

            if h_ema20_slope is None:
                e20 = float(row.get("h_ema20", np.nan))
                e20p = float(row.get("h_ema20_prev", np.nan))
                if np.isfinite(e20) and np.isfinite(e20p):
                    h_ema20_slope = round(e20 - e20p, 5)

            # Ventana de velas durante la vida de la operación
            start_bar_idx = min(sig_idx + 1, len(feat) - 1)
            if close_ts is not None:
                after = feat.iloc[start_bar_idx:]
                during = after[after["time_naive"] <= close_ts + pd.Timedelta(minutes=15)]
                if during.empty:
                    during = feat.iloc[start_bar_idx : start_bar_idx + 1]
            else:
                during = feat.iloc[start_bar_idx : min(start_bar_idx + 12, len(feat))]

            bars_in_trade = len(during)
            if not during.empty and entry_price > 0 and init_r_price > 0:
                hi_max = float(during["high"].max())
                lo_min = float(during["low"].min())
                if direction == "BUY":
                    mfe_price = hi_max
                    mae_price = lo_min
                    mfe_r = round((hi_max - entry_price) / init_r_price, 2)
                    mae_r = round((lo_min - entry_price) / init_r_price, 2)
                else:
                    mfe_price = lo_min
                    mae_price = hi_max
                    mfe_r = round((entry_price - lo_min) / init_r_price, 2)
                    mae_r = round((entry_price - hi_max) / init_r_price, 2)
                post_rvol_avg = round(float(during["rvol"].mean()), 2)

    # --- Clasificación automática de patrones y diagnóstico ---
    tags: list[str] = []
    auto_disc = bool(ctx.get("auto_discovered", False))
    if not auto_disc and base_watchlist is not None and symbol and symbol not in set(base_watchlist):
        auto_disc = True
    if auto_disc:
        tags.append("off_watchlist_auto")

    adx_htf = float(ctx.get("adx_htf") or 0.0)
    entry_rvol = float(ctx.get("rvol") or 0.0)
    if adx_htf >= 25.0:
        tags.append("strong_h1_trend")
    if entry_er is not None:
        if entry_er < 0.12:
            tags.append("low_efficiency_chop")
        elif entry_er >= 0.20:
            tags.append("healthy_efficiency")

    if h_ema20_slope is not None:
        if (direction == "BUY" and h_ema20_slope <= 0) or (direction == "SELL" and h_ema20_slope >= 0):
            tags.append("flat_h1_ema20")

    if candle_range_atr is not None and candle_range_atr > 2.3:
        tags.append("oversized_signal_bar")
    if adverse_gap_atr is not None and adverse_gap_atr > 0.35:
        tags.append("adverse_entry_gap")
    if sector == "stock" and bar_ts is not None and bar_ts.hour == 16 and bar_ts.minute <= 30:
        tags.append("ny_open_whipsaw")
    if post_rvol_avg is not None and entry_rvol > 0:
        if post_rvol_avg < 0.65 * entry_rvol and post_rvol_avg < 0.95:
            tags.append("volume_dried_up")
        elif post_rvol_avg >= 1.1:
            tags.append("volume_confirmation")

    if mfe_r is not None:
        if outcome == "WIN" and mfe_r >= 1.2:
            tags.append("clean_follow_through")
        elif outcome == "LOSS" and mfe_r >= 0.6:
            tags.append("reversed_after_profit")
        elif outcome == "LOSS" and mfe_r < 0.4:
            tags.append("immediate_reversal")

    failure_tags = {
        "low_efficiency_chop",
        "flat_h1_ema20",
        "oversized_signal_bar",
        "ny_open_whipsaw",
        "adverse_entry_gap",
        "volume_dried_up",
    }
    found_flaws = [t for t in tags if t in failure_tags]
    if outcome == "LOSS" and not found_flaws:
        tags.append("valid_setup_normal_stop")

    # --- Redacción clara en español ---
    setup_name = str(ctx.get("setup_name") or trade.get("open_comment") or "Estrategia del Bot")
    action_es = "COMPRA" if direction == "BUY" else "VENTA"
    origin_es = "descubierto por Radar 1 (Auto)" if auto_disc else "de tu lista fija (Radar 2)"

    reasons_list = ctx.get("reasons_es") or []
    if reasons_list:
        decision_summary_es = (
            f"El bot ejecutó {action_es} en {symbol} ({origin_es}) con el patrón «{setup_name}» "
            f"(confianza {ctx.get('score', '—')}/10) porque detectó: {'; '.join(reasons_list)}."
        )
    else:
        decision_summary_es = (
            f"Operación de {action_es} en {symbol} ({origin_es}) abierta en {entry_price} "
            f"con {volume} lotes ({setup_name})."
        )

    beh_parts = [f"Cerró por {exit_reason} en {close_price} con resultado ${pnl_usd:+.2f}"]
    if r_multiple is not None:
        beh_parts[0] += f" ({r_multiple:+.2f}R)"
    if duration_min is not None:
        beh_parts.append(f"duró {duration_min} min ({bars_in_trade} velas {ltf_tf})")
    if mfe_r is not None and mae_r is not None:
        beh_parts.append(f"llegó a un máximo a favor de {mfe_r:+.2f}R y máximo en contra de {mae_r:+.2f}R")
    if entry_er is not None:
        beh_parts.append(f"eficiencia direccional al entrar ER={entry_er:.2f}")
    if post_rvol_avg is not None:
        beh_parts.append(f"volumen promedio durante el trade {post_rvol_avg:.2f}x")
    what_happened_es = " · ".join(beh_parts) + "."

    if outcome == "WIN":
        win_drivers = [TAG_LABELS_ES[t] for t in tags if t in ("clean_follow_through", "strong_h1_trend", "healthy_efficiency", "volume_confirmation")]
        drivers_txt = ", ".join(win_drivers) if win_drivers else "alineación limpia entre tendencia H1 y rebote M15"
        lesson_es = (
            f"Patrón ganador confirmado: {drivers_txt}. "
            f"Este es exactamente el tipo de configuración limpia que debemos priorizar y repetir."
        )
    elif outcome == "LOSS":
        if found_flaws:
            flaws_txt = "; ".join(TAG_LABELS_ES[t] for t in found_flaws)
            lesson_es = (
                f"Fallos detectados en la entrada: {flaws_txt}. "
                f"No repetir entradas con estas debilidades (los filtros de régimen ER >= 0.12, pendiente H1 y anti-latigazo están diseñados para bloquearlos)."
            )
        elif "reversed_after_profit" in tags:
            lesson_es = (
                f"La entrada arrancó a favor (+{mfe_r:.2f}R) pero perdió fuerza antes del objetivo. "
                f"Monitorear si este patrón se repite en futuras operaciones antes de ajustar el TP o el breakeven."
            )
        else:
            lesson_es = (
                "La entrada cumplió las reglas técnicas y estadísticas (sin fallos estructurales evidentes). "
                "El Stop Loss protegió el capital en -1R: en trading real incluso con 65-70% de acierto existen stops normales."
            )
    else:
        lesson_es = "Operación cerrada prácticamente en punto de equilibrio (sin ganancia ni pérdida relevante)."

    entry_record = {
        "position_id": position_id,
        "ticket": int(trade.get("ticket") or position_id),
        "symbol": symbol,
        "sector": sector,
        "direction": direction,
        "setup_name": setup_name,
        "auto_discovered": auto_disc,
        "status": "studied",
        "outcome": outcome,
        "pnl_usd": pnl_usd,
        "r_multiple": r_multiple,
        "volume": volume,
        "entry_price": entry_price,
        "close_price": close_price,
        "stop_loss": sl_price,
        "take_profit": tp_price,
        "exit_reason": exit_reason,
        "duration_min": duration_min,
        "mfe_r": mfe_r,
        "mae_r": mae_r,
        "mfe_price": mfe_price,
        "mae_price": mae_price,
        "entry_er": entry_er,
        "entry_regime": entry_regime,
        "candle_range_atr": candle_range_atr,
        "adverse_gap_atr": adverse_gap_atr,
        "h_ema20_slope": h_ema20_slope,
        "entry_rsi": ctx.get("rsi"),
        "entry_rvol": entry_rvol or None,
        "post_rvol_avg": post_rvol_avg,
        "adx_htf": adx_htf or None,
        "news_note": ctx.get("news_note") or "",
        "tags": tags,
        "tag_labels_es": [TAG_LABELS_ES.get(t, t) for t in tags],
        "decision_summary_es": decision_summary_es,
        "what_happened_es": what_happened_es,
        "lesson_es": lesson_es,
        "opened_at": open_ts.strftime("%Y-%m-%d %H:%M UTC") if open_ts is not None else str(ctx.get("created_at") or ""),
        "closed_at": close_ts.strftime("%Y-%m-%d %H:%M UTC") if close_ts is not None else str(trade.get("time") or ""),
        "studied_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
    }
    return entry_record


def summarize_journal_patterns(entries: list[dict[str, Any]]) -> dict[str, Any]:
    """Resume qué patrones están generando ganancias y cuáles están provocando pérdidas."""
    studied = [e for e in entries if e.get("status") == "studied"]
    wins = [e for e in studied if e.get("outcome") == "WIN"]
    losses = [e for e in studied if e.get("outcome") == "LOSS"]

    win_tags: Counter[str] = Counter()
    loss_tags: Counter[str] = Counter()
    for e in wins:
        for lbl in e.get("tag_labels_es", []):
            win_tags[lbl] += 1
    for e in losses:
        for lbl in e.get("tag_labels_es", []):
            loss_tags[lbl] += 1

    mfes = [float(e["mfe_r"]) for e in studied if e.get("mfe_r") is not None]
    maes = [float(e["mae_r"]) for e in studied if e.get("mae_r") is not None]
    net_pnl = round(sum(float(e.get("pnl_usd") or 0.0) for e in studied), 2)

    return {
        "total_studied": len(studied),
        "wins": len(wins),
        "losses": len(losses),
        "win_rate_pct": round(len(wins) / len(studied) * 100.0, 1) if studied else 0.0,
        "net_pnl_usd": net_pnl,
        "avg_mfe_r": round(sum(mfes) / len(mfes), 2) if mfes else 0.0,
        "avg_mae_r": round(sum(maes) / len(maes), 2) if maes else 0.0,
        "top_win_patterns": [{"label": k, "count": v} for k, v in win_tags.most_common(4)],
        "top_loss_patterns": [{"label": k, "count": v} for k, v in loss_tags.most_common(4)],
    }


def append_journal_markdown(reports_dir: Path, entry: dict[str, Any]) -> Path:
    """Guarda cada estudio en reports/trade_journal.md para revisión histórica legible."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    md_path = reports_dir / "trade_journal.md"
    marker = f"<!-- POS:{entry['position_id']} -->"
    if md_path.exists():
        existing = md_path.read_text(encoding="utf-8")
        if marker in existing:
            return md_path
    else:
        md_path.write_text("# Diario de Aprendizaje Automático (Estudio Post-Operación)\n\n", encoding="utf-8")

    icon = "✅ POSITIVA" if entry["outcome"] == "WIN" else ("❌ NEGATIVA" if entry["outcome"] == "LOSS" else "➖ NEUTRA")
    block = (
        f"{marker}\n"
        f"## {icon} · #{entry['position_id']} {entry['direction']} {entry['symbol']} (${entry['pnl_usd']:+.2f})\n"
        f"- **Cierre:** {entry['closed_at']} ({entry['exit_reason']})\n"
        f"- **Precios:** Entrada `{entry['entry_price']}` · Cierre `{entry['close_price']}` · SL `{entry['stop_loss']}` · TP `{entry['take_profit']}`\n"
        f"- **Por qué entró:** {entry['decision_summary_es']}\n"
        f"- **Qué pasó:** {entry['what_happened_es']}\n"
        f"- **Patrones detectados:** {', '.join(entry.get('tag_labels_es') or ['—'])}\n"
        f"- **Lección aprendida:** {entry['lesson_es']}\n\n---\n\n"
    )
    with md_path.open("a", encoding="utf-8") as f:
        f.write(block)
    return md_path
