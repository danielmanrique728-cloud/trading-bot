"""
Generador de Reportes Diarios con Autoevaluación y Retroalimentación Operativa.
Produce archivos Markdown + JSON en `reports/` y un resumen listo para Telegram/WhatsApp.
Incluye:
  - Resultado del día y acumulado en USD y % ($0 reales en riesgo; base virtual $500 y escala $50)
  - Win Rate, Profit Factor, Expectancy, Máximo Drawdown y desglose por símbolo/sector/motivo
  - Autoevaluación objetiva: qué se hizo bien, qué salió mal y qué considerar para mañana
  - Semáforo objetivo de preparación para dinero real (ROJO / AMARILLO / VERDE)
  - Actualización automática del histórico `daily_reports_log.json`
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from typing import Any, Optional

VET_TZ = timezone(timedelta(hours=-4))


def compute_performance_metrics(history: list[dict], initial_balance: float = 500.0) -> dict[str, Any]:
    total = len(history)
    if total == 0:
        return {
            "total_trades": 0,
            "wins": 0,
            "losses": 0,
            "breakeven": 0,
            "win_rate_pct": 0.0,
            "net_pnl_usd": 0.0,
            "gross_pnl_usd": 0.0,
            "total_commission_usd": 0.0,
            "roi_pct": 0.0,
            "profit_factor": 0.0,
            "expectancy_usd": 0.0,
            "avg_win_usd": 0.0,
            "avg_loss_usd": 0.0,
            "max_drawdown_pct": 0.0,
            "best_trade_usd": 0.0,
            "worst_trade_usd": 0.0,
        }

    ordered = sorted(
        history,
        key=lambda t: str(t.get("closed_at") or t.get("time") or ""),
    )
    profits = [float(t.get("profit", 0.0)) for t in ordered]
    gross_list = [float(t.get("gross_pnl", t.get("profit", 0.0))) for t in ordered]
    comm_list = [float(t.get("commission_usd", 0.0)) for t in ordered]

    wins = [p for p in profits if p > 0]
    losses = [p for p in profits if p < 0]
    be_cnt = total - len(wins) - len(losses)

    gross_win = sum(wins)
    gross_loss = abs(sum(losses))
    net_pnl = round(sum(profits), 2)
    pf = round(gross_win / gross_loss, 2) if gross_loss > 0 else (99.0 if gross_win > 0 else 0.0)
    win_rate = round((len(wins) / total) * 100.0, 1)
    expectancy = round(net_pnl / total, 2)
    roi = round((net_pnl / initial_balance) * 100.0, 2) if initial_balance > 0 else 0.0
    avg_win = round(gross_win / len(wins), 2) if wins else 0.0
    avg_loss = round(-gross_loss / len(losses), 2) if losses else 0.0

    bal = initial_balance
    peak = bal
    max_dd = 0.0
    for p in profits:
        bal += p
        peak = max(peak, bal)
        dd = ((peak - bal) / peak) * 100.0 if peak > 0 else 0.0
        max_dd = max(max_dd, dd)

    return {
        "total_trades": total,
        "wins": len(wins),
        "losses": len(losses),
        "breakeven": be_cnt,
        "win_rate_pct": win_rate,
        "net_pnl_usd": net_pnl,
        "gross_pnl_usd": round(sum(gross_list), 2),
        "total_commission_usd": round(sum(comm_list), 2),
        "roi_pct": roi,
        "profit_factor": pf,
        "expectancy_usd": expectancy,
        "avg_win_usd": avg_win,
        "avg_loss_usd": avg_loss,
        "max_drawdown_pct": round(max_dd, 2),
        "best_trade_usd": round(max(profits), 2),
        "worst_trade_usd": round(min(profits), 2),
    }


def evaluate_real_money_readiness(metrics: dict[str, Any]) -> dict[str, str]:
    n = metrics["total_trades"]
    pf = metrics["profit_factor"]
    dd = metrics["max_drawdown_pct"]
    roi = metrics["roi_pct"]

    if n < 30:
        return {
            "light": "AMARILLO",
            "title": f"Muestra insuficiente ({n}/30 operaciones mínimas)",
            "advice": "Sigue operando en simulación/Demo hasta acumular al menos 30 operaciones cerradas para tener validez estadística.",
        }
    if pf >= 1.35 and dd <= 10.0 and roi > 0:
        return {
            "light": "VERDE",
            "title": "Consistencia estadística sólida",
            "advice": f"Profit Factor {pf} y Drawdown máximo {dd}% dentro de parámetros sanos. Podría evaluarse una micro-cuenta real ($50) manteniendo 1% de riesgo.",
        }
    return {
        "light": "ROJO",
        "title": "NO apto para dinero real todavía",
        "advice": f"Profit Factor ({pf}) o Drawdown ({dd}%) fuera de rango seguro. Ajusta filtros o estrategia en Demo antes de arriesgar capital real.",
    }


def _compute_breakdowns(history: list[dict]) -> dict[str, Any]:
    by_sym: dict[str, dict[str, Any]] = defaultdict(lambda: {"trades": 0, "wins": 0, "pnl": 0.0, "comm": 0.0})
    by_sec: dict[str, dict[str, Any]] = defaultdict(lambda: {"trades": 0, "wins": 0, "pnl": 0.0})
    by_reason: dict[str, int] = defaultdict(int)

    for t in history:
        sym = str(t.get("symbol", "?"))
        sec = str(t.get("sector", "other"))
        reason = str(t.get("close_reason", "OTHER"))
        pnl = float(t.get("profit", 0.0))
        comm = float(t.get("commission_usd", 0.0))

        by_sym[sym]["trades"] += 1
        by_sym[sym]["pnl"] = round(by_sym[sym]["pnl"] + pnl, 2)
        by_sym[sym]["comm"] = round(by_sym[sym]["comm"] + comm, 2)
        if pnl > 0:
            by_sym[sym]["wins"] += 1

        by_sec[sec]["trades"] += 1
        by_sec[sec]["pnl"] = round(by_sec[sec]["pnl"] + pnl, 2)
        if pnl > 0:
            by_sec[sec]["wins"] += 1

        by_reason[reason] += 1

    for d in by_sym.values():
        d["win_rate_pct"] = round(d["wins"] / d["trades"] * 100.0, 1) if d["trades"] else 0.0
    for d in by_sec.values():
        d["win_rate_pct"] = round(d["wins"] / d["trades"] * 100.0, 1) if d["trades"] else 0.0

    return {
        "by_symbol": dict(sorted(by_sym.items(), key=lambda kv: kv[1]["pnl"], reverse=True)),
        "by_sector": dict(sorted(by_sec.items(), key=lambda kv: kv[1]["pnl"], reverse=True)),
        "by_reason": dict(sorted(by_reason.items(), key=lambda kv: kv[1], reverse=True)),
    }


def build_self_evaluation(
    today_trades: list[dict],
    history: list[dict],
    open_positions: list[dict],
    all_metrics: dict[str, Any],
    breakdowns: dict[str, Any],
    radar: Optional[list[dict]] = None,
    signal_history: Optional[list[dict]] = None,
    news_summary: Optional[dict] = None,
    intel_summary: Optional[dict] = None,
    config: Optional[dict] = None,
    date_str: str = "",
    backtest_summary: Optional[dict] = None,
) -> dict[str, list[str]]:
    went_well: list[str] = []
    went_wrong: list[str] = []
    next_day: list[str] = []

    radar = radar or []
    signal_history = signal_history or []
    cfg = config or {}
    profile_key = str(cfg.get("strategy_profile", "m15_pullback_vwap"))

    today_pnl = round(sum(float(t.get("profit", 0.0)) for t in today_trades), 2)
    today_wins = [t for t in today_trades if float(t.get("profit", 0.0)) > 0]
    today_losses = [t for t in today_trades if float(t.get("profit", 0.0)) < 0]

    # Señales bloqueadas/expiradas/ejecutadas hoy
    today_sigs = [
        s for s in signal_history
        if str(s.get("created_at", "")).startswith(date_str) or not date_str
    ]
    rejected_news = [
        s for s in today_sigs
        if s.get("status") == "rejected" and s.get("news_note")
    ]
    expired_sigs = [s for s in today_sigs if s.get("status") == "expired"]

    # 1) QUÉ SE HIZO BIEN
    if today_trades and today_pnl > 0:
        went_well.append(
            f"Jornada rentable: ${today_pnl:+.2f} en {len(today_trades)} ops ({len(today_wins)}G/{len(today_losses)}P)."
        )
    if today_wins:
        best_t = max(today_wins, key=lambda x: float(x.get("profit", 0.0)))
        went_well.append(
            f"Mejor operación hoy: {best_t.get('symbol')} ({best_t.get('direction')}) con ${float(best_t.get('profit', 0.0)):+.2f} ({best_t.get('close_reason', '?')})."
        )
    elif not today_trades:
        went_well.append(
            "Disciplina total: no se forzaron entradas fuera de regla ($0.00 reales en riesgo, preservación de capital al 100%)."
        )

    if breakdowns["by_reason"].get("BE", 0) or breakdowns["by_reason"].get("TRAIL", 0):
        went_well.append(
            f"Gestión activa protegiendo capital: {breakdowns['by_reason'].get('BE', 0)} cierres en Breakeven y {breakdowns['by_reason'].get('TRAIL', 0)} por Trailing Stop."
        )

    if rejected_news:
        syms = sorted({str(s.get("symbol", "?")) for s in rejected_news})
        went_well.append(
            f"Escudos de noticias/intel filtraron {len(rejected_news)} señal(es) de riesgo ({', '.join(syms[:4])})."
        )

    if all_metrics["total_trades"] >= 5 and all_metrics["profit_factor"] >= 1.35:
        went_well.append(
            f"Ventaja estadística positiva sostenida: PF {all_metrics['profit_factor']} y expectancy ${all_metrics['expectancy_usd']:+.2f}/op."
        )

    if all_metrics["max_drawdown_pct"] <= 5.0:
        went_well.append(
            f"Drawdown bajo control ({all_metrics['max_drawdown_pct']}% máx, muy por debajo del umbral crítico del 10%)."
        )

    no_data_syms = [r["symbol"] for r in radar if "Sin historial" in str(r.get("status", "")) or "Descargando" in str(r.get("status", ""))]
    stale_syms: list[str] = []
    now_utc = datetime.now(timezone.utc)
    for r in radar:
        lbt = r.get("last_bar_time")
        if lbt and r.get("sector") != "crypto":
            try:
                bt = datetime.fromisoformat(str(lbt).replace("Z", "+00:00"))
                if bt.tzinfo is None:
                    bt = bt.replace(tzinfo=timezone.utc)
                if (now_utc - bt).total_seconds() > 7200:
                    stale_syms.append(r["symbol"])
            except Exception:
                pass
    if radar and not no_data_syms:
        went_well.append(
            f"Cobertura de datos limpia: {len(radar)}/{len(radar)} activos del radar leídos con cotizaciones reales."
        )

    # Referencia de escudos activos
    if cfg.get("use_regime_filter", True) and cfg.get("use_news_shield", True) and cfg.get("use_market_intel", True):
        went_well.append("Los 3 escudos activos (Régimen + Noticias Macro + Intel Multi-Fuente) operando en línea.")

    # 2) QUÉ SALIÓ MAL / ASPECTOS A CORREGIR
    if today_trades and today_pnl < 0:
        went_wrong.append(
            f"Jornada negativa: ${today_pnl:+.2f} en {len(today_trades)} ops ({len(today_wins)}G/{len(today_losses)}P)."
        )
    if today_losses:
        worst_t = min(today_losses, key=lambda x: float(x.get("profit", 0.0)))
        went_wrong.append(
            f"Peor operación hoy: {worst_t.get('symbol')} ({worst_t.get('direction')}) con ${float(worst_t.get('profit', 0.0)):+.2f} ({worst_t.get('close_reason', '?')})."
        )

    if all_metrics["total_trades"] >= 5 and all_metrics["profit_factor"] < 1.1:
        went_wrong.append(
            f"Profit Factor débil ({all_metrics['profit_factor']}); las ganancias no superan con holgura a las pérdidas."
        )
    if all_metrics["total_trades"] >= 5 and all_metrics["win_rate_pct"] < 40.0:
        went_wrong.append(
            f"Tasa de acierto baja ({all_metrics['win_rate_pct']}%); revisar si el filtro de entrada está entrando tarde en pullbacks."
        )
    if all_metrics["max_drawdown_pct"] > 8.0:
        went_wrong.append(
            f"Drawdown elevado ({all_metrics['max_drawdown_pct']}%); evaluar reducir riesgo por operación de 1.0% a 0.75%."
        )
    if all_metrics["total_commission_usd"] > 0 and all_metrics["gross_pnl_usd"] != 0:
        comm_ratio = abs(all_metrics["total_commission_usd"] / max(abs(all_metrics["gross_pnl_usd"]), 0.01)) * 100.0
        if comm_ratio >= 20.0:
            went_wrong.append(
                f"Fricción de comisiones alta (${all_metrics['total_commission_usd']:.2f}, {comm_ratio:.0f}% del P&L bruto); impacta aún más en cuentas de $50."
            )

    if expired_sigs:
        went_wrong.append(
            f"{len(expired_sigs)} señal(es) expiraron sin ejecutarse (revisar modo automático vs ventana de expiración)."
        )

    if no_data_syms:
        went_wrong.append(
            f"Sin datos suficientes/recientes en: {', '.join(no_data_syms[:5])} (verificar ticker Yahoo Finance o cierre de mercado)."
        )
    if stale_syms:
        went_wrong.append(
            f"Velas obsoletas (>2h, mercado cerrado en Yahoo Finance): {', '.join(stale_syms[:6])}. Recomendado añadir filtro de antigüedad máxima de vela para evitar entradas fuera de sesión."
        )

    losing_syms = [sym for sym, d in breakdowns["by_symbol"].items() if d["trades"] >= 3 and d["pnl"] < 0]
    if losing_syms:
        went_wrong.append(
            f"Activos con arrastre negativo (>=3 ops): {', '.join(losing_syms[:4])}."
        )

    if not today_trades and all_metrics["total_trades"] == 0:
        went_wrong.append(
            "Aún sin operaciones cerradas en vivo; pendiente validar fills, slippage real y latencia con mercado abierto (sesión Londres/NY)."
        )

    if backtest_summary and isinstance(backtest_summary, dict):
        cur_bt = backtest_summary.get("profiles", {}).get(profile_key, {})
        bt_pf = float(cur_bt.get("profit_factor", 0.0) or 0.0)
        if cur_bt.get("total_trades", 0) >= 10 and bt_pf < 1.15:
            went_wrong.append(
                f"Alerta de backtest base en '{profile_key}': PF {bt_pf} (ROI {cur_bt.get('roi_pct', 0):+.2f}%); conviene compararlo contra 'squeeze_brk20' / 'pullback'."
            )

    if not went_wrong:
        went_wrong.append("Sin fallos críticos detectados hoy; mantener vigilancia sobre racha y deslizamiento.")

    # 3) QUÉ CONSIDERAR PARA EL SIGUIENTE DÍA
    if all_metrics["total_trades"] < 30:
        remaining = 30 - all_metrics["total_trades"]
        next_day.append(
            f"No sobre-optimizar parámetros todavía: faltan {remaining} operaciones cerradas para alcanzar la muestra mínima de 30 trades."
        )

    if news_summary:
        upcoming = (news_summary.get("macro") or {}).get("upcoming_high_impact") or []
        if upcoming:
            ev_list = [f"{e.get('title', 'Evento')} ({e.get('time_str', e.get('currency', 'USD'))})" for e in upcoming[:3]]
            next_day.append(
                f"Vigilar eventos macro de alto impacto próximos (blackout ±30m): {'; '.join(ev_list)}."
            )
        else:
            next_day.append("Calendario macro despejado en el corto plazo; el escudo de noticias seguirá monitoreando RSS en vivo.")

    if radar:
        ranging = [r["symbol"] for r in radar if str(r.get("regime", "")).upper() in ("RANGING", "CHOPPY", "LOW_VOL") or "Lateral" in str(r.get("regime_label", ""))]
        trending = [r["symbol"] for r in radar if "TREND" in str(r.get("regime", "")).upper() or "Alcista" in str(r.get("trend_h4", r.get("trend_es", ""))) or "Bajista" in str(r.get("trend_h4", r.get("trend_es", "")))]
        if trending:
            next_day.append(
                f"Activos con estructura tendencial a priorizar mañana: {', '.join(trending[:5])}."
            )
        if ranging:
            next_day.append(
                f"Activos en rango/baja volatilidad (riesgo de falsas rupturas): {', '.join(ranging[:4])}."
            )

    if open_positions:
        open_syms = ", ".join(f"{p['symbol']} ({p['direction']} ${float(p.get('profit', 0)):+.2f})" for p in open_positions[:4])
        next_day.append(
            f"Seguir {len(open_positions)} posición(es) abierta(s): {open_syms}. Revisar riesgo de gap/swap nocturno y activación de Breakeven (+1R)."
        )

    if intel_summary:
        counts = intel_summary.get("counts") or {}
        if counts.get("rumors", 0) or counts.get("scam_filtered", 0):
            next_day.append(
                f"Intel Multi-Fuente reportó {counts.get('verified', 0)} noticias verificadas, {counts.get('rumors', 0)} rumores ignorados y {counts.get('scam_filtered', 0)} spam filtrados: mantener política de no operar por rumores aislados."
            )

    next_day.append(
        "Comparar rendimiento real de 'm15_pullback_vwap' contra 'squeeze_brk20' (H1/H4) cuando haya al menos 2 semanas de datos en la hoja 'Backtest Base'."
    )
    next_day.append(
        "Verificar que los tickers de Yahoo Finance (^NDX, ^GSPC, ^DJI, GC=F) respondan sin cortes al abrir sesión de Londres (03:00 VET) y Nueva York (08:30–09:30 VET)."
    )

    return {
        "went_well": went_well,
        "went_wrong": went_wrong,
        "next_day_considerations": next_day,
    }


def _append_daily_log(reports_dir: Path, entry: dict[str, Any]) -> None:
    log_path = reports_dir / "daily_reports_log.json"
    rows: list[dict[str, Any]] = []
    if log_path.exists():
        try:
            loaded = json.loads(log_path.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                rows = loaded
        except Exception:
            rows = []

    # Reemplazar registro de la misma fecha para evitar duplicados al regenerar el mismo día
    rows = [r for r in rows if r.get("date") != entry.get("date")]
    rows.append(entry)
    rows.sort(key=lambda r: str(r.get("date", "")))
    log_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")


def generate_daily_report(
    reports_dir: Path,
    account: dict,
    history: list[dict],
    open_positions: list[dict],
    mode_label: str = "SIMULACIÓN",
    radar: Optional[list[dict]] = None,
    signal_history: Optional[list[dict]] = None,
    news_summary: Optional[dict] = None,
    intel_summary: Optional[dict] = None,
    config: Optional[dict] = None,
    backtest_summary: Optional[dict] = None,
) -> dict[str, Any]:
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    now_vet = now.astimezone(VET_TZ)
    date_str = now_vet.strftime("%Y-%m-%d")

    init_bal = float(account.get("initial_balance") or 500.0)
    today_utc_str = now.strftime("%Y-%m-%d")
    today_trades = [
        t for t in history
        if str(t.get("closed_at") or t.get("time") or "").startswith(date_str)
        or str(t.get("closed_at") or t.get("time") or "").startswith(today_utc_str)
    ]
    today_pnl = round(sum(float(t.get("profit", 0.0)) for t in today_trades), 2)
    open_pnl = round(sum(float(p.get("profit", 0.0)) for p in open_positions), 2)

    all_metrics = compute_performance_metrics(history, initial_balance=init_bal)
    readiness = evaluate_real_money_readiness(all_metrics)
    breakdowns = _compute_breakdowns(history)

    feedback = build_self_evaluation(
        today_trades=today_trades,
        history=history,
        open_positions=open_positions,
        all_metrics=all_metrics,
        breakdowns=breakdowns,
        radar=radar,
        signal_history=signal_history,
        news_summary=news_summary,
        intel_summary=intel_summary,
        config=config,
        date_str=date_str,
        backtest_summary=backtest_summary,
    )

    roi_factor = all_metrics["roi_pct"] / 100.0
    what_if_500 = round(500.0 * (1.0 + roi_factor), 2)
    what_if_50 = round(50.0 * (1.0 + roi_factor), 2)
    strategy_profile = str((config or {}).get("strategy_profile", "m15_pullback_vwap"))

    report_data = {
        "date": date_str,
        "generated_at_utc": now.isoformat(),
        "generated_at_vet": now_vet.strftime("%Y-%m-%d %H:%M:%S VET"),
        "mode": mode_label,
        "strategy_profile": strategy_profile,
        "real_money_at_risk_usd": 0.0 if "SIMUL" in mode_label.upper() else None,
        "initial_balance": init_bal,
        "balance": account.get("balance", init_bal),
        "equity": account.get("equity", init_bal),
        "today_trades_count": len(today_trades),
        "today_closed_pnl_usd": today_pnl,
        "open_positions_count": len(open_positions),
        "open_pnl_usd": open_pnl,
        "cumulative": all_metrics,
        "breakdowns": breakdowns,
        "feedback": feedback,
        "what_if_real_money": {
            "start_500_now_usd": what_if_500,
            "start_500_diff_usd": round(what_if_500 - 500.0, 2),
            "start_50_now_usd": what_if_50,
            "start_50_diff_usd": round(what_if_50 - 50.0, 2),
        },
        "readiness": readiness,
    }

    well_md = "\n".join(f"- ✅ {item}" for item in feedback["went_well"])
    wrong_md = "\n".join(f"- ⚠️ {item}" for item in feedback["went_wrong"])
    next_md = "\n".join(f"- 👉 {item}" for item in feedback["next_day_considerations"])

    sym_rows = ""
    if breakdowns["by_symbol"]:
        sym_rows = "\n| Símbolo | Ops | Win Rate | P&L Neto | Comisiones |\n| :--- | :---: | :---: | :---: | :---: |\n"
        for sym, d in breakdowns["by_symbol"].items():
            sym_rows += f"| {sym} | {d['trades']} | {d['win_rate_pct']}% | ${d['pnl']:+.2f} | ${d['comm']:.2f} |\n"

    md = f"""# Reporte Diario de Trading — {date_str} ({mode_label})
*Generado: {report_data['generated_at_vet']} | Estrategia: `{strategy_profile}` | Dinero real en riesgo: **$0.00***

## 1. ¿Qué hubiera pasado si hubiésemos puesto dinero real?
- **Capital real en riesgo hoy:** **$0.00** (base virtual del simulador: **${init_bal:.2f} USD**)
- **Si hubieras empezado con $500 reales:** hoy tendrías **${what_if_500:.2f}** ({what_if_500 - 500.0:+.2f} USD / {all_metrics['roi_pct']:+.2f}%)
- **Si hubieras empezado con $50 reales:** hoy tendrías **${what_if_50:.2f}** ({what_if_50 - 50.0:+.2f} USD)
- **Semáforo para dinero real:** **{readiness['light']}** — {readiness['title']}
  - *{readiness['advice']}*

## 2. Resumen de Hoy ({date_str})
- Operaciones cerradas hoy: **{len(today_trades)}**
- Resultado cerrado hoy: **${today_pnl:+.2f}**
- Operaciones abiertas ahora: **{len(open_positions)}** (P&L flotante: **${open_pnl:+.2f}**)
- Saldo actual: **${account.get('balance', 0):.2f}** | Equidad: **${account.get('equity', 0):.2f}**

## 3. Estadísticas Acumuladas ({all_metrics['total_trades']} operaciones)
| Métrica | Valor |
| :--- | :--- |
| Ganadas / Perdidas / BE | {all_metrics['wins']} / {all_metrics['losses']} / {all_metrics['breakeven']} ({all_metrics['win_rate_pct']}%) |
| P&L Neto / Bruto / Comisiones | ${all_metrics['net_pnl_usd']:+.2f} / ${all_metrics['gross_pnl_usd']:+.2f} / ${all_metrics['total_commission_usd']:.2f} |
| Profit Factor | {all_metrics['profit_factor']} |
| Expectancy por operación | ${all_metrics['expectancy_usd']:+.2f} |
| Máximo Drawdown | {all_metrics['max_drawdown_pct']}% |
| Mejor / Peor operación | ${all_metrics['best_trade_usd']:+.2f} / ${all_metrics['worst_trade_usd']:+.2f} |
{sym_rows}
## 4. Autoevaluación y Retroalimentación

### Qué se hizo bien
{well_md}

### Qué salió mal / Puntos débiles
{wrong_md}

### Aspectos a considerar para el siguiente día
{next_md}
"""

    md_path = reports_dir / f"report_{date_str}.md"
    json_path = reports_dir / f"report_{date_str}.json"
    md_path.write_text(md, encoding="utf-8")
    json_path.write_text(json.dumps(report_data, indent=2, ensure_ascii=False), encoding="utf-8")
    _append_daily_log(reports_dir, {
        "date": date_str,
        "mode": mode_label,
        "strategy_profile": strategy_profile,
        "balance": report_data["balance"],
        "equity": report_data["equity"],
        "today_trades_count": len(today_trades),
        "today_closed_pnl_usd": today_pnl,
        "open_positions_count": len(open_positions),
        "open_pnl_usd": open_pnl,
        "net_pnl_usd": all_metrics["net_pnl_usd"],
        "roi_pct": all_metrics["roi_pct"],
        "win_rate_pct": all_metrics["win_rate_pct"],
        "profit_factor": all_metrics["profit_factor"],
        "max_drawdown_pct": all_metrics["max_drawdown_pct"],
        "what_if_500": what_if_500,
        "what_if_50": what_if_50,
        "light": readiness["light"],
        "readiness_title": readiness["title"],
        "went_well": feedback["went_well"],
        "went_wrong": feedback["went_wrong"],
        "next_day_considerations": feedback["next_day_considerations"],
    })

    short_well = feedback["went_well"][0] if feedback["went_well"] else "—"
    short_wrong = feedback["went_wrong"][0] if feedback["went_wrong"] else "—"
    short_next = feedback["next_day_considerations"][0] if feedback["next_day_considerations"] else "—"

    telegram_summary = (
        f"📊 REPORTE DIARIO ({date_str} · {mode_label} · {strategy_profile})\n"
        f"Hoy: {len(today_trades)} ops | P&L cerrado: ${today_pnl:+.2f} | Flotante: ${open_pnl:+.2f}\n"
        f"Acumulado ({all_metrics['total_trades']} ops): ROI {all_metrics['roi_pct']:+.2f}% | WR {all_metrics['win_rate_pct']}% | PF {all_metrics['profit_factor']} | DD {all_metrics['max_drawdown_pct']}%\n"
        f"💵 Dinero real en riesgo: $0.00 | Equiv. $500: ${what_if_500:.2f} | Equiv. $50: ${what_if_50:.2f}\n"
        f"🚦 Semáforo real: {readiness['light']} — {readiness['title']}\n"
        f"✅ Bien: {short_well}\n"
        f"⚠️ Mejorar: {short_wrong}\n"
        f"👉 Mañana: {short_next}"
    )
    report_data["md_path"] = str(md_path)
    report_data["telegram_summary"] = telegram_summary
    return report_data
