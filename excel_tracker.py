"""
Generador del Excel de seguimiento en tiempo real para la simulación del Bot de Trading.
Crea/actualiza `reports/Trading_Bot_Simulacion_Tracker.xlsx` con 5 hojas profesionales:
  1. Resumen          — KPIs dinámicos, configuración, escudos, radar actual y curva de equity
  2. Reportes Diarios — Histórico diario con autoevaluación (bien / mal / qué considerar mañana)
  3. Operaciones      — Libro completo de trades cerrados + posiciones abiertas + totales con fórmulas
  4. Backtest Base    — Comparativa científica de estrategias con datos históricos reales de Yahoo Finance
  5. Bitácora Señales — Auditoría de señales ejecutadas, rechazadas, bloqueadas por escudos o expiradas
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from typing import Any, Optional

import openpyxl
from openpyxl.chart import LineChart, Reference
from openpyxl.formatting.rule import CellIsRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

VET_TZ = timezone(timedelta(hours=-4))
DEFAULT_XLSX_NAME = "Trading_Bot_Simulacion_Tracker.xlsx"

# Paleta ejecutiva azul marino / pizarra
C_NAVY = "0F172A"
C_SLATE = "1E293B"
C_BLUE = "2563EB"
C_BLUE_LIGHT = "EFF6FF"
C_ROW_ALT = "F8FAFC"
C_BORDER = "CBD5E1"
C_GREEN_BG = "DCFCE7"
C_GREEN_FG = "166534"
C_RED_BG = "FEE2E2"
C_RED_FG = "991B1B"
C_YELLOW_BG = "FEF3C7"
C_YELLOW_FG = "92400E"
C_WHITE = "FFFFFF"
C_MUTED = "475569"

THIN_BORDER = Border(
    left=Side(style="thin", color=C_BORDER),
    right=Side(style="thin", color=C_BORDER),
    top=Side(style="thin", color=C_BORDER),
    bottom=Side(style="thin", color=C_BORDER),
)


def _style_header(cell, text: str, bg: str = C_SLATE, fg: str = C_WHITE, size: int = 10, align: str = "center") -> None:
    cell.value = text
    cell.font = Font(name="Calibri", size=size, bold=True, color=fg)
    cell.fill = PatternFill("solid", fgColor=bg)
    cell.alignment = Alignment(horizontal=align, vertical="center", wrap_text=True)
    cell.border = THIN_BORDER


def _style_cell(
    cell,
    value: Any,
    align: str = "left",
    bold: bool = False,
    color: str = "0F172A",
    bg: Optional[str] = None,
    num_fmt: Optional[str] = None,
    wrap: bool = False,
    size: int = 10,
) -> None:
    cell.value = value
    cell.font = Font(name="Calibri", size=size, bold=bold, color=color)
    if bg:
        cell.fill = PatternFill("solid", fgColor=bg)
    cell.alignment = Alignment(horizontal=align, vertical="center", wrap_text=wrap)
    cell.border = THIN_BORDER
    if num_fmt:
        cell.number_format = num_fmt


def _autofit_columns(ws, min_width: int = 10, max_width: int = 48, extra_widths: Optional[dict[int, int]] = None) -> None:
    extra_widths = extra_widths or {}
    for col_idx in range(1, ws.max_column + 1):
        if col_idx in extra_widths:
            ws.column_dimensions[get_column_letter(col_idx)].width = extra_widths[col_idx]
            continue
        best = min_width
        for row_idx in range(1, ws.max_row + 1):
            val = ws.cell(row=row_idx, column=col_idx).value
            if val is None or (isinstance(val, str) and val.startswith("=")):
                continue
            s = str(val)
            longest_line = max((len(line) for line in s.splitlines()), default=0)
            best = max(best, min(longest_line + 3, max_width))
        ws.column_dimensions[get_column_letter(col_idx)].width = best


def _load_json(path: Path, default: Any) -> Any:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return default
    return default


def build_excel_tracker(
    reports_dir: Path,
    account: dict,
    open_positions: list[dict],
    history: list[dict],
    radar: Optional[list[dict]] = None,
    signal_history: Optional[list[dict]] = None,
    config: Optional[dict] = None,
    backtest_summary: Optional[dict] = None,
    output_path: Optional[Path] = None,
) -> Path:
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    xlsx_path = Path(output_path) if output_path else (reports_dir / DEFAULT_XLSX_NAME)

    radar = radar or []
    signal_history = signal_history or []
    cfg = config or {}
    daily_log: list[dict] = _load_json(reports_dir / "daily_reports_log.json", [])
    drive_meta: dict = _load_json(reports_dir / "drive_sync.json", {})
    if backtest_summary is None:
        backtest_summary = _load_json(reports_dir / "backtest_baseline.json", {})

    init_bal = float(account.get("initial_balance") or cfg.get("paper_initial_balance") or 500.0)
    cur_bal = float(account.get("balance", init_bal))
    cur_eq = float(account.get("equity", cur_bal))
    now_vet = datetime.now(timezone.utc).astimezone(VET_TZ).strftime("%Y-%m-%d %H:%M:%S VET")
    profile_key = str(cfg.get("strategy_profile", "m15_pullback_vwap"))
    drive_url = str(drive_meta.get("web_url") or "")

    wb = openpyxl.Workbook()

    # =========================================================================
    # HOJA 1: RESUMEN (Dashboard Ejecutivo)
    # =========================================================================
    ws_res = wb.active
    ws_res.title = "Resumen"
    ws_res.views.sheetView[0].showGridLines = False

    ws_res.merge_cells("A1:J1")
    c_title = ws_res["A1"]
    c_title.value = "BOT DE TRADING — SIMULACIÓN EN VIVO (PAPER TRADING)"
    c_title.font = Font(name="Calibri", size=16, bold=True, color=C_WHITE)
    c_title.fill = PatternFill("solid", fgColor=C_NAVY)
    c_title.alignment = Alignment(horizontal="center", vertical="center")
    ws_res.row_dimensions[1].height = 36

    ws_res.merge_cells("A2:J2")
    c_sub = ws_res["A2"]
    sub_text = (
        f"Capital real en riesgo: $0.00  |  Base virtual: ${init_bal:,.2f} USD  |  "
        f"Estrategia: {profile_key}  |  Actualizado: {now_vet}"
    )
    if drive_url:
        sub_text += f"  |  Drive synced"
    c_sub.value = sub_text
    c_sub.font = Font(name="Calibri", size=10, italic=True, color=C_WHITE)
    c_sub.fill = PatternFill("solid", fgColor=C_BLUE)
    c_sub.alignment = Alignment(horizontal="center", vertical="center")
    ws_res.row_dimensions[2].height = 22

    # Preparar referencias dinámicas hacia 'Operaciones'
    last_trade_row = max(3, 2 + len(history) + len(open_positions))
    last_daily_row = max(3, 2 + len(daily_log))

    # Bloque KPIs (filas 4-9)
    kpi_defs = [
        # (fila, col_lbl, label, formula_o_valor, num_fmt)
        (4, 1, "Capital Real en Riesgo", 0.0, "$#,##0.00"),
        (4, 3, "Saldo Virtual Inicial", init_bal, "$#,##0.00"),
        (4, 5, "Saldo Virtual Actual", cur_bal, "$#,##0.00"),
        (4, 7, "Equidad Virtual Actual", cur_eq, "$#,##0.00"),
        (4, 9, "P&L Flotante Abierto", float(account.get("profit_open", 0.0)), "+$#,##0.00;-$#,##0.00;$0.00"),
        (6, 1, "P&L Neto Acumulado", f"=SUMIF(Operaciones!B3:B{last_trade_row},\"CERRADA\",Operaciones!Q3:Q{last_trade_row})", "+$#,##0.00;-$#,##0.00;$0.00"),
        (6, 3, "ROI Acumulado (%)", f"=IF(D4>0,B6/D4,0)", "+0.00%;-0.00%;0.00%"),
        (6, 5, "Ops Cerradas", f"=COUNTIF(Operaciones!B3:B{last_trade_row},\"CERRADA\")", "#,##0"),
        (6, 7, "Win Rate (%)", f"=IF(F6>0,COUNTIFS(Operaciones!B3:B{last_trade_row},\"CERRADA\",Operaciones!Q3:Q{last_trade_row},\">0\")/F6,0)", "0.0%"),
        (6, 9, "Profit Factor", f"=IF(SUMIFS(Operaciones!Q3:Q{last_trade_row},Operaciones!B3:B{last_trade_row},\"CERRADA\",Operaciones!Q3:Q{last_trade_row},\"<0\")<0,ABS(SUMIFS(Operaciones!Q3:Q{last_trade_row},Operaciones!B3:B{last_trade_row},\"CERRADA\",Operaciones!Q3:Q{last_trade_row},\">0\")/SUMIFS(Operaciones!Q3:Q{last_trade_row},Operaciones!B3:B{last_trade_row},\"CERRADA\",Operaciones!Q3:Q{last_trade_row},\"<0\")),IF(SUMIFS(Operaciones!Q3:Q{last_trade_row},Operaciones!B3:B{last_trade_row},\"CERRADA\",Operaciones!Q3:Q{last_trade_row},\">0\")>0,99,0))", "0.00"),
        (8, 1, "Equivalente con $500 Reales", "=500*(1+D6)", "$#,##0.00"),
        (8, 3, "Equivalente con $50 Reales", "=50*(1+D6)", "$#,##0.00"),
        (8, 5, "Máx Drawdown (%)", (daily_log[-1]["max_drawdown_pct"] / 100.0) if daily_log else 0.0, "0.00%"),
        (8, 7, "Expectancy / Op ($)", "=IF(F6>0,B6/F6,0)", "+$#,##0.00;-$#,##0.00;$0.00"),
        (8, 9, "Semáforo Dinero Real", daily_log[-1]["light"] if daily_log else "AMARILLO", None),
    ]
    ws_res.row_dimensions[3].height = 10
    for row_i, col_i, lbl, val, fmt in kpi_defs:
        ws_res.merge_cells(start_row=row_i, start_column=col_i, end_row=row_i, end_column=col_i + 1)
        ws_res.merge_cells(start_row=row_i + 1, start_column=col_i, end_row=row_i + 1, end_column=col_i + 1)
        lbl_cell = ws_res.cell(row=row_i, column=col_i, value=lbl)
        lbl_cell.font = Font(name="Calibri", size=9, bold=True, color=C_MUTED)
        lbl_cell.fill = PatternFill("solid", fgColor=C_BLUE_LIGHT)
        lbl_cell.alignment = Alignment(horizontal="center", vertical="center")
        lbl_cell.border = THIN_BORDER
        ws_res.cell(row=row_i, column=col_i + 1).border = THIN_BORDER

        val_cell = ws_res.cell(row=row_i + 1, column=col_i, value=val)
        val_bg = C_WHITE
        val_fg = C_NAVY
        if lbl == "Semáforo Dinero Real":
            s_val = str(val).upper()
            if s_val == "VERDE":
                val_bg, val_fg = C_GREEN_BG, C_GREEN_FG
            elif s_val == "ROJO":
                val_bg, val_fg = C_RED_BG, C_RED_FG
            else:
                val_bg, val_fg = C_YELLOW_BG, C_YELLOW_FG
        val_cell.font = Font(name="Calibri", size=14, bold=True, color=val_fg)
        val_cell.fill = PatternFill("solid", fgColor=val_bg)
        val_cell.alignment = Alignment(horizontal="center", vertical="center")
        val_cell.border = THIN_BORDER
        ws_res.cell(row=row_i + 1, column=col_i + 1).border = THIN_BORDER
        if fmt:
            val_cell.number_format = fmt
        ws_res.row_dimensions[row_i].height = 18
        ws_res.row_dimensions[row_i + 1].height = 28

    # Nota de valores KPI — arreglar referencias de celdas en fórmulas (D4=init_bal, B6=net_pnl, D6=roi, F6=closed_cnt)
    ws_res["A6"].value = "P&L Neto Acumulado"
    # Corregir referencias de las fórmulas (al combinar A6:B6, el valor está en A7; A4:B4->A5, C4:D4->C5, etc.)
    ws_res["A7"].value = f'=SUMIF(Operaciones!B3:B{last_trade_row},"CERRADA",Operaciones!Q3:Q{last_trade_row})'
    ws_res["C7"].value = "=IF(C5>0,A7/C5,0)"
    ws_res["E7"].value = f'=COUNTIF(Operaciones!B3:B{last_trade_row},"CERRADA")'
    ws_res["G7"].value = f'=IF(E7>0,COUNTIFS(Operaciones!B3:B{last_trade_row},"CERRADA",Operaciones!Q3:Q{last_trade_row},">0")/E7,0)'
    ws_res["I7"].value = (
        f'=IF(SUMIFS(Operaciones!Q3:Q{last_trade_row},Operaciones!B3:B{last_trade_row},"CERRADA",Operaciones!Q3:Q{last_trade_row},"<0")<0,'
        f'ABS(SUMIFS(Operaciones!Q3:Q{last_trade_row},Operaciones!B3:B{last_trade_row},"CERRADA",Operaciones!Q3:Q{last_trade_row},">0")/'
        f'SUMIFS(Operaciones!Q3:Q{last_trade_row},Operaciones!B3:B{last_trade_row},"CERRADA",Operaciones!Q3:Q{last_trade_row},"<0")),'
        f'IF(SUMIFS(Operaciones!Q3:Q{last_trade_row},Operaciones!B3:B{last_trade_row},"CERRADA",Operaciones!Q3:Q{last_trade_row},">0")>0,99,0))'
    )
    ws_res["A9"].value = "=500*(1+C7)"
    ws_res["C9"].value = "=50*(1+C7)"
    ws_res["G9"].value = "=IF(E7>0,A7/E7,0)"

    # Sección Parámetros y Escudos (filas 11-19)
    ws_res.row_dimensions[10].height = 12
    ws_res.merge_cells("A11:D11")
    _style_header(ws_res["A11"], "CONFIGURACIÓN Y ESCUDOS ACTIVOS", bg=C_SLATE, align="left")
    ws_res.merge_cells("F11:J11")
    _style_header(ws_res["F11"], "RADAR DE MERCADO EN VIVO (ÚLTIMO ESCANEO)", bg=C_SLATE, align="left")
    ws_res.row_dimensions[11].height = 24

    params_rows = [
        ("Modo Operativo", f"{'AUTOMÁTICO' if cfg.get('mode') == 'auto' else 'COPILOTO'} (Simulación Paper)"),
        ("Estrategia Activa", profile_key),
        ("Riesgo por Operación", f"{cfg.get('risk_pct', 1.0)}%"),
        ("Kill Switch Diario", f"-{cfg.get('daily_max_loss_pct', 3.0)}% o {cfg.get('max_consec_losses', 3)} pérdidas seguidas"),
        ("Máx. Ops / Sector", f"{cfg.get('max_open_trades', 3)} ops / {cfg.get('max_per_sector', 1)} por sector"),
        ("Breakeven / Trailing", f"BE {'ON' if cfg.get('enable_breakeven', True) else 'OFF'} (+{cfg.get('breakeven_trigger_r', 1.0)}R) | Trail {'ON' if cfg.get('enable_trailing', True) else 'OFF'} (+{cfg.get('trailing_start_r', 1.5)}R)"),
        ("Filtro de Régimen", "ACTIVO" if cfg.get("use_regime_filter", True) else "DESACTIVADO"),
        ("Escudo Noticias / Intel", f"Noticias {'ON' if cfg.get('use_news_shield', True) else 'OFF'} | Intel {'ON' if cfg.get('use_market_intel', True) else 'OFF'}"),
    ]
    for idx, (k, v) in enumerate(params_rows, start=12):
        bg = C_ROW_ALT if idx % 2 == 0 else C_WHITE
        ws_res.merge_cells(start_row=idx, start_column=1, end_row=idx, end_column=2)
        ws_res.merge_cells(start_row=idx, start_column=3, end_row=idx, end_column=4)
        _style_cell(ws_res.cell(row=idx, column=1), k, bold=True, bg=bg)
        ws_res.cell(row=idx, column=2).border = THIN_BORDER
        _style_cell(ws_res.cell(row=idx, column=3), v, align="right", bg=bg)
        ws_res.cell(row=idx, column=4).border = THIN_BORDER
        ws_res.row_dimensions[idx].height = 20

    # Tabla Radar (cols F-J)
    radar_headers = ["Símbolo", "Tendencia", "Régimen", "RSI", "Estado"]
    for j, h in enumerate(radar_headers, start=6):
        _style_header(ws_res.cell(row=12, column=j), h, bg=C_BLUE, size=9)
    for idx, r in enumerate(radar[:8], start=13):
        bg = C_ROW_ALT if idx % 2 == 0 else C_WHITE
        _style_cell(ws_res.cell(row=idx, column=6), r.get("symbol", ""), align="center", bold=True, bg=bg, size=9)
        _style_cell(ws_res.cell(row=idx, column=7), r.get("trend_h4", r.get("trend_es", r.get("trend", "—"))), align="center", bg=bg, size=9)
        _style_cell(ws_res.cell(row=idx, column=8), r.get("regime_label", r.get("regime", "—")), align="center", bg=bg, size=9)
        rsi_val = r.get("rsi_h1", r.get("rsi", ""))
        _style_cell(ws_res.cell(row=idx, column=9), round(float(rsi_val), 1) if isinstance(rsi_val, (int, float)) else "—", align="center", bg=bg, size=9)
        _style_cell(ws_res.cell(row=idx, column=10), str(r.get("status", "—"))[:36], align="left", bg=bg, size=9, wrap=True)
        ws_res.row_dimensions[idx].height = 20

    # Nota inferior + link Drive
    ws_res.merge_cells("A22:J22")
    note_text = "Nota: Simulación realista con Yahoo Finance + spread + slippage (1 bps) + comisión ($7/lote). Dinero real en riesgo: $0.00."
    if drive_url:
        note_text += f" | Link Drive: {drive_url}"
    _style_cell(ws_res["A22"], note_text, align="center", color=C_MUTED, bg=C_ROW_ALT, size=9)
    ws_res.row_dimensions[22].height = 20

    # =========================================================================
    # HOJA 2: REPORTES DIARIOS (Autoevaluación)
    # =========================================================================
    ws_day = wb.create_sheet("Reportes Diarios")
    ws_day.views.sheetView[0].showGridLines = True
    ws_day.merge_cells("A1:Q1")
    _style_header(ws_day["A1"], "HISTÓRICO DIARIO Y AUTOEVALUACIÓN (¿Qué hice bien / mal / considerar mañana?)", bg=C_NAVY, size=12)
    ws_day.row_dimensions[1].height = 30

    day_headers = [
        "Fecha", "Modo", "Estrategia", "Saldo ($)", "Equidad ($)", "Ops Hoy",
        "P&L Hoy ($)", "P&L Acum ($)", "ROI (%)", "Win Rate (%)", "Profit Factor",
        "Máx DD (%)", "Equiv. $500", "Equiv. $50", "Semáforo",
        "Qué se hizo bien", "Qué salió mal / Qué considerar mañana",
    ]
    for col_i, h in enumerate(day_headers, start=1):
        _style_header(ws_day.cell(row=2, column=col_i), h, bg=C_SLATE, size=9)
    ws_day.row_dimensions[2].height = 28

    for idx, entry in enumerate(daily_log, start=3):
        bg = C_ROW_ALT if idx % 2 == 0 else C_WHITE
        well_txt = "\n".join(f"• {x}" for x in entry.get("went_well", []))
        wrong_next_parts = []
        if entry.get("went_wrong"):
            wrong_next_parts.append("[MAL] " + " | ".join(entry["went_wrong"]))
        if entry.get("next_day_considerations"):
            wrong_next_parts.append("[MAÑANA] " + " | ".join(entry["next_day_considerations"]))
        wrong_next_txt = "\n".join(wrong_next_parts)

        _style_cell(ws_day.cell(row=idx, column=1), entry.get("date", ""), align="center", bold=True, bg=bg, size=9)
        _style_cell(ws_day.cell(row=idx, column=2), entry.get("mode", "SIMULACIÓN"), align="center", bg=bg, size=9)
        _style_cell(ws_day.cell(row=idx, column=3), entry.get("strategy_profile", ""), align="center", bg=bg, size=9)
        _style_cell(ws_day.cell(row=idx, column=4), float(entry.get("balance", init_bal)), align="right", bg=bg, num_fmt="$#,##0.00", size=9)
        _style_cell(ws_day.cell(row=idx, column=5), float(entry.get("equity", init_bal)), align="right", bg=bg, num_fmt="$#,##0.00", size=9)
        _style_cell(ws_day.cell(row=idx, column=6), int(entry.get("today_trades_count", 0)), align="center", bg=bg, size=9)
        _style_cell(ws_day.cell(row=idx, column=7), float(entry.get("today_closed_pnl_usd", 0.0)), align="right", bg=bg, num_fmt="+$#,##0.00;-$#,##0.00;$0.00", size=9)
        _style_cell(ws_day.cell(row=idx, column=8), float(entry.get("net_pnl_usd", 0.0)), align="right", bg=bg, num_fmt="+$#,##0.00;-$#,##0.00;$0.00", size=9)
        _style_cell(ws_day.cell(row=idx, column=9), float(entry.get("roi_pct", 0.0)) / 100.0, align="right", bg=bg, num_fmt="+0.00%;-0.00%;0.00%", size=9)
        _style_cell(ws_day.cell(row=idx, column=10), float(entry.get("win_rate_pct", 0.0)) / 100.0, align="right", bg=bg, num_fmt="0.0%", size=9)
        _style_cell(ws_day.cell(row=idx, column=11), float(entry.get("profit_factor", 0.0)), align="center", bg=bg, num_fmt="0.00", size=9)
        _style_cell(ws_day.cell(row=idx, column=12), float(entry.get("max_drawdown_pct", 0.0)) / 100.0, align="right", bg=bg, num_fmt="0.00%", size=9)
        _style_cell(ws_day.cell(row=idx, column=13), float(entry.get("what_if_500", 500.0)), align="right", bg=bg, num_fmt="$#,##0.00", size=9)
        _style_cell(ws_day.cell(row=idx, column=14), float(entry.get("what_if_50", 50.0)), align="right", bg=bg, num_fmt="$#,##0.00", size=9)

        light = str(entry.get("light", "AMARILLO")).upper()
        l_bg, l_fg = (C_GREEN_BG, C_GREEN_FG) if light == "VERDE" else ((C_RED_BG, C_RED_FG) if light == "ROJO" else (C_YELLOW_BG, C_YELLOW_FG))
        _style_cell(ws_day.cell(row=idx, column=15), light, align="center", bold=True, color=l_fg, bg=l_bg, size=9)
        _style_cell(ws_day.cell(row=idx, column=16), well_txt, align="left", bg=bg, wrap=True, size=9)
        _style_cell(ws_day.cell(row=idx, column=17), wrong_next_txt, align="left", bg=bg, wrap=True, size=9)
        ws_day.row_dimensions[idx].height = 90

    ws_day.freeze_panes = "B3"
    ws_day.auto_filter.ref = f"A2:Q{max(2, 2 + len(daily_log))}"
    _autofit_columns(ws_day, extra_widths={16: 46, 17: 58})

    # Formato condicional P&L en Reportes Diarios
    if daily_log:
        pnl_rng = f"G3:H{2 + len(daily_log)}"
        ws_day.conditional_formatting.add(
            pnl_rng,
            CellIsRule(operator="greaterThan", formula=["0"], fill=PatternFill("solid", fgColor=C_GREEN_BG), font=Font(color=C_GREEN_FG, bold=True)),
        )
        ws_day.conditional_formatting.add(
            pnl_rng,
            CellIsRule(operator="lessThan", formula=["0"], fill=PatternFill("solid", fgColor=C_RED_BG), font=Font(color=C_RED_FG, bold=True)),
        )

    # Gráfico de Curva de Equidad en Resumen (si hay >= 1 reporte diario)
    if daily_log:
        chart = LineChart()
        chart.title = "Evolución de Equidad Virtual (USD)"
        chart.y_axis.title = "USD"
        chart.x_axis.title = "Fecha"
        chart.style = 10
        chart.height = 10
        chart.width = 24
        data_ref = Reference(ws_day, min_col=5, min_row=2, max_row=2 + len(daily_log))
        cats_ref = Reference(ws_day, min_col=1, min_row=3, max_row=2 + len(daily_log))
        chart.add_data(data_ref, titles_from_data=True)
        chart.set_categories(cats_ref)
        chart.legend = None
        if chart.series:
            chart.series[0].graphicalProperties.line.solidFill = C_BLUE
            chart.series[0].graphicalProperties.line.width = 28000
        ws_res.add_chart(chart, "A24")

    # =========================================================================
    # HOJA 3: OPERACIONES (Posiciones Abiertas + Historial Cerrado)
    # =========================================================================
    ws_tr = wb.create_sheet("Operaciones")
    ws_tr.merge_cells("A1:R1")
    _style_header(ws_tr["A1"], "REGISTRO DE OPERACIONES — ABIERTAS Y CERRADAS (PAPER TRADING)", bg=C_NAVY, size=12)
    ws_tr.row_dimensions[1].height = 30

    tr_headers = [
        "Ticket", "Estado", "Símbolo", "Sector", "Dirección", "Lotes",
        "Apertura", "Precio Entrada", "SL", "TP", "Cierre", "Precio Salida",
        "Razón Cierre", "P&L Bruto ($)", "Comisión ($)", "Swap ($)", "P&L Neto ($)", "Comentario",
    ]
    for col_i, h in enumerate(tr_headers, start=1):
        _style_header(ws_tr.cell(row=2, column=col_i), h, bg=C_SLATE, size=9)
    ws_tr.row_dimensions[2].height = 26

    row_ptr = 3
    for p in open_positions:
        bg = C_BLUE_LIGHT
        _style_cell(ws_tr.cell(row=row_ptr, column=1), p.get("ticket", ""), align="center", bg=bg, size=9)
        _style_cell(ws_tr.cell(row=row_ptr, column=2), "ABIERTA", align="center", bold=True, color=C_BLUE, bg=bg, size=9)
        _style_cell(ws_tr.cell(row=row_ptr, column=3), p.get("symbol", ""), align="center", bold=True, bg=bg, size=9)
        _style_cell(ws_tr.cell(row=row_ptr, column=4), p.get("sector", ""), align="center", bg=bg, size=9)
        _style_cell(ws_tr.cell(row=row_ptr, column=5), p.get("direction", ""), align="center", bg=bg, size=9)
        _style_cell(ws_tr.cell(row=row_ptr, column=6), float(p.get("volume", 0.0)), align="right", bg=bg, num_fmt="0.00", size=9)
        _style_cell(ws_tr.cell(row=row_ptr, column=7), p.get("time", ""), align="center", bg=bg, size=9)
        _style_cell(ws_tr.cell(row=row_ptr, column=8), float(p.get("price_open", 0.0)), align="right", bg=bg, num_fmt="#,##0.#####", size=9)
        _style_cell(ws_tr.cell(row=row_ptr, column=9), float(p.get("sl", 0.0)), align="right", bg=bg, num_fmt="#,##0.#####", size=9)
        _style_cell(ws_tr.cell(row=row_ptr, column=10), float(p.get("tp", 0.0)), align="right", bg=bg, num_fmt="#,##0.#####", size=9)
        _style_cell(ws_tr.cell(row=row_ptr, column=11), "—", align="center", bg=bg, size=9)
        _style_cell(ws_tr.cell(row=row_ptr, column=12), float(p.get("price_current", 0.0)), align="right", bg=bg, num_fmt="#,##0.#####", size=9)
        _style_cell(ws_tr.cell(row=row_ptr, column=13), "FLOTANTE", align="center", bg=bg, size=9)
        _style_cell(ws_tr.cell(row=row_ptr, column=14), float(p.get("profit", 0.0)), align="right", bg=bg, num_fmt="+$#,##0.00;-$#,##0.00;$0.00", size=9)
        _style_cell(ws_tr.cell(row=row_ptr, column=15), 0.0, align="right", bg=bg, num_fmt="$#,##0.00", size=9)
        _style_cell(ws_tr.cell(row=row_ptr, column=16), 0.0, align="right", bg=bg, num_fmt="$#,##0.00", size=9)
        _style_cell(ws_tr.cell(row=row_ptr, column=17), float(p.get("profit", 0.0)), align="right", bold=True, bg=bg, num_fmt="+$#,##0.00;-$#,##0.00;$0.00", size=9)
        _style_cell(ws_tr.cell(row=row_ptr, column=18), p.get("comment", ""), align="left", bg=bg, size=9)
        row_ptr += 1

    for t in history:
        bg = C_ROW_ALT if row_ptr % 2 == 0 else C_WHITE
        _style_cell(ws_tr.cell(row=row_ptr, column=1), t.get("ticket", ""), align="center", bg=bg, size=9)
        _style_cell(ws_tr.cell(row=row_ptr, column=2), "CERRADA", align="center", bold=True, bg=bg, size=9)
        _style_cell(ws_tr.cell(row=row_ptr, column=3), t.get("symbol", ""), align="center", bold=True, bg=bg, size=9)
        _style_cell(ws_tr.cell(row=row_ptr, column=4), t.get("sector", ""), align="center", bg=bg, size=9)
        _style_cell(ws_tr.cell(row=row_ptr, column=5), t.get("direction", ""), align="center", bg=bg, size=9)
        _style_cell(ws_tr.cell(row=row_ptr, column=6), float(t.get("volume", 0.0)), align="right", bg=bg, num_fmt="0.00", size=9)
        _style_cell(ws_tr.cell(row=row_ptr, column=7), t.get("opened_at", t.get("time", ""))[:16], align="center", bg=bg, size=9)
        _style_cell(ws_tr.cell(row=row_ptr, column=8), float(t.get("price_open", 0.0)), align="right", bg=bg, num_fmt="#,##0.#####", size=9)
        _style_cell(ws_tr.cell(row=row_ptr, column=9), float(t.get("sl", 0.0)), align="right", bg=bg, num_fmt="#,##0.#####", size=9)
        _style_cell(ws_tr.cell(row=row_ptr, column=10), float(t.get("tp", 0.0)), align="right", bg=bg, num_fmt="#,##0.#####", size=9)
        _style_cell(ws_tr.cell(row=row_ptr, column=11), t.get("time", ""), align="center", bg=bg, size=9)
        _style_cell(ws_tr.cell(row=row_ptr, column=12), float(t.get("price", 0.0)), align="right", bg=bg, num_fmt="#,##0.#####", size=9)
        _style_cell(ws_tr.cell(row=row_ptr, column=13), t.get("close_reason", "—"), align="center", bg=bg, size=9)
        _style_cell(ws_tr.cell(row=row_ptr, column=14), float(t.get("gross_pnl", t.get("profit", 0.0))), align="right", bg=bg, num_fmt="+$#,##0.00;-$#,##0.00;$0.00", size=9)
        _style_cell(ws_tr.cell(row=row_ptr, column=15), float(t.get("commission_usd", 0.0)), align="right", bg=bg, num_fmt="$#,##0.00", size=9)
        _style_cell(ws_tr.cell(row=row_ptr, column=16), float(t.get("swap_usd", 0.0)), align="right", bg=bg, num_fmt="$#,##0.00", size=9)
        _style_cell(ws_tr.cell(row=row_ptr, column=17), float(t.get("profit", 0.0)), align="right", bold=True, bg=bg, num_fmt="+$#,##0.00;-$#,##0.00;$0.00", size=9)
        _style_cell(ws_tr.cell(row=row_ptr, column=18), t.get("comment", ""), align="left", bg=bg, size=9)
        row_ptr += 1

    # Fila de Totales (siempre después del último registro)
    tot_row = row_ptr if row_ptr > 3 else 4
    if row_ptr == 3:
        ws_tr.merge_cells("A3:R3")
        _style_cell(ws_tr["A3"], "Sin operaciones todavía — el bot está escaneando el mercado en tiempo real.", align="center", color=C_MUTED, bg=C_ROW_ALT, size=10)
    _style_cell(ws_tr.cell(row=tot_row, column=1), "TOTAL", align="center", bold=True, bg=C_BLUE_LIGHT)
    for col_i in range(2, 14):
        _style_cell(ws_tr.cell(row=tot_row, column=col_i), "", bg=C_BLUE_LIGHT)
    _style_cell(ws_tr.cell(row=tot_row, column=14), f"=SUM(N3:N{tot_row - 1})", align="right", bold=True, bg=C_BLUE_LIGHT, num_fmt="+$#,##0.00;-$#,##0.00;$0.00")
    _style_cell(ws_tr.cell(row=tot_row, column=15), f"=SUM(O3:O{tot_row - 1})", align="right", bold=True, bg=C_BLUE_LIGHT, num_fmt="$#,##0.00")
    _style_cell(ws_tr.cell(row=tot_row, column=16), f"=SUM(P3:P{tot_row - 1})", align="right", bold=True, bg=C_BLUE_LIGHT, num_fmt="$#,##0.00")
    _style_cell(ws_tr.cell(row=tot_row, column=17), f"=SUM(Q3:Q{tot_row - 1})", align="right", bold=True, bg=C_BLUE_LIGHT, num_fmt="+$#,##0.00;-$#,##0.00;$0.00")
    _style_cell(ws_tr.cell(row=tot_row, column=18), "", bg=C_BLUE_LIGHT)

    ws_tr.freeze_panes = "A3"
    ws_tr.auto_filter.ref = f"A2:R{max(2, row_ptr - 1)}"
    _autofit_columns(ws_tr)

    # Formato condicional P&L en Operaciones
    if row_ptr > 3:
        ws_tr.conditional_formatting.add(
            f"Q3:Q{row_ptr - 1}",
            CellIsRule(operator="greaterThan", formula=["0"], fill=PatternFill("solid", fgColor=C_GREEN_BG), font=Font(color=C_GREEN_FG, bold=True)),
        )
        ws_tr.conditional_formatting.add(
            f"Q3:Q{row_ptr - 1}",
            CellIsRule(operator="lessThan", formula=["0"], fill=PatternFill("solid", fgColor=C_RED_BG), font=Font(color=C_RED_FG, bold=True)),
        )

    # =========================================================================
    # HOJA 4: BACKTEST BASE (Referencia Científica)
    # =========================================================================
    ws_bt = wb.create_sheet("Backtest Base")
    ws_bt.merge_cells("A1:I1")
    _style_header(ws_bt["A1"], "BENCHMARK HISTÓRICO DE ESTRATEGIAS (Yahoo Finance + Costos Reales + Gestión Activa)", bg=C_NAVY, size=12)
    ws_bt.row_dimensions[1].height = 30

    bt_headers = ["Estrategia", "Símbolos Evaluados", "Ops Totales", "Win Rate (%)", "ROI (%)", "P&L Neto ($)", "Profit Factor", "Máx DD (%)", "Ventana / Nota"]
    for col_i, h in enumerate(bt_headers, start=1):
        _style_header(ws_bt.cell(row=2, column=col_i), h, bg=C_SLATE, size=9)
    ws_bt.row_dimensions[2].height = 26

    bt_profiles = (backtest_summary or {}).get("profiles", {})
    bt_row = 3
    for pkey, pdata in bt_profiles.items():
        bg = C_ROW_ALT if bt_row % 2 == 0 else C_WHITE
        _style_cell(ws_bt.cell(row=bt_row, column=1), pkey, align="left", bold=True, bg=bg, size=9)
        _style_cell(ws_bt.cell(row=bt_row, column=2), int(pdata.get("symbols_tested", 0)), align="center", bg=bg, size=9)
        _style_cell(ws_bt.cell(row=bt_row, column=3), int(pdata.get("total_trades", 0)), align="center", bg=bg, size=9)
        _style_cell(ws_bt.cell(row=bt_row, column=4), float(pdata.get("win_rate_pct", 0.0)) / 100.0, align="right", bg=bg, num_fmt="0.0%", size=9)
        _style_cell(ws_bt.cell(row=bt_row, column=5), float(pdata.get("roi_pct", 0.0)) / 100.0, align="right", bg=bg, num_fmt="+0.00%;-0.00%;0.00%", size=9)
        _style_cell(ws_bt.cell(row=bt_row, column=6), float(pdata.get("net_pnl_usd", 0.0)), align="right", bg=bg, num_fmt="+$#,##0.00;-$#,##0.00;$0.00", size=9)
        _style_cell(ws_bt.cell(row=bt_row, column=7), float(pdata.get("profit_factor", 0.0)), align="center", bg=bg, num_fmt="0.00", size=9)
        _style_cell(ws_bt.cell(row=bt_row, column=8), float(pdata.get("max_drawdown_pct", 0.0)) / 100.0, align="right", bg=bg, num_fmt="0.00%", size=9)
        _style_cell(ws_bt.cell(row=bt_row, column=9), pdata.get("window", "Datos recientes Yahoo Finance"), align="left", bg=bg, size=9)
        bt_row += 1

    # Detalle por símbolo del backtest
    bt_details = (backtest_summary or {}).get("by_symbol", [])
    if bt_details:
        bt_row += 1
        ws_bt.merge_cells(start_row=bt_row, start_column=1, end_row=bt_row, end_column=9)
        _style_header(ws_bt.cell(row=bt_row, column=1), "DETALLE POR ACTIVO Y ESTRATEGIA", bg=C_BLUE, size=10, align="left")
        bt_row += 1
        det_headers = ["Estrategia", "Símbolo", "Ops", "Win Rate (%)", "ROI (%)", "P&L Neto ($)", "Profit Factor", "Máx DD (%)", "Monte Carlo DD p95"]
        for col_i, h in enumerate(det_headers, start=1):
            _style_header(ws_bt.cell(row=bt_row, column=col_i), h, bg=C_SLATE, size=9)
        bt_row += 1
        for d in bt_details:
            bg = C_ROW_ALT if bt_row % 2 == 0 else C_WHITE
            _style_cell(ws_bt.cell(row=bt_row, column=1), d.get("profile", ""), align="left", bg=bg, size=9)
            _style_cell(ws_bt.cell(row=bt_row, column=2), d.get("symbol", ""), align="center", bold=True, bg=bg, size=9)
            _style_cell(ws_bt.cell(row=bt_row, column=3), int(d.get("total_trades", 0)), align="center", bg=bg, size=9)
            _style_cell(ws_bt.cell(row=bt_row, column=4), float(d.get("win_rate_pct", 0.0)) / 100.0, align="right", bg=bg, num_fmt="0.0%", size=9)
            _style_cell(ws_bt.cell(row=bt_row, column=5), float(d.get("roi_pct", 0.0)) / 100.0, align="right", bg=bg, num_fmt="+0.00%;-0.00%;0.00%", size=9)
            _style_cell(ws_bt.cell(row=bt_row, column=6), float(d.get("net_pnl_usd", 0.0)), align="right", bg=bg, num_fmt="+$#,##0.00;-$#,##0.00;$0.00", size=9)
            _style_cell(ws_bt.cell(row=bt_row, column=7), float(d.get("profit_factor", 0.0)), align="center", bg=bg, num_fmt="0.00", size=9)
            _style_cell(ws_bt.cell(row=bt_row, column=8), float(d.get("max_drawdown_pct", 0.0)) / 100.0, align="right", bg=bg, num_fmt="0.00%", size=9)
            mc = d.get("mc_dd_p95")
            _style_cell(ws_bt.cell(row=bt_row, column=9), f"{mc:.2f}%" if isinstance(mc, (int, float)) else "—", align="center", bg=bg, size=9)
            bt_row += 1
    elif not bt_profiles:
        ws_bt.merge_cells("A3:I3")
        _style_cell(ws_bt["A3"], "Sin datos de backtest base todavía. Ejecuta run_daily_cycle.py --run-backtest.", align="center", color=C_MUTED, bg=C_ROW_ALT)

    ws_bt.freeze_panes = "A3"
    _autofit_columns(ws_bt)

    # =========================================================================
    # HOJA 5: BITÁCORA DE SEÑALES
    # =========================================================================
    ws_sig = wb.create_sheet("Bitácora Señales")
    ws_sig.merge_cells("A1:K1")
    _style_header(ws_sig["A1"], "AUDITORÍA DE SEÑALES (Ejecutadas, Rechazadas, Bloqueadas por Escudos y Expiradas)", bg=C_NAVY, size=12)
    ws_sig.row_dimensions[1].height = 30

    sig_headers = ["Fecha/Hora", "ID", "Símbolo", "Dirección", "Setup", "Score", "Entrada", "SL", "TP", "Estado", "Nota / Razón"]
    for col_i, h in enumerate(sig_headers, start=1):
        _style_header(ws_sig.cell(row=2, column=col_i), h, bg=C_SLATE, size=9)
    ws_sig.row_dimensions[2].height = 24

    for idx, s in enumerate(signal_history[:200], start=3):
        bg = C_ROW_ALT if idx % 2 == 0 else C_WHITE
        _style_cell(ws_sig.cell(row=idx, column=1), str(s.get("created_at", ""))[:19].replace("T", " "), align="center", bg=bg, size=9)
        _style_cell(ws_sig.cell(row=idx, column=2), s.get("id", ""), align="center", bg=bg, size=9)
        _style_cell(ws_sig.cell(row=idx, column=3), s.get("symbol", ""), align="center", bold=True, bg=bg, size=9)
        _style_cell(ws_sig.cell(row=idx, column=4), s.get("direction", ""), align="center", bg=bg, size=9)
        _style_cell(ws_sig.cell(row=idx, column=5), s.get("setup_name", ""), align="center", bg=bg, size=9)
        _style_cell(ws_sig.cell(row=idx, column=6), float(s.get("score", 0.0)), align="center", bg=bg, num_fmt="0.0", size=9)
        _style_cell(ws_sig.cell(row=idx, column=7), float(s.get("entry_price", 0.0)), align="right", bg=bg, num_fmt="#,##0.#####", size=9)
        _style_cell(ws_sig.cell(row=idx, column=8), float(s.get("stop_loss", 0.0)), align="right", bg=bg, num_fmt="#,##0.#####", size=9)
        _style_cell(ws_sig.cell(row=idx, column=9), float(s.get("take_profit", 0.0)), align="right", bg=bg, num_fmt="#,##0.#####", size=9)
        _style_cell(ws_sig.cell(row=idx, column=10), str(s.get("status", "")).upper(), align="center", bold=True, bg=bg, size=9)
        note = s.get("news_note") or s.get("ai_reason") or s.get("error_msg") or s.get("summary_es") or ""
        _style_cell(ws_sig.cell(row=idx, column=11), str(note)[:180], align="left", bg=bg, wrap=True, size=9)

    if not signal_history:
        ws_sig.merge_cells("A3:K3")
        _style_cell(ws_sig["A3"], "Sin señales registradas todavía — aparecerán aquí con motivo exacto de ejecución o bloqueo.", align="center", color=C_MUTED, bg=C_ROW_ALT)

    ws_sig.freeze_panes = "A3"
    ws_sig.auto_filter.ref = f"A2:K{max(2, 2 + len(signal_history))}"
    _autofit_columns(ws_sig, extra_widths={11: 52})

    # Ajustar anchos hoja Resumen
    _autofit_columns(
        ws_res,
        extra_widths={1: 15, 2: 15, 3: 15, 4: 15, 5: 13, 6: 14, 7: 15, 8: 22, 9: 10, 10: 28},
    )

    # Propiedades de impresión limpias en paisaje
    for ws in wb.worksheets:
        ws.page_setup.orientation = ws.ORIENTATION_LANDSCAPE
        ws.page_setup.fitToWidth = 1
        ws.page_setup.fitToHeight = 0

    wb.save(str(xlsx_path))
    return xlsx_path
