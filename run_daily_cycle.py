"""
Ciclo Diario Automatizado de Simulación, Autoevaluación y Sincronización.
Uso:
  python run_daily_cycle.py [--run-backtest] [--send-wa] [--upload-drive]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import httpx

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

REPORTS_DIR = BASE_DIR / "reports"
WA_API_URL = os.environ.get("WA_API_URL", "http://127.0.0.1:3030/api/send")
WA_GROUP_JID = os.environ.get("WA_GROUP_JID", "")
BOT_API_URL = os.environ.get("BOT_API_URL", "http://127.0.0.1:8000")


def run_baseline_backtest() -> dict:
    """Corre un benchmark realista con datos públicos de Yahoo Finance sobre el motor de producción."""
    from paper_broker import PaperBroker
    from research.unified_backtester import BacktestCosts, run_monte_carlo_stress, run_unified_backtest

    pb = PaperBroker(BASE_DIR / "paper_broker.db")
    watchlist = [".USTECHCash", ".US500Cash", ".US30Cash", "BTCUSD", "ETHUSD", "XAUUSD", "EURUSD", "USDJPY"]
    profiles = ["m15_pullback_vwap", "squeeze_brk20", "pullback", "combined"]
    costs = BacktestCosts(commission_per_lot_usd=7.0, slippage_bps=1.5, swap_per_night_usd=0.25)

    # Descargar velas una sola vez por símbolo
    candles_cache: dict[tuple[str, str], object] = {}
    specs_cache: dict[str, dict] = {}
    needed_tfs = {"M15", "H1", "H4"}
    for sym in watchlist:
        spec = pb.get_symbol_spec(sym)
        if not spec:
            continue
        specs_cache[sym] = spec
        for tf in needed_tfs:
            df = pb.fetch_candles(sym, tf, 550 if tf == "M15" else 480)
            if df is not None and len(df) >= 230:
                candles_cache[(sym, tf)] = df
        print(f"[BT] Velas cargadas: {sym}", flush=True)

    tf_map = {
        "m15_pullback_vwap": ("M15", "H1", "~5-10d M15 recientes (Yahoo)"),
        "squeeze_brk20": ("H1", "H4", "~14-20d H1 recientes (Yahoo)"),
        "pullback": ("H1", "H4", "~14-20d H1 recientes (Yahoo)"),
        "combined": ("H1", "H4", "~14-20d H1 recientes (Yahoo)"),
    }

    summary_profiles: dict[str, dict] = {}
    by_symbol: list[dict] = []

    for prof in profiles:
        ltf_tf, htf_tf, window_lbl = tf_map[prof]
        all_pnls: list[float] = []
        all_wins = 0
        all_trades = 0
        syms_tested = 0
        max_dd_seen = 0.0

        for sym in watchlist:
            df_l = candles_cache.get((sym, ltf_tf))
            df_h = candles_cache.get((sym, htf_tf))
            spec = specs_cache.get(sym)
            if df_l is None or df_h is None or spec is None:
                continue
            syms_tested += 1
            s_idx = max(215, len(df_l) - 260)
            res = run_unified_backtest(
                symbol=sym,
                df_ltf=df_l,
                df_htf=df_h,
                spec=spec,
                profile_key=prof,
                initial_balance=500.0,
                risk_pct=1.0,
                costs=costs,
                enable_breakeven=True,
                enable_trailing=True,
                use_regime_filter=True,
                start_idx=s_idx,
            )
            trades = res["trades"]
            s = res["summary"]
            pnls = [float(t["net_pnl"]) for t in trades]
            all_pnls.extend(pnls)
            all_wins += sum(1 for p in pnls if p > 0)
            all_trades += len(trades)
            max_dd_seen = max(max_dd_seen, float(s.get("max_drawdown_pct", 0.0)))

            mc = run_monte_carlo_stress(pnls, initial_balance=500.0, iterations=300) if len(pnls) >= 5 else {}
            by_symbol.append({
                "profile": prof,
                "symbol": sym,
                "total_trades": s["total_trades"],
                "win_rate_pct": s["win_rate_pct"],
                "roi_pct": s["roi_pct"],
                "net_pnl_usd": s["net_pnl_usd"],
                "profit_factor": s["profit_factor"],
                "max_drawdown_pct": s["max_drawdown_pct"],
                "mc_dd_p95": mc.get("p95_max_dd_pct"),
            })

        gross_w = sum(p for p in all_pnls if p > 0)
        gross_l = abs(sum(p for p in all_pnls if p < 0))
        net_pnl = round(sum(all_pnls), 2)
        pf = round(gross_w / gross_l, 2) if gross_l > 0 else (99.0 if gross_w > 0 else 0.0)
        wr = round(all_wins / all_trades * 100.0, 1) if all_trades else 0.0
        roi = round(net_pnl / 500.0 * 100.0, 2)
        summary_profiles[prof] = {
            "symbols_tested": syms_tested,
            "total_trades": all_trades,
            "win_rate_pct": wr,
            "roi_pct": roi,
            "net_pnl_usd": net_pnl,
            "profit_factor": pf,
            "max_drawdown_pct": round(max_dd_seen, 2),
            "window": window_lbl,
        }
        print(f"[BT] Perfil {prof}: {all_trades} ops, WR {wr}%, PF {pf}, ROI {roi:+.2f}%", flush=True)

    out = {"profiles": summary_profiles, "by_symbol": by_symbol}
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "backtest_baseline.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return out


async def _run_local_fallback() -> dict:
    from bot_runner import TradingBotRunner
    from mt5_bridge import MT5Bridge

    bridge = MT5Bridge()
    runner = TradingBotRunner(bridge)
    await runner.scan_once()
    rep = await runner.generate_daily_report_now(send_telegram=False)
    return rep


def generate_via_server_or_local() -> dict:
    try:
        with httpx.Client(timeout=90.0) as client:
            health = client.get(f"{BOT_API_URL}/api/health")
            if health.status_code == 200:
                client.post(f"{BOT_API_URL}/api/bot/scan-now")
                resp = client.post(f"{BOT_API_URL}/api/reports/generate")
                resp.raise_for_status()
                return resp.json()["report"]
    except Exception:
        pass
    return asyncio.run(_run_local_fallback())


def upload_to_drive_if_available(xlsx_path: Path) -> tuple[bool, str]:
    sync_meta_path = REPORTS_DIR / "drive_sync.json"
    if not sync_meta_path.exists():
        return False, "No existe reports/drive_sync.json (file_id no configurado)."
    meta = json.loads(sync_meta_path.read_text(encoding="utf-8"))
    file_id = str(meta.get("file_id", "")).strip()
    if not file_id:
        return False, "file_id vacío en drive_sync.json."
    gdrive_bin = shutil.which("gdrive")
    if not gdrive_bin:
        return False, "CLI gdrive no disponible en este entorno (Excel local actualizado; sincronizable desde Antigravity)."
    mime_type = str(meta.get("mime_type", "")).strip()
    cmd = [gdrive_bin, "mutate", "update", file_id, str(xlsx_path)]
    if mime_type:
        cmd.extend(["--mime-type", mime_type])
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=60,
    )
    if proc.returncode == 0:
        return True, f"Google Drive actualizado in-place ({meta.get('web_url', file_id)})."
    return False, f"Error actualizando Drive: {proc.stderr.strip() or proc.stdout.strip()}"


def send_whatsapp_summary(text: str) -> bool:
    if not WA_GROUP_JID:
        return False
    try:
        with httpx.Client(timeout=15.0) as client:
            resp = client.post(WA_API_URL, json={"to": WA_GROUP_JID, "text": text})
            return resp.status_code == 200
    except Exception:
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Ciclo diario de simulación y reportes")
    parser.add_argument("--run-backtest", action="store_true", help="Ejecutar benchmark base en Yahoo Finance")
    parser.add_argument("--send-wa", action="store_true", help="Enviar resumen diario al grupo de WhatsApp")
    parser.add_argument("--upload-drive", action="store_true", help="Subir actualización a Google Drive si gdrive está en PATH")
    args = parser.parse_args()

    if args.run_backtest:
        print("[CYCLE] Corriendo backtest base en datos reales de Yahoo Finance...")
        bt = run_baseline_backtest()
        print("[CYCLE] Backtest completado:", json.dumps(bt["profiles"], ensure_ascii=False))

    rep = generate_via_server_or_local()
    xlsx_path = Path(rep.get("excel_path") or (REPORTS_DIR / "Trading_Bot_Simulacion_Tracker.xlsx"))
    print(f"[CYCLE] Reporte generado: {rep.get('md_path')}")
    print(f"[CYCLE] Excel actualizado: {xlsx_path}")

    sync_note = ""
    if args.upload_drive and xlsx_path.exists():
        ok, msg = upload_to_drive_if_available(xlsx_path)
        print(f"[CYCLE] Drive sync ({ok}): {msg}")
        sync_note = f"\n☁️ {msg}"

    summary = rep.get("telegram_summary", "") + sync_note
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "latest_summary.txt").write_text(summary, encoding="utf-8")

    if args.send_wa and summary:
        sent = send_whatsapp_summary(summary)
        print(f"[CYCLE] WhatsApp enviado: {sent}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
