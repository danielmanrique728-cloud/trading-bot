"""
Script de diagnóstico de solo lectura para MetaTrader 5 (RoboForex-Pro).
Inspecciona la cuenta conectada y clasifica los símbolos disponibles
(acciones, criptomonedas, metales, índices, forex) junto con spread,
lote mínimo y margen aproximado para cuentas de $500 y $50.
"""
import json
import sys
import time
from pathlib import Path

import MetaTrader5 as mt5


def classify_symbol(sym) -> str:
    path = (sym.path or "").lower()
    name = (sym.name or "").upper()
    desc = (sym.description or "").lower()

    if any(k in path for k in ("crypto", "cripto")) or any(
        name.startswith(c) for c in ("BTC", "ETH", "SOL", "XRP", "LTC", "ADA", "DOGE", "BNB", "DOT", "LINK", "AVAX")
    ):
        return "crypto"
    if any(k in path for k in ("stock", "share", "equit", "us_", "cfd", "nyse", "nasdaq", "acciones")) and not any(
        k in path for k in ("ind", "oil", "energy", "metal", "forex", "crypto")
    ):
        return "stocks"
    if any(k in path for k in ("ind", "indices", "index")) or any(
        k in name for k in ("US30", "US500", "USTEC", "NAS100", "SP500", "DE40", "UK100", "JP225")
    ):
        return "indices"
    if any(k in path for k in ("metal", "gold", "silver")) or name.startswith(("XAU", "XAG")):
        return "metals"
    if any(k in path for k in ("forex", "major", "minor", "exotic", "fx")):
        return "forex"
    if "inc" in desc or "corp" in desc or "plc" in desc or "ltd" in desc:
        return "stocks"
    return "other"


def main():
    if not mt5.initialize():
        print(f"ERROR: No se pudo conectar a MetaTrader 5. Código: {mt5.last_error()}")
        sys.exit(1)

    try:
        term = mt5.terminal_info()
        acc = mt5.account_info()
        if acc is None:
            print(f"ERROR: No hay cuenta activa en MT5. Código: {mt5.last_error()}")
            sys.exit(1)

        account_summary = {
            "login": acc.login,
            "server": acc.server,
            "company": acc.company,
            "currency": acc.currency,
            "balance": acc.balance,
            "equity": acc.equity,
            "margin_free": acc.margin_free,
            "leverage": acc.leverage,
            "trade_allowed": acc.trade_allowed,
            "trade_expert": acc.trade_expert,
            "terminal_trade_allowed": term.trade_allowed if term else None,
            "terminal_connected": term.connected if term else None,
        }

        print("=== CUENTA MT5 CONECTADA ===")
        for k, v in account_summary.items():
            print(f"  {k}: {v}")

        symbols = mt5.symbols_get()
        if not symbols:
            print("ERROR: No se encontraron símbolos en MT5.")
            sys.exit(1)

        # Select all symbols first and wait briefly so MT5 populates live ticks
        for s in symbols:
            if not s.visible:
                mt5.symbol_select(s.name, True)
        time.sleep(2.0)
        symbols = mt5.symbols_get()

        categories = {"stocks": [], "crypto": [], "indices": [], "metals": [], "forex": [], "other": []}
        paths_seen = set()

        for s in symbols:
            if s.path:
                parts = s.path.split("\\")
                paths_seen.add("\\".join(parts[:2]))
            cat = classify_symbol(s)

            tick = mt5.symbol_info_tick(s.name)
            ask = tick.ask if (tick and tick.ask > 0) else s.ask
            bid = tick.bid if (tick and tick.bid > 0) else s.bid

            margin_min = None
            if ask and ask > 0:
                margin_min = mt5.order_calc_margin(mt5.ORDER_TYPE_BUY, s.name, s.volume_min, ask)

            spread_price = round(ask - bid, s.digits) if (ask and bid) else None
            spread_pct = round(((ask - bid) / ask) * 100, 4) if (ask and bid and ask > 0) else None
            # Approximate spread cost in USD for min lot
            spread_cost_min = None
            if spread_price is not None and s.trade_tick_size > 0:
                ticks = spread_price / s.trade_tick_size
                spread_cost_min = round(ticks * s.trade_tick_value * s.volume_min, 4)

            entry = {
                "name": s.name,
                "description": s.description,
                "path": s.path,
                "trade_mode": s.trade_mode,
                "digits": s.digits,
                "bid": bid,
                "ask": ask,
                "spread_points": s.spread,
                "spread_pct": spread_pct,
                "spread_cost_min_lot_usd": spread_cost_min,
                "volume_min": s.volume_min,
                "volume_step": s.volume_step,
                "contract_size": s.trade_contract_size,
                "tick_size": s.trade_tick_size,
                "tick_value": s.trade_tick_value,
                "margin_min_lot_usd": round(margin_min, 2) if margin_min is not None else None,
            }
            categories[cat].append(entry)

        print("\n=== CARPETAS DE SÍMBOLOS EN EL SERVIDOR ===")
        for p in sorted(paths_seen):
            print(f"  - {p}")

        print("\n=== RESUMEN POR CATEGORÍA ===")
        for cat, items in categories.items():
            print(f"  {cat.upper()}: {len(items)} símbolos")

        for cat in ("stocks", "crypto", "indices", "metals"):
            items = categories[cat]
            if not items:
                continue
            # Sort by spread_pct ascending (put None at end)
            items_sorted = sorted(items, key=lambda x: (x["spread_pct"] is None, x["spread_pct"] or 999))
            print(f"\n--- TOP {cat.upper()} (primeros 20) ---")
            for it in items_sorted[:20]:
                print(
                    f"  {it['name']:<14} | {it['description'][:28]:<28} | Ask: {str(it['ask']):<10} | "
                    f"MinLot: {it['volume_min']:<5} | MargenMin: ${str(it['margin_min_lot_usd']):<7} | "
                    f"Spread%: {str(it['spread_pct']):<6}% | SpreadUSD(min): ${it['spread_cost_min_lot_usd']}"
                )

        out = {
            "account": account_summary,
            "paths": sorted(paths_seen),
            "counts": {k: len(v) for k, v in categories.items()},
            "categories": categories,
        }
        out_path = Path(__file__).parent / "broker_symbols.json"
        out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nDiagnóstico completo guardado en: {out_path}")
    finally:
        mt5.shutdown()


if __name__ == "__main__":
    main()
