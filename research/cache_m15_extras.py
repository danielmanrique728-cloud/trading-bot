"""Agrega divisas mayores (EURUSD, GBPUSD, USDJPY) al cache histórico local para pruebas M15."""
import json
import sys
from pathlib import Path
import MetaTrader5 as mt5
import pandas as pd

EXTRA_SYMBOLS = ["EURUSD", "GBPUSD", "USDJPY"]
TF_MAP = {
    "M5": (mt5.TIMEFRAME_M5, 10000),
    "M15": (mt5.TIMEFRAME_M15, 6000),
    "H1": (mt5.TIMEFRAME_H1, 3000),
    "H4": (mt5.TIMEFRAME_H4, 1500),
}


def main():
    if not mt5.initialize():
        print("ERROR MT5:", mt5.last_error())
        sys.exit(1)

    cache_dir = Path(__file__).parent / "data_cache"
    specs_path = cache_dir / "specs.json"
    specs = json.loads(specs_path.read_text(encoding="utf-8")) if specs_path.exists() else {}

    try:
        for sym in EXTRA_SYMBOLS:
            info = mt5.symbol_info(sym)
            if info is None:
                continue
            mt5.symbol_select(sym, True)
            tick = mt5.symbol_info_tick(sym)
            ask = tick.ask if (tick and tick.ask > 0) else info.ask
            bid = tick.bid if (tick and tick.bid > 0) else info.bid
            margin_min = mt5.order_calc_margin(mt5.ORDER_TYPE_BUY, sym, info.volume_min, ask) if ask > 0 else 0.0

            specs[sym] = {
                "name": sym,
                "path": info.path,
                "digits": info.digits,
                "point": info.point,
                "tick_size": info.trade_tick_size,
                "tick_value": info.trade_tick_value,
                "volume_min": info.volume_min,
                "volume_step": info.volume_step,
                "volume_max": info.volume_max,
                "margin_min_lot_usd": margin_min or 0.0,
                "spread_price": max(ask - bid, info.spread * info.point),
                "ask": ask,
                "bid": bid,
            }

            for tf_name, (tf_const, count) in TF_MAP.items():
                rates = mt5.copy_rates_from_pos(sym, tf_const, 0, count)
                if rates is not None and len(rates) > 0:
                    pd.DataFrame(rates).to_pickle(cache_dir / f"{sym}_{tf_name}.pkl")

        specs_path.write_text(json.dumps(specs, indent=2), encoding="utf-8")
        print("Divisas agregadas correctamente:", EXTRA_SYMBOLS)
        for s in EXTRA_SYMBOLS:
            if s in specs:
                sp = specs[s]
                sp_usd = (sp["spread_price"] / sp["tick_size"]) * sp["tick_value"] * sp["volume_min"]
                print(f"  {s}: Ask={sp['ask']} | MargenMin=${sp['margin_min_lot_usd']:.2f} | Spread(min)=${sp_usd:.4f}")
    finally:
        mt5.shutdown()


if __name__ == "__main__":
    main()
