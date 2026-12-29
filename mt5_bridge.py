"""
Puente seguro y thread-safe hacia MetaTrader 5 (RoboForex-Pro).
Gestiona lectura de velas, estado de cuenta, envío de órdenes con SL/TP obligatorios,
cierre individual y botón de pánico (cerrar todo).
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import threading
from typing import Optional

import MetaTrader5 as mt5
import pandas as pd

from engine_strategy import LiveSignal, get_sector

BOT_MAGIC = 20261228


class MT5Bridge:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._connected = False

    def ensure_connected(self) -> bool:
        with self._lock:
            if self._connected:
                info = mt5.terminal_info()
                if info is not None and info.connected:
                    return True
            ok = mt5.initialize()
            self._connected = bool(ok)
            return self._connected

    def shutdown(self) -> None:
        with self._lock:
            if self._connected:
                mt5.shutdown()
                self._connected = False

    def get_account_status(self) -> dict:
        with self._lock:
            if not self.ensure_connected():
                return {"connected": False, "error": str(mt5.last_error())}
            acc = mt5.account_info()
            term = mt5.terminal_info()
            if acc is None:
                return {"connected": False, "error": "Sin cuenta activa en MT5"}

            # Calcular P&L cerrado del día de hoy
            now = datetime.now(timezone.utc)
            start_day = now.replace(hour=0, minute=0, second=0, microsecond=0)
            deals = mt5.history_deals_get(start_day, now + timedelta(days=1))
            today_closed_pnl = 0.0
            today_trades = 0
            consec_losses = 0
            if deals:
                closing_deals = [
                    d for d in deals
                    if d.entry in (mt5.DEAL_ENTRY_OUT, mt5.DEAL_ENTRY_OUT_BY)
                ]
                for d in closing_deals:
                    pnl = float(d.profit + d.swap + d.commission)
                    today_closed_pnl += pnl
                    today_trades += 1
                    if pnl < 0:
                        consec_losses += 1
                    elif pnl > 0:
                        consec_losses = 0

            return {
                "connected": True,
                "login": acc.login,
                "server": acc.server,
                "company": acc.company,
                "currency": acc.currency,
                "balance": round(float(acc.balance), 2),
                "equity": round(float(acc.equity), 2),
                "profit_open": round(float(acc.profit), 2),
                "margin_free": round(float(acc.margin_free), 2),
                "leverage": acc.leverage,
                "trade_allowed": bool(acc.trade_allowed and acc.trade_expert and (term.trade_allowed if term else False)),
                "algo_button_on": bool(term.trade_allowed if term else False),
                "today_closed_pnl": round(today_closed_pnl, 2),
                "today_total_pnl": round(today_closed_pnl + float(acc.profit), 2),
                "today_closed_trades": today_trades,
                "today_consec_losses": consec_losses,
            }

    def get_available_symbols(self) -> list[dict]:
        with self._lock:
            if not self.ensure_connected():
                return []
            syms = mt5.symbols_get()
            if not syms:
                return []
            out = []
            for s in syms:
                sec = get_sector(s.name, s.path or "")
                if sec not in ("stock", "crypto", "index", "metal", "forex"):
                    continue
                if sec == "forex" and s.name not in ("EURUSD", "GBPUSD", "USDJPY", "USDCHF", "AUDUSD", "USDCAD"):
                    continue
                out.append({
                    "name": s.name,
                    "description": s.description,
                    "sector": sec,
                    "path": s.path,
                })
            return sorted(out, key=lambda x: (x["sector"], x["name"]))

    def get_symbol_spec(self, symbol: str) -> Optional[dict]:
        with self._lock:
            if not self.ensure_connected():
                return None
            info = mt5.symbol_info(symbol)
            if info is None:
                return None
            if not info.visible:
                mt5.symbol_select(symbol, True)
                info = mt5.symbol_info(symbol)
            tick = mt5.symbol_info_tick(symbol)
            ask = float(tick.ask) if (tick and tick.ask > 0) else float(info.ask)
            bid = float(tick.bid) if (tick and tick.bid > 0) else float(info.bid)
            margin_min = mt5.order_calc_margin(mt5.ORDER_TYPE_BUY, symbol, info.volume_min, ask) if ask > 0 else 0.0
            return {
                "name": symbol,
                "path": info.path or "",
                "digits": info.digits,
                "point": info.point,
                "tick_size": info.trade_tick_size,
                "tick_value": info.trade_tick_value,
                "volume_min": info.volume_min,
                "volume_step": info.volume_step,
                "volume_max": info.volume_max,
                "filling_mode": info.filling_mode,
                "margin_min_lot_usd": float(margin_min or 0.0),
                "ask": ask,
                "bid": bid,
            }

    def fetch_candles(self, symbol: str, timeframe_str: str, count: int = 350) -> Optional[pd.DataFrame]:
        tf_map = {
            "M5": mt5.TIMEFRAME_M5,
            "M15": mt5.TIMEFRAME_M15,
            "H1": mt5.TIMEFRAME_H1,
            "H4": mt5.TIMEFRAME_H4,
        }
        tf = tf_map.get(timeframe_str, mt5.TIMEFRAME_H1)
        with self._lock:
            if not self.ensure_connected():
                return None
            mt5.symbol_select(symbol, True)
            rates = mt5.copy_rates_from_pos(symbol, tf, 0, count)
            if rates is None or len(rates) == 0:
                return None
            df = pd.DataFrame(rates)
            df["time"] = pd.to_datetime(df["time"], unit="s")
            return df

    def get_open_positions(self) -> list[dict]:
        with self._lock:
            if not self.ensure_connected():
                return []
            pos_list = mt5.positions_get()
            if not pos_list:
                return []
            out = []
            for p in pos_list:
                info = mt5.symbol_info(p.symbol)
                sec = get_sector(p.symbol, info.path if info else "")
                out.append({
                    "ticket": int(p.ticket),
                    "symbol": p.symbol,
                    "sector": sec,
                    "direction": "BUY" if p.type == mt5.POSITION_TYPE_BUY else "SELL",
                    "volume": round(float(p.volume), 4),
                    "price_open": float(p.price_open),
                    "price_current": float(p.price_current),
                    "sl": float(p.sl),
                    "tp": float(p.tp),
                    "profit": round(float(p.profit + p.swap), 2),
                    "magic": int(p.magic),
                    "comment": p.comment,
                    "time": datetime.fromtimestamp(p.time, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
                })
            return out

    def get_recent_history(self, days: int = 7) -> list[dict]:
        with self._lock:
            if not self.ensure_connected():
                return []
            now = datetime.now(timezone.utc)
            deals = mt5.history_deals_get(now - timedelta(days=days), now + timedelta(days=1))
            if not deals:
                return []
            out = []
            for d in reversed(deals):
                if d.entry not in (mt5.DEAL_ENTRY_OUT, mt5.DEAL_ENTRY_OUT_BY):
                    continue
                out.append({
                    "ticket": int(d.ticket),
                    "symbol": d.symbol,
                    "direction": "SELL" if d.type == mt5.DEAL_TYPE_BUY else "BUY",
                    "volume": round(float(d.volume), 4),
                    "price": float(d.price),
                    "profit": round(float(d.profit + d.swap + d.commission), 2),
                    "comment": d.comment,
                    "time": datetime.fromtimestamp(d.time, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
                })
                if len(out) >= 40:
                    break
            return out

    def _pick_filling_mode(self, symbol: str) -> int:
        info = mt5.symbol_info(symbol)
        if info is None:
            return mt5.ORDER_FILLING_IOC
        fm = info.filling_mode
        if fm & 2:  # SYMBOL_FILLING_IOC
            return mt5.ORDER_FILLING_IOC
        if fm & 1:  # SYMBOL_FILLING_FOK
            return mt5.ORDER_FILLING_FOK
        return mt5.ORDER_FILLING_RETURN

    def execute_signal(self, sig: LiveSignal) -> tuple[bool, Optional[int], str]:
        """Envía la orden real al terminal MT5 con SL y TP obligatorios."""
        with self._lock:
            if not self.ensure_connected():
                return False, None, "MetaTrader 5 no está conectado."

            acc = mt5.account_info()
            term = mt5.terminal_info()
            if not (acc and acc.trade_allowed and acc.trade_expert and term and term.trade_allowed):
                return False, None, "El botón 'Algo Trading' en MetaTrader 5 está desactivado."

            mt5.symbol_select(sig.symbol, True)
            tick = mt5.symbol_info_tick(sig.symbol)
            info = mt5.symbol_info(sig.symbol)
            if tick is None or info is None:
                return False, None, f"Sin cotización activa para {sig.symbol}."

            order_type = mt5.ORDER_TYPE_BUY if sig.direction == "BUY" else mt5.ORDER_TYPE_SELL
            live_price = float(tick.ask) if sig.direction == "BUY" else float(tick.bid)
            if live_price <= 0:
                return False, None, f"Mercado cerrado para {sig.symbol}."

            # Recalcular SL/TP relativos al precio live exacto preservando las distancias seguras
            sl_dist = abs(sig.entry_price - sig.stop_loss)
            tp_dist = abs(sig.take_profit - sig.entry_price)
            digits = int(info.digits)
            if sig.direction == "BUY":
                sl = round(live_price - sl_dist, digits)
                tp = round(live_price + tp_dist, digits)
            else:
                sl = round(live_price + sl_dist, digits)
                tp = round(live_price - tp_dist, digits)

            request = {
                "action": mt5.TRADE_ACTION_DEAL,
                "symbol": sig.symbol,
                "volume": float(sig.lot_size),
                "type": order_type,
                "price": live_price,
                "sl": sl,
                "tp": tp,
                "deviation": 30,
                "magic": BOT_MAGIC,
                "comment": f"AGY:{sig.setup_name[:18]}",
                "type_time": mt5.ORDER_TIME_GTC,
                "type_filling": self._pick_filling_mode(sig.symbol),
            }

            result = mt5.order_send(request)
            if result is None:
                return False, None, f"Error MT5 order_send: {mt5.last_error()}"
            if result.retcode != mt5.TRADE_RETCODE_DONE:
                return False, None, f"Rechazada por MT5 (código {result.retcode}): {result.comment}"
            return True, int(result.order), f"Orden #{result.order} ejecutada en {live_price}"

    def close_position(self, ticket: int) -> tuple[bool, str]:
        with self._lock:
            if not self.ensure_connected():
                return False, "MT5 desconectado."
            positions = mt5.positions_get(ticket=ticket)
            if not positions:
                return False, f"Posición #{ticket} no encontrada."
            p = positions[0]
            tick = mt5.symbol_info_tick(p.symbol)
            if tick is None:
                return False, f"Sin cotización para cerrar {p.symbol}."

            close_type = mt5.ORDER_TYPE_SELL if p.type == mt5.POSITION_TYPE_BUY else mt5.ORDER_TYPE_BUY
            price = float(tick.bid) if p.type == mt5.POSITION_TYPE_BUY else float(tick.ask)

            req = {
                "action": mt5.TRADE_ACTION_DEAL,
                "symbol": p.symbol,
                "position": int(p.ticket),
                "volume": float(p.volume),
                "type": close_type,
                "price": price,
                "deviation": 40,
                "magic": BOT_MAGIC,
                "comment": "AGY:CierreManual",
                "type_time": mt5.ORDER_TIME_GTC,
                "type_filling": self._pick_filling_mode(p.symbol),
            }
            res = mt5.order_send(req)
            if res is None or res.retcode != mt5.TRADE_RETCODE_DONE:
                code = res.retcode if res else mt5.last_error()
                return False, f"No se pudo cerrar #{ticket} (código {code})."
            return True, f"Posición #{ticket} ({p.symbol}) cerrada correctamente."

    def emergency_close_all(self) -> dict:
        with self._lock:
            positions = self.get_open_positions()
            closed = []
            failed = []
            for p in positions:
                ok, msg = self.close_position(p["ticket"])
                if ok:
                    closed.append(p["ticket"])
                else:
                    failed.append({"ticket": p["ticket"], "error": msg})
            return {"closed": closed, "failed": failed}
