"""
Bróker Simulado Persistente (Paper Trading / Shadow Simulator).
Permite ejecutar el bot en modo 100% simulación realista durante semanas para medir
exactamente qué habría pasado con dinero real ($500 o $50):
  - Usa cotizaciones reales de MT5 si está conectado, o velas públicas gratuitas de Yahoo Finance
    si MT5 no está abierto (permite simular incluso sin MetaTrader 5).
  - Modela spread real, slippage configurable y comisión por lote.
  - Verifica automáticamente impactos en Stop Loss / Take Profit en cada ciclo.
  - Persiste saldo, posiciones abiertas e historial completo en SQLite (paper_broker.db).
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sqlite3
import threading
from typing import Optional

import httpx
import pandas as pd

from engine_strategy import DEFAULT_WATCHLIST, LiveSignal, get_sector
from mt5_bridge import BOT_MAGIC

YAHOO_SYMBOL_MAP = {
    "BTCUSD": "BTC-USD",
    "ETHUSD": "ETH-USD",
    "SOLUSD": "SOL-USD",
    ".USTECHCash": "^NDX",
    ".US500Cash": "^GSPC",
    ".US30Cash": "^DJI",
    "XAUUSD": "GC=F",
    "XAGUSD": "SI=F",
    "EURUSD": "EURUSD=X",
    "USDJPY": "USDJPY=X",
    "GBPUSD": "GBPUSD=X",
}

DEFAULT_SPECS = {
    "forex": {"digits": 5, "point": 0.00001, "tick_size": 0.00001, "tick_value": 1.0, "volume_min": 0.01, "volume_step": 0.01, "volume_max": 50.0, "spread_bps": 1.5, "margin_min_lot_usd": 2.5},
    "crypto": {"digits": 2, "point": 0.01, "tick_size": 0.01, "tick_value": 0.01, "volume_min": 0.01, "volume_step": 0.01, "volume_max": 10.0, "spread_bps": 6.0, "margin_min_lot_usd": 15.0},
    "index": {"digits": 2, "point": 0.01, "tick_size": 0.01, "tick_value": 0.01, "volume_min": 0.01, "volume_step": 0.01, "volume_max": 50.0, "spread_bps": 2.0, "margin_min_lot_usd": 10.0},
    "metal": {"digits": 2, "point": 0.01, "tick_size": 0.01, "tick_value": 1.0, "volume_min": 0.01, "volume_step": 0.01, "volume_max": 50.0, "spread_bps": 3.0, "margin_min_lot_usd": 10.0},
    "stock": {"digits": 2, "point": 0.01, "tick_size": 0.01, "tick_value": 0.01, "volume_min": 1.0, "volume_step": 1.0, "volume_max": 1000.0, "spread_bps": 5.0, "margin_min_lot_usd": 20.0},
    "other": {"digits": 2, "point": 0.01, "tick_size": 0.01, "tick_value": 0.01, "volume_min": 0.01, "volume_step": 0.01, "volume_max": 50.0, "spread_bps": 5.0, "margin_min_lot_usd": 10.0},
}


class PaperBroker:
    def __init__(
        self,
        db_path: Path,
        initial_balance: float = 500.0,
        commission_per_lot_usd: float = 7.0,
        slippage_bps: float = 1.0,
        market_bridge=None,
    ) -> None:
        self.db_path = Path(db_path)
        self.initial_balance = float(initial_balance)
        self.commission_per_lot_usd = float(commission_per_lot_usd)
        self.slippage_bps = float(slippage_bps)
        self.market_bridge = market_bridge
        self._lock = threading.RLock()
        self._price_cache: dict[str, tuple[float, float]] = {}  # sym -> (bid, ask)
        self._init_db()

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS paper_account (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    initial_balance REAL NOT NULL,
                    balance REAL NOT NULL,
                    peak_equity REAL NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS paper_positions (
                    ticket INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    sector TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    volume REAL NOT NULL,
                    price_open REAL NOT NULL,
                    price_current REAL NOT NULL,
                    sl REAL NOT NULL,
                    tp REAL NOT NULL,
                    tick_size REAL NOT NULL,
                    tick_value REAL NOT NULL,
                    commission_usd REAL NOT NULL,
                    magic INTEGER NOT NULL,
                    comment TEXT NOT NULL,
                    opened_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS paper_history (
                    ticket INTEGER PRIMARY KEY,
                    symbol TEXT NOT NULL,
                    sector TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    volume REAL NOT NULL,
                    price_open REAL NOT NULL,
                    price_close REAL NOT NULL,
                    sl REAL NOT NULL,
                    tp REAL NOT NULL,
                    gross_pnl REAL NOT NULL,
                    commission_usd REAL NOT NULL,
                    profit REAL NOT NULL,
                    close_reason TEXT NOT NULL,
                    comment TEXT NOT NULL,
                    opened_at TEXT NOT NULL,
                    closed_at TEXT NOT NULL
                );
                """
            )
            row = conn.execute("SELECT 1 FROM paper_account WHERE id = 1").fetchone()
            if not row:
                now = datetime.now(timezone.utc).isoformat()
                conn.execute(
                    "INSERT INTO paper_account (id, initial_balance, balance, peak_equity, created_at) VALUES (1, ?, ?, ?, ?)",
                    (self.initial_balance, self.initial_balance, self.initial_balance, now),
                )

    def reset_account(self, new_balance: float = 500.0) -> None:
        with self._lock, self._connect() as conn:
            now = datetime.now(timezone.utc).isoformat()
            conn.execute("DELETE FROM paper_positions")
            conn.execute("DELETE FROM paper_history")
            conn.execute(
                "UPDATE paper_account SET initial_balance = ?, balance = ?, peak_equity = ?, created_at = ? WHERE id = 1",
                (float(new_balance), float(new_balance), float(new_balance), now),
            )
            self.initial_balance = float(new_balance)

    def ensure_connected(self) -> bool:
        return True

    def shutdown(self) -> None:
        pass

    def _get_live_bid_ask(self, symbol: str) -> tuple[float, float]:
        # 1. Intentar desde MT5 si está conectado
        if self.market_bridge is not None:
            try:
                spec = self.market_bridge.get_symbol_spec(symbol)
                if spec and spec.get("ask", 0) > 0 and spec.get("bid", 0) > 0:
                    pair = (float(spec["bid"]), float(spec["ask"]))
                    self._price_cache[symbol] = pair
                    return pair
            except Exception:
                pass
        # 2. Usar caché reciente si existe
        if symbol in self._price_cache:
            return self._price_cache[symbol]
        # 3. Última vela vía Yahoo Finance
        df = self.fetch_candles(symbol, "M15", 5)
        if df is not None and len(df) > 0:
            last_c = float(df["close"].iloc[-1])
            sec = get_sector(symbol)
            spread_bps = DEFAULT_SPECS.get(sec, DEFAULT_SPECS["other"])["spread_bps"]
            half = last_c * (spread_bps / 20000.0)
            pair = (last_c - half, last_c + half)
            self._price_cache[symbol] = pair
            return pair
        return 0.0, 0.0

    def get_symbol_spec(self, symbol: str) -> Optional[dict]:
        if self.market_bridge is not None:
            try:
                spec = self.market_bridge.get_symbol_spec(symbol)
                if spec and spec.get("ask", 0) > 0:
                    self._price_cache[symbol] = (float(spec["bid"]), float(spec["ask"]))
                    return spec
            except Exception:
                pass

        bid, ask = self._get_live_bid_ask(symbol)
        if ask <= 0:
            return None
        sec = get_sector(symbol)
        d = DEFAULT_SPECS.get(sec, DEFAULT_SPECS["other"])
        return {
            "name": symbol,
            "path": sec,
            "digits": d["digits"],
            "point": d["point"],
            "tick_size": d["tick_size"],
            "tick_value": d["tick_value"],
            "volume_min": d["volume_min"],
            "volume_step": d["volume_step"],
            "volume_max": d["volume_max"],
            "filling_mode": 2,
            "margin_min_lot_usd": d["margin_min_lot_usd"],
            "ask": round(ask, d["digits"]),
            "bid": round(bid, d["digits"]),
        }

    def fetch_candles(self, symbol: str, timeframe_str: str, count: int = 350) -> Optional[pd.DataFrame]:
        if self.market_bridge is not None:
            try:
                df = self.market_bridge.fetch_candles(symbol, timeframe_str, count)
                if df is not None and len(df) > 0:
                    return df
            except Exception:
                pass

        # Fallback gratuito: Yahoo Finance Chart JSON API
        ysym = YAHOO_SYMBOL_MAP.get(symbol, symbol)
        tf_cfg = {
            "M5": ("5m", "5d"),
            "M15": ("15m", "30d"),
            "H1": ("60m", "60d"),
            "H4": ("60m", "180d"),
        }
        interval, rng = tf_cfg.get(timeframe_str, ("60m", "60d"))
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ysym}?interval={interval}&range={rng}"
        try:
            with httpx.Client(timeout=10.0, headers={"User-Agent": "Mozilla/5.0"}) as client:
                resp = client.get(url)
                resp.raise_for_status()
                res = resp.json()["chart"]["result"][0]
            ts = res["timestamp"]
            q = res["indicators"]["quote"][0]
            df = pd.DataFrame({
                "time": pd.to_datetime(ts, unit="s"),
                "open": q["open"],
                "high": q["high"],
                "low": q["low"],
                "close": q["close"],
                "tick_volume": q.get("volume") or [100] * len(ts),
            }).dropna(subset=["open", "high", "low", "close"])

            if timeframe_str == "H4" and len(df) > 0:
                df = (
                    df.set_index("time")
                    .resample("4h")
                    .agg({"open": "first", "high": "max", "low": "min", "close": "last", "tick_volume": "sum"})
                    .dropna()
                    .reset_index()
                )
            if len(df) > 0:
                last_c = float(df["close"].iloc[-1])
                sec = get_sector(symbol)
                spread_bps = DEFAULT_SPECS.get(sec, DEFAULT_SPECS["other"])["spread_bps"]
                half = last_c * (spread_bps / 20000.0)
                self._price_cache[symbol] = (last_c - half, last_c + half)
            return df.tail(count).reset_index(drop=True)
        except Exception:
            return None

    def _calc_pnl_usd(self, direction: str, price_open: float, price_now: float, tick_size: float, tick_value: float, volume: float) -> float:
        diff = (price_now - price_open) if direction == "BUY" else (price_open - price_now)
        if tick_size <= 0:
            return 0.0
        return (diff / tick_size) * tick_value * volume

    def update_market_prices(self, price_overrides: Optional[dict[str, tuple[float, float]]] = None) -> list[dict]:
        """Actualiza precios de posiciones abiertas y cierra automáticamente las que toquen SL o TP."""
        closed_now = []
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT * FROM paper_positions").fetchall()
            for r in rows:
                sym = r["symbol"]
                if price_overrides and sym in price_overrides:
                    bid, ask = price_overrides[sym]
                else:
                    bid, ask = self._get_live_bid_ask(sym)
                if bid <= 0 or ask <= 0:
                    continue

                mark = bid if r["direction"] == "BUY" else ask
                sl = float(r["sl"])
                tp = float(r["tp"])
                hit_reason = None
                exit_price = mark

                if r["direction"] == "BUY":
                    if sl > 0 and mark <= sl:
                        hit_reason = "SL"
                        exit_price = sl
                    elif tp > 0 and mark >= tp:
                        hit_reason = "TP"
                        exit_price = tp
                else:
                    if sl > 0 and mark >= sl:
                        hit_reason = "SL"
                        exit_price = sl
                    elif tp > 0 and mark <= tp:
                        hit_reason = "TP"
                        exit_price = tp

                if hit_reason:
                    closed_now.append(self._finalize_close(conn, r, exit_price, hit_reason))
                else:
                    conn.execute(
                        "UPDATE paper_positions SET price_current = ? WHERE ticket = ?",
                        (mark, r["ticket"]),
                    )
        return closed_now

    def _finalize_close(self, conn: sqlite3.Connection, row: sqlite3.Row, exit_price: float, reason: str) -> dict:
        gross = self._calc_pnl_usd(
            row["direction"], float(row["price_open"]), float(exit_price),
            float(row["tick_size"]), float(row["tick_value"]), float(row["volume"])
        )
        comm = float(row["commission_usd"])
        net = round(gross - comm, 2)
        now = datetime.now(timezone.utc).isoformat()

        conn.execute(
            """
            INSERT INTO paper_history (
                ticket, symbol, sector, direction, volume, price_open, price_close,
                sl, tp, gross_pnl, commission_usd, profit, close_reason, comment, opened_at, closed_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                row["ticket"], row["symbol"], row["sector"], row["direction"], row["volume"],
                row["price_open"], exit_price, row["sl"], row["tp"], round(gross, 2),
                round(comm, 2), net, reason, row["comment"], row["opened_at"], now,
            ),
        )
        conn.execute("DELETE FROM paper_positions WHERE ticket = ?", (row["ticket"],))
        acc = conn.execute("SELECT balance, peak_equity FROM paper_account WHERE id = 1").fetchone()
        new_bal = round(float(acc["balance"]) + net, 2)
        new_peak = max(float(acc["peak_equity"]), new_bal)
        conn.execute("UPDATE paper_account SET balance = ?, peak_equity = ? WHERE id = 1", (new_bal, new_peak))
        return {"ticket": row["ticket"], "symbol": row["symbol"], "profit": net, "reason": reason}

    def execute_signal(self, sig: LiveSignal, max_slippage_sl_pct: float = 25.0) -> tuple[bool, Optional[int], str]:
        with self._lock:
            spec = self.get_symbol_spec(sig.symbol)
            if spec is None:
                return False, None, f"Sin cotización simulada para {sig.symbol}."

            with self._connect() as conn:
                acc_row = conn.execute("SELECT balance FROM paper_account WHERE id = 1").fetchone()
                if not acc_row or float(acc_row["balance"]) <= 5.0:
                    return False, None, "Saldo insuficiente en la cuenta simulada."

            base_price = float(spec["ask"]) if sig.direction == "BUY" else float(spec["bid"])
            # Simular slippage adverso realista
            slip = base_price * (self.slippage_bps / 10000.0)
            fill_price = (base_price + slip) if sig.direction == "BUY" else (base_price - slip)

            sl_dist = abs(sig.entry_price - sig.stop_loss)
            adverse_drift = (
                (fill_price - sig.entry_price)
                if sig.direction == "BUY"
                else (sig.entry_price - fill_price)
            )
            if sl_dist > 0 and adverse_drift > 0:
                slip_pct = (adverse_drift / sl_dist) * 100.0
                if slip_pct > max_slippage_sl_pct:
                    return (
                        False,
                        None,
                        f"[SIMULACIÓN] Orden cancelada por slippage excesivo ({slip_pct:.1f}% del SL; límite {max_slippage_sl_pct:.0f}%).",
                    )
            tp_dist = abs(sig.take_profit - sig.entry_price)
            digits = int(spec["digits"])
            sl = round((fill_price - sl_dist) if sig.direction == "BUY" else (fill_price + sl_dist), digits)
            tp = round((fill_price + tp_dist) if sig.direction == "BUY" else (fill_price - tp_dist), digits)
            comm = round(self.commission_per_lot_usd * float(sig.lot_size), 4)
            now = datetime.now(timezone.utc).isoformat()

            with self._connect() as conn:
                cur = conn.execute(
                    """
                    INSERT INTO paper_positions (
                        symbol, sector, direction, volume, price_open, price_current,
                        sl, tp, tick_size, tick_value, commission_usd, magic, comment, opened_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        sig.symbol, sig.sector, sig.direction, float(sig.lot_size), round(fill_price, digits),
                        round(fill_price, digits), sl, tp, float(spec["tick_size"]), float(spec["tick_value"]),
                        comm, BOT_MAGIC, f"PAPER:{sig.setup_name[:16]}", now,
                    ),
                )
                ticket = int(cur.lastrowid)
            return True, ticket, f"[SIMULACIÓN] Orden #{ticket} abierta en {round(fill_price, digits)} (comisión ${comm:.2f})"

    def modify_position_sl_tp(self, ticket: int, new_sl: float, new_tp: Optional[float] = None) -> tuple[bool, str]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM paper_positions WHERE ticket = ?", (ticket,)).fetchone()
            if not row:
                return False, f"Posición simulada #{ticket} no encontrada."
            tp_val = float(row["tp"]) if new_tp is None else float(new_tp)
            conn.execute(
                "UPDATE paper_positions SET sl = ?, tp = ? WHERE ticket = ?",
                (float(new_sl), tp_val, ticket),
            )
            return True, f"[SIMULACIÓN] SL de #{ticket} ({row['symbol']}) movido a {round(float(new_sl), 5)}"

    def close_position(self, ticket: int) -> tuple[bool, str]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM paper_positions WHERE ticket = ?", (ticket,)).fetchone()
            if not row:
                return False, f"Posición simulada #{ticket} no encontrada."
            res = self._finalize_close(conn, row, float(row["price_current"]), "MANUAL")
            return True, f"[SIMULACIÓN] Posición #{ticket} ({row['symbol']}) cerrada (P&L ${res['profit']:+.2f})."

    def close_bot_positions(self) -> dict:
        with self._lock:
            closed, failed = [], []
            for p in self.get_open_positions():
                ok, msg = self.close_position(p["ticket"])
                (closed if ok else failed).append(p["ticket"] if ok else {"ticket": p["ticket"], "error": msg})
            return {"closed": closed, "failed": failed}

    def emergency_close_all(self) -> dict:
        return self.close_bot_positions()

    def get_open_positions(self) -> list[dict]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT * FROM paper_positions ORDER BY ticket DESC").fetchall()
            out = []
            for r in rows:
                pnl = self._calc_pnl_usd(
                    r["direction"], float(r["price_open"]), float(r["price_current"]),
                    float(r["tick_size"]), float(r["tick_value"]), float(r["volume"])
                )
                out.append({
                    "ticket": int(r["ticket"]),
                    "symbol": r["symbol"],
                    "sector": r["sector"],
                    "direction": r["direction"],
                    "volume": round(float(r["volume"]), 4),
                    "price_open": float(r["price_open"]),
                    "price_current": float(r["price_current"]),
                    "sl": float(r["sl"]),
                    "tp": float(r["tp"]),
                    "profit": round(pnl - float(r["commission_usd"]), 2),
                    "magic": int(r["magic"]),
                    "comment": r["comment"],
                    "time": r["opened_at"][:16].replace("T", " ") + " UTC",
                })
            return out

    def get_recent_history(self, days: int = 30) -> list[dict]:
        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM paper_history WHERE closed_at >= ? ORDER BY closed_at DESC LIMIT 200",
                (cutoff,),
            ).fetchall()
            return [
                {
                    "ticket": int(r["ticket"]),
                    "symbol": r["symbol"],
                    "sector": r["sector"],
                    "direction": r["direction"],
                    "volume": round(float(r["volume"]), 4),
                    "price": float(r["price_close"]),
                    "price_open": float(r["price_open"]),
                    "profit": round(float(r["profit"]), 2),
                    "gross_pnl": round(float(r["gross_pnl"]), 2),
                    "commission_usd": round(float(r["commission_usd"]), 2),
                    "close_reason": r["close_reason"],
                    "comment": r["comment"],
                    "time": r["closed_at"][:16].replace("T", " ") + " UTC",
                    "closed_at": r["closed_at"],
                }
                for r in rows
            ]

    def get_account_status(self) -> dict:
        self.update_market_prices()
        with self._lock, self._connect() as conn:
            acc = conn.execute("SELECT * FROM paper_account WHERE id = 1").fetchone()
            bal = float(acc["balance"])
            init_bal = float(acc["initial_balance"])
            open_pos = self.get_open_positions()
            open_pnl = round(sum(float(p["profit"]) for p in open_pos), 2)
            equity = round(bal + open_pnl, 2)

            today_prefix = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            today_rows = conn.execute(
                "SELECT profit FROM paper_history WHERE closed_at LIKE ? ORDER BY closed_at ASC",
                (f"{today_prefix}%",),
            ).fetchall()

            today_closed = round(sum(float(r["profit"]) for r in today_rows), 2)
            consec_losses = 0
            for r in today_rows:
                if float(r["profit"]) < 0:
                    consec_losses += 1
                elif float(r["profit"]) > 0:
                    consec_losses = 0

            return {
                "connected": True,
                "is_paper": True,
                "login": "SIMULADOR",
                "server": "PaperTrading-Local",
                "company": "Simulación Realista (Comisión + Slippage)",
                "currency": "USD",
                "initial_balance": round(init_bal, 2),
                "balance": round(bal, 2),
                "equity": equity,
                "profit_open": open_pnl,
                "margin_free": equity,
                "leverage": 500,
                "trade_allowed": True,
                "algo_button_on": True,
                "today_closed_pnl": today_closed,
                "today_total_pnl": round(today_closed + open_pnl, 2),
                "today_closed_trades": len(today_rows),
                "today_consec_losses": consec_losses,
            }

    def get_available_symbols(self) -> list[dict]:
        all_syms = sorted(set(YAHOO_SYMBOL_MAP.keys()) | set(DEFAULT_WATCHLIST))
        return [
            {"name": s, "description": f"Simulado ({s})", "sector": get_sector(s), "path": get_sector(s)}
            for s in all_syms
        ]
