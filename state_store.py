"""
Persistencia local en SQLite para el Bot de Trading MT5.
Evita pérdida de estado ante reinicios:
  - Velas ya procesadas (evita duplicar señales tras reiniciar)
  - Señales pendientes de Copiloto y su historial
  - Estado de gestión activa de posiciones (SL inicial, R inicial, breakeven aplicado, última actualización trailing)
  - Registro de actividad persistente
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import threading
from typing import Any, Optional


class StateStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self._lock = threading.RLock()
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

                CREATE TABLE IF NOT EXISTS processed_bars (
                    symbol TEXT NOT NULL,
                    bar_time TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (symbol, bar_time)
                );

                CREATE TABLE IF NOT EXISTS pending_signals (
                    id TEXT PRIMARY KEY,
                    payload TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS signal_history (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    signal_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS managed_positions (
                    ticket INTEGER PRIMARY KEY,
                    symbol TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    entry_price REAL NOT NULL,
                    initial_sl REAL NOT NULL,
                    initial_tp REAL NOT NULL,
                    initial_r REAL NOT NULL,
                    breakeven_done INTEGER NOT NULL DEFAULT 0,
                    trailing_sl REAL,
                    opened_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS activity_log (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    time_str TEXT NOT NULL,
                    level TEXT NOT NULL,
                    message TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS trade_journal (
                    position_id INTEGER PRIMARY KEY,
                    symbol TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    status TEXT NOT NULL,
                    outcome TEXT,
                    pnl_usd REAL,
                    payload TEXT NOT NULL,
                    opened_at TEXT NOT NULL,
                    closed_at TEXT,
                    updated_at TEXT NOT NULL
                );
                """
            )

    # --- Velas procesadas ---
    def is_bar_processed(self, symbol: str, bar_time: str) -> bool:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM processed_bars WHERE symbol = ? AND bar_time = ?",
                (symbol, bar_time),
            ).fetchone()
            return row is not None

    def mark_bar_processed(self, symbol: str, bar_time: str) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO processed_bars (symbol, bar_time, created_at) VALUES (?, ?, ?)",
                (symbol, bar_time, now),
            )
            # Mantener la tabla acotada a las últimas 2000 velas
            conn.execute(
                """
                DELETE FROM processed_bars
                WHERE rowid NOT IN (
                    SELECT rowid FROM processed_bars ORDER BY created_at DESC LIMIT 2000
                )
                """
            )

    # --- Señales pendientes ---
    def save_pending_signal(self, signal_id: str, payload: dict[str, Any]) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO pending_signals (id, payload, created_at) VALUES (?, ?, ?)",
                (signal_id, json.dumps(payload, ensure_ascii=False), now),
            )

    def delete_pending_signal(self, signal_id: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM pending_signals WHERE id = ?", (signal_id,))

    def load_pending_signals(self) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT payload FROM pending_signals ORDER BY created_at DESC").fetchall()
            out = []
            for r in rows:
                try:
                    out.append(json.loads(r["payload"]))
                except Exception:
                    continue
            return out

    # --- Historial de señales ---
    def append_signal_history(self, payload: dict[str, Any]) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO signal_history (signal_id, status, payload, created_at) VALUES (?, ?, ?, ?)",
                (
                    str(payload.get("id", "")),
                    str(payload.get("status", "unknown")),
                    json.dumps(payload, ensure_ascii=False),
                    now,
                ),
            )
            conn.execute(
                """
                DELETE FROM signal_history
                WHERE seq NOT IN (
                    SELECT seq FROM signal_history ORDER BY seq DESC LIMIT 500
                )
                """
            )

    def load_signal_history(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT payload FROM signal_history ORDER BY seq DESC LIMIT ?",
                (limit,),
            ).fetchall()
            out = []
            for r in rows:
                try:
                    out.append(json.loads(r["payload"]))
                except Exception:
                    continue
            return out

    # --- Posiciones gestionadas (Breakeven / Trailing / Max Hold) ---
    def upsert_managed_position(
        self,
        ticket: int,
        symbol: str,
        direction: str,
        entry_price: float,
        initial_sl: float,
        initial_tp: float,
        initial_r: float,
        breakeven_done: bool = False,
        trailing_sl: Optional[float] = None,
        opened_at: Optional[str] = None,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connect() as conn:
            existing = conn.execute(
                "SELECT opened_at, breakeven_done, trailing_sl FROM managed_positions WHERE ticket = ?",
                (ticket,),
            ).fetchone()
            if existing:
                conn.execute(
                    """
                    UPDATE managed_positions
                    SET breakeven_done = ?, trailing_sl = ?, updated_at = ?
                    WHERE ticket = ?
                    """,
                    (
                        1 if (breakeven_done or existing["breakeven_done"]) else 0,
                        trailing_sl if trailing_sl is not None else existing["trailing_sl"],
                        now,
                        ticket,
                    ),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO managed_positions (
                        ticket, symbol, direction, entry_price, initial_sl, initial_tp,
                        initial_r, breakeven_done, trailing_sl, opened_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ticket,
                        symbol,
                        direction,
                        entry_price,
                        initial_sl,
                        initial_tp,
                        initial_r,
                        1 if breakeven_done else 0,
                        trailing_sl,
                        opened_at or now,
                        now,
                    ),
                )

    def get_managed_position(self, ticket: int) -> Optional[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM managed_positions WHERE ticket = ?",
                (ticket,),
            ).fetchone()
            return dict(row) if row else None

    def prune_closed_positions(self, open_tickets: set[int]) -> None:
        with self._lock, self._connect() as conn:
            if not open_tickets:
                conn.execute("DELETE FROM managed_positions")
                return
            placeholders = ",".join("?" for _ in open_tickets)
            conn.execute(
                f"DELETE FROM managed_positions WHERE ticket NOT IN ({placeholders})",
                tuple(open_tickets),
            )

    # --- Activity log ---
    def append_activity(self, time_str: str, level: str, message: str) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO activity_log (time_str, level, message, created_at) VALUES (?, ?, ?, ?)",
                (time_str, level, message, now),
            )
            conn.execute(
                """
                DELETE FROM activity_log
                WHERE seq NOT IN (
                    SELECT seq FROM activity_log ORDER BY seq DESC LIMIT 300
                )
                """
            )

    def load_activity(self, limit: int = 80) -> list[dict[str, str]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT time_str, level, message FROM activity_log ORDER BY seq DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [{"time": r["time_str"], "level": r["level"], "message": r["message"]} for r in rows]

    # --- Diario de Aprendizaje Automático (Post-Trade Journal) ---
    def upsert_trade_journal(
        self,
        position_id: int,
        symbol: str,
        direction: str,
        status: str,
        payload: dict[str, Any],
        outcome: Optional[str] = None,
        pnl_usd: Optional[float] = None,
        opened_at: Optional[str] = None,
        closed_at: Optional[str] = None,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connect() as conn:
            existing = conn.execute(
                "SELECT opened_at, closed_at FROM trade_journal WHERE position_id = ?",
                (int(position_id),),
            ).fetchone()
            open_ts = opened_at or (existing["opened_at"] if existing else now)
            close_ts = closed_at or (existing["closed_at"] if existing else None)
            conn.execute(
                """
                INSERT OR REPLACE INTO trade_journal (
                    position_id, symbol, direction, status, outcome, pnl_usd,
                    payload, opened_at, closed_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    int(position_id),
                    str(symbol),
                    str(direction),
                    str(status),
                    outcome,
                    pnl_usd,
                    json.dumps(payload, ensure_ascii=False),
                    open_ts,
                    close_ts,
                    now,
                ),
            )

    def get_trade_journal_entry(self, position_id: int) -> Optional[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT payload FROM trade_journal WHERE position_id = ?",
                (int(position_id),),
            ).fetchone()
            if not row:
                return None
            try:
                return json.loads(row["payload"])
            except Exception:
                return None

    def get_studied_position_ids(self) -> set[int]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT position_id FROM trade_journal WHERE status = 'studied'"
            ).fetchall()
            return {int(r["position_id"]) for r in rows}

    def load_trade_journal(self, limit: int = 50, only_studied: bool = False) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            if only_studied:
                rows = conn.execute(
                    "SELECT payload FROM trade_journal WHERE status = 'studied' ORDER BY COALESCE(closed_at, updated_at) DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT payload FROM trade_journal ORDER BY COALESCE(closed_at, updated_at) DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            out = []
            for r in rows:
                try:
                    out.append(json.loads(r["payload"]))
                except Exception:
                    continue
            return out
