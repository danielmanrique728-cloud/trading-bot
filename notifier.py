"""
Notificador asíncrono por Telegram (opcional, costo $0).
Envía alertas críticas y operativas (nuevas señales Copiloto, ejecuciones en Automático,
movimientos a Breakeven/Trailing, Kill Switch y caídas detectadas por el Watchdog).
Incluye rate-limiting por clave para no saturar el chat.
"""
from __future__ import annotations

import time
import httpx


class TelegramNotifier:
    def __init__(self, min_interval_sec: float = 10.0) -> None:
        self._min_interval = min_interval_sec
        self._last_sent_by_key: dict[str, float] = {}

    @staticmethod
    def is_configured(token: str | None, chat_id: str | None) -> bool:
        return bool((token or "").strip() and (chat_id or "").strip())

    async def send(
        self,
        token: str | None,
        chat_id: str | None,
        text: str,
        dedupe_key: str | None = None,
        force: bool = False,
    ) -> bool:
        if not self.is_configured(token, chat_id):
            return False

        now = time.monotonic()
        if dedupe_key and not force:
            last = self._last_sent_by_key.get(dedupe_key, 0.0)
            if (now - last) < self._min_interval:
                return False
            self._last_sent_by_key[dedupe_key] = now

        url = f"https://api.telegram.org/bot{token.strip()}/sendMessage"
        payload = {
            "chat_id": str(chat_id).strip(),
            "text": text[:3900],
            "disable_web_page_preview": True,
        }
        try:
            async with httpx.AsyncClient(timeout=8.0) as client:
                resp = await client.post(url, json=payload)
                return resp.status_code == 200
        except Exception:
            return False
