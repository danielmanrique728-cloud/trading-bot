"""
Control Remoto Interactivo por Telegram (Long-Polling sin abrir puertos).
Solo obedece mensajes provenientes del `telegram_chat_id` autorizado en config.json.

Comandos disponibles desde tu celular:
  /ayuda              - Muestra los comandos disponibles
  /estado             - Saldo, equidad, P&L hoy, posiciones abiertas y estado del bot
  /pausar             - Pausa el bot
  /reanudar           - Inicia/reanuda el bot
  /modo auto|copiloto - Cambia el modo operativo
  /aprobar <ID>       - Aprueba y ejecuta una señal pendiente de Copiloto
  /rechazar <ID>      - Rechaza una señal pendiente de Copiloto
  /cerrar_todo        - EMERGENCIA: pausa el bot y cierra todas las posiciones del bot
  /reporte            - Genera y envía el reporte diario "¿Qué hubiera pasado con dinero real?"
  /intel <SIMBOLO>    - Muestra inteligencia multi-fuente y filtro anti-estafas del símbolo
"""
from __future__ import annotations

import asyncio
from typing import Optional
import httpx


class TelegramCommander:
    def __init__(self, runner) -> None:
        self.runner = runner
        self._offset: int = 0
        self._running: bool = False
        self._task: Optional[asyncio.Task] = None

    def start(self) -> None:
        if self._task is None or self._task.done():
            self._running = True
            self._task = asyncio.create_task(self._poll_loop())

    def stop(self) -> None:
        self._running = False
        if self._task and not self._task.done():
            self._task.cancel()

    async def handle_command(self, text: str, chat_id: str) -> Optional[str]:
        """Procesa un comando de Telegram y retorna la respuesta (o None si no está autorizado)."""
        allowed_chat = str(self.runner.config.get("telegram_chat_id", "") or "").strip()
        if not allowed_chat or str(chat_id).strip() != allowed_chat:
            return None

        raw = (text or "").strip()
        if not raw.startswith("/"):
            return None

        parts = raw.split()
        cmd = parts[0].lower().split("@")[0]
        arg = parts[1] if len(parts) > 1 else ""

        if cmd in ("/ayuda", "/help", "/start"):
            return (
                "🤖 Comandos del Bot de Trading MT5:\n"
                "/estado — Saldo, P&L hoy y posiciones\n"
                "/pausar — Detener escaneo\n"
                "/reanudar — Iniciar escaneo\n"
                "/modo auto | copiloto — Cambiar modo\n"
                "/aprobar <ID> — Ejecutar señal pendiente\n"
                "/rechazar <ID> — Descartar señal pendiente\n"
                "/reporte — Reporte diario (¿qué habría pasado en real?)\n"
                "/intel <SIMBOLO> — Ver noticias verificadas vs rumores\n"
                "/cerrar_todo — EMERGENCIA: pausar y cerrar posiciones"
            )

        if cmd == "/estado":
            st = await self.runner.get_full_state()
            acc = st["account"]
            bot = st["bot"]
            pos = st["open_positions"]
            pend = st["pending_signals"]
            broker_lbl = "SIMULACIÓN" if acc.get("is_paper") else "MT5"
            lines = [
                f"📡 ESTADO ({broker_lbl}) — {'🟢 ACTIVO' if bot['running'] else '⏸️ PAUSADO'}",
                f"Modo: {bot['mode'].upper()} | Perfil: {st['config']['strategy_profile']}",
                f"Saldo: ${acc.get('balance', 0):.2f} | Equidad: ${acc.get('equity', 0):.2f}",
                f"P&L Hoy: ${acc.get('today_total_pnl', 0):+.2f} | Posiciones abiertas: {len(pos)}",
                f"Señales pendientes Copiloto: {len(pend)}",
            ]
            if bot.get("kill_switch_triggered"):
                lines.append(f"🛑 Kill Switch: {bot.get('kill_switch_reason')}")
            for p in pos[:5]:
                lines.append(f"  • #{p['ticket']} {p['direction']} {p['symbol']} P&L: ${p['profit']:+.2f}")
            for s in pend[:3]:
                lines.append(f"  🔔 Pendiente [{s['id']}]: {s['direction']} {s['symbol']} ({s['score']}/10)")
            return "\n".join(lines)

        if cmd == "/pausar":
            self.runner.stop("Pausado remotamente desde Telegram.")
            return "⏸️ Bot pausado correctamente."

        if cmd == "/reanudar":
            self.runner.start()
            return f"🟢 Bot reanudado en modo {self.runner.config.get('mode', 'copilot').upper()}."

        if cmd == "/modo":
            m = arg.lower()
            if m in ("copiloto", "copilot"):
                self.runner.update_config({"mode": "copilot"})
                return "🧭 Modo cambiado a COPILOTO."
            if m in ("auto", "automatico", "automático"):
                self.runner.update_config({"mode": "auto"})
                return "🤖 Modo cambiado a AUTOMÁTICO."
            return "Uso: /modo auto  o  /modo copiloto"

        if cmd == "/aprobar":
            if not arg:
                return "Uso: /aprobar <ID_SEÑAL>"
            res = await self.runner.approve_signal(arg)
            return f"✅ {res.get('message')}" if res.get("ok") else f"❌ {res.get('error') or res.get('message')}"

        if cmd == "/rechazar":
            if not arg:
                return "Uso: /rechazar <ID_SEÑAL>"
            res = self.runner.reject_signal(arg)
            return "🗑️ Señal rechazada." if res.get("ok") else f"❌ {res.get('error')}"

        if cmd == "/cerrar_todo":
            self.runner.stop("EMERGENCIA activada desde Telegram.")
            res = await asyncio.to_thread(self.runner.active_broker.close_bot_positions)
            return f"🚨 Emergencia ejecutada. Posiciones cerradas: {len(res.get('closed', []))}."

        if cmd == "/reporte":
            rep = await self.runner.generate_daily_report_now(send_telegram=False)
            return rep["telegram_summary"]

        if cmd == "/intel":
            sym = arg.upper() if arg else "BTCUSD"
            info = self.runner.intel.get_symbol_intel(sym)
            return (
                f"🧠 INTELIGENCIA {sym}\n"
                f"Sentimiento verificado: {info['verified_score']} ({info['verified_count']} fuentes)\n"
                f"Rumores sociales sin confirmar: {info['rumor_count']}\n"
                f"Spam/Estafas bloqueadas: {info['scam_blocked_count']}"
            )

        return "Comando no reconocido. Envía /ayuda para ver la lista."

    async def _poll_loop(self) -> None:
        while self._running:
            token = str(self.runner.config.get("telegram_bot_token", "") or "").strip()
            chat_id = str(self.runner.config.get("telegram_chat_id", "") or "").strip()
            if not token or not chat_id:
                await asyncio.sleep(10)
                continue

            try:
                url = f"https://api.telegram.org/bot{token}/getUpdates"
                params = {"offset": self._offset, "timeout": 20}
                async with httpx.AsyncClient(timeout=28.0) as client:
                    resp = await client.get(url, params=params)
                    if resp.status_code == 200:
                        for upd in resp.json().get("result", []):
                            self._offset = max(self._offset, int(upd["update_id"]) + 1)
                            msg = upd.get("message") or {}
                            txt = msg.get("text", "")
                            cid = str((msg.get("chat") or {}).get("id", ""))
                            reply = await self.handle_command(txt, cid)
                            if reply:
                                await self.runner._notify(reply, force=True)
            except asyncio.CancelledError:
                break
            except Exception:
                await asyncio.sleep(5)
