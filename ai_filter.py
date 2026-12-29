"""
Filtro opcional de Inteligencia Artificial (Gemini API) para Opción C-B.
Si el usuario configura una API Key gratuita de Gemini y activa el interruptor,
cada señal candidata pasa por una segunda opinión cualitativa en español.
Si está desactivado o sin clave, el motor matemático opera a costo $0.
"""
from __future__ import annotations

import json
import httpx

from engine_strategy import LiveSignal


async def evaluate_signal_with_gemini(
    signal: LiveSignal,
    api_key: str,
    recent_headlines: list[str] | None = None,
) -> tuple[bool, str]:
    """
    Consulta a Gemini Flash para validar coherencia técnica, riesgo y titulares recientes.
    Retorna (approved: bool, reason_es: str).
    """
    if not api_key or not api_key.strip():
        return True, "Filtro IA desactivado (sin API Key)."

    news_block = (
        "\n".join(f"  - {h}" for h in recent_headlines[:5])
        if recent_headlines
        else "  - Sin titulares recientes disponibles."
    )

    prompt = f"""Eres un gestor de riesgo cuantitativo estricto revisando una señal intradía automática.
Evalúa esta oportunidad junto con los titulares recientes y responde ÚNICAMENTE en JSON válido con dos campos:
{{"verdict": "APROBAR" o "RECHAZAR", "reason": "explicación clara en 1-2 frases en español sencillo para un principiante"}}

Datos de la señal:
- Activo: {signal.symbol} (sector: {signal.sector})
- Dirección: {signal.direction}
- Estrategia: {signal.setup_name}
- Puntaje técnico: {signal.score}/10
- Precio entrada: {signal.entry_price} | Stop Loss: {signal.stop_loss} | Take Profit: {signal.take_profit}
- Relación Riesgo/Beneficio: 1:{signal.rr_ratio}
- Riesgo estimado: ${signal.estimated_risk_usd} | Ganancia estimada: ${signal.estimated_reward_usd}
- RSI H1: {signal.rsi} | ADX H4: {signal.adx_h4} | Volumen relativo: {signal.rvol}x | Spread/SL: {signal.spread_to_sl_pct}%
- Motivos técnicos: {"; ".join(signal.reasons_es)}
- Titulares de noticias recientes del activo:
{news_block}

Reglas para rechazar:
- Rechaza si hay una noticia grave en contra de la dirección (ej. malos resultados, demanda, hackeo o caída brusca en una COMPRA).
- Rechaza si el RSI está demasiado extendido (>72 en compra o <28 en venta) o si el spread supera 13% del SL con baja fuerza ADX (<20).
- Aprueba si la confluencia técnica, el contexto de noticias y la relación riesgo/beneficio son sanos."""

    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"gemini-2.0-flash:generateContent?key={api_key.strip()}"
    )
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.1, "responseMimeType": "application/json"},
    }

    try:
        async with httpx.AsyncClient(timeout=12.0) as client:
            resp = await client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()
            text = data["candidates"][0]["content"]["parts"][0]["text"]
            parsed = json.loads(text)
            verdict = str(parsed.get("verdict", "APROBAR")).upper()
            reason = str(parsed.get("reason", "Validación completada por IA."))
            return (verdict == "APROBAR"), reason
    except Exception as exc:
        # En caso de caída de red de la API de IA, no bloquear por error técnico pero informarlo claramente
        return True, f"No se pudo contactar a Gemini API ({exc}); se mantiene criterio matemático."
