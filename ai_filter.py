"""
Filtro opcional de Inteligencia Artificial (Gemini API) para Opción C-B.
Si el usuario configura una API Key de Gemini y activa el interruptor,
cada señal candidata pasa por una segunda opinión cualitativa en español.
Si está desactivado o sin clave, el motor matemático opera a costo $0.
"""
from __future__ import annotations

import json
import httpx

from engine_strategy import LiveSignal

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"


async def evaluate_signal_with_gemini(
    signal: LiveSignal,
    api_key: str,
    recent_headlines: list[str] | None = None,
    tf_pair: str = "H1/H4",
    model: str = DEFAULT_GEMINI_MODEL,
) -> tuple[str, str]:
    """
    Consulta a Gemini Flash para validar coherencia técnica, riesgo y titulares recientes.
    Retorna (verdict: "APPROVE" | "REJECT" | "ERROR", reason_es: str).
    """
    if not api_key or not api_key.strip():
        return "APPROVE", "Filtro IA desactivado (sin API Key)."

    ltf, htf = (tf_pair.split("/") + ["H4"])[:2] if "/" in tf_pair else ("H1", "H4")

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
- Estrategia: {signal.setup_name} ({ltf}/{htf})
- Puntaje técnico: {signal.score}/10
- Precio entrada: {signal.entry_price} | Stop Loss: {signal.stop_loss} | Take Profit: {signal.take_profit}
- Relación Riesgo/Beneficio: 1:{signal.rr_ratio}
- Riesgo estimado: ${signal.estimated_risk_usd} | Ganancia estimada: ${signal.estimated_reward_usd}
- RSI {ltf}: {signal.rsi} | ADX {htf}: {signal.adx_h4} | Volumen relativo: {signal.rvol}x | Spread/SL: {signal.spread_to_sl_pct}%
- Motivos técnicos: {"; ".join(signal.reasons_es)}
- Titulares de noticias recientes del activo:
{news_block}

Reglas para rechazar:
- Rechaza si hay una noticia grave en contra de la dirección (ej. malos resultados, demanda, hackeo o caída brusca en una COMPRA; o fuerte catalizador alcista en una VENTA).
- Rechaza si el RSI está demasiado extendido (>72 en compra o <28 en venta) o si el spread supera 13% del SL con baja fuerza ADX (<20).
- Aprueba si la confluencia técnica, el contexto de noticias y la relación riesgo/beneficio son sanos."""

    model_name = (model or DEFAULT_GEMINI_MODEL).strip()
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model_name}:generateContent?key={api_key.strip()}"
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
            verdict = str(parsed.get("verdict", "RECHAZAR")).upper()
            reason = str(parsed.get("reason", "Validación completada por IA."))
            return ("APPROVE" if verdict == "APROBAR" else "REJECT"), reason
    except Exception as exc:
        return "ERROR", f"No se pudo contactar a Gemini API ({exc})."
