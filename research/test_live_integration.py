"""Prueba de integración en vivo (solo lectura, sin colocar órdenes) contra FastAPI + MT5."""
import asyncio
import httpx
from app import app, bridge, runner


async def main():
    bridge.ensure_connected()
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        r_html = await client.get("/")
        assert r_html.status_code == 200 and "Bot de Precisión MT5" in r_html.text, "HTML falló"

        r_sym = await client.get("/api/symbols")
        assert r_sym.status_code == 200
        syms = r_sym.json()["symbols"]

        r_scan = await client.post("/api/bot/scan-now")
        assert r_scan.status_code == 200
        scan = r_scan.json()
        assert scan.get("ok"), f"Scan falló: {scan}"

        r_state = await client.get("/api/state")
        assert r_state.status_code == 200
        st = r_state.json()

        print("=== PRUEBA DE INTEGRACIÓN EXITOSA ===")
        print(f"HTML status: {r_html.status_code} ({len(r_html.text)} bytes)")
        print(f"Cuenta MT5: #{st['account']['login']} | Servidor: {st['account']['server']} | Saldo: ${st['account']['balance']}")
        print(f"Algo Trading activo: {st['account']['trade_allowed']}")
        print(f"Símbolos seleccionables en panel: {len(syms)}")
        print(f"Activos escaneados en radar: {len(st['radar'])}")
        print(f"Señales pendientes ahora: {len(st['pending_signals'])}")
        for item in st["radar"]:
            print(f"  - {item['symbol']:<12} | {item.get('trend_h4','—'):<14} | RSI={str(item.get('rsi_h1','—')):<5} | {item['status']}")
    bridge.shutdown()


if __name__ == "__main__":
    asyncio.run(main())
