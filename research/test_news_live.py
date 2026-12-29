"""Prueba rápida del motor gratuito de noticias RSS + calendario económico USD."""
import asyncio
from news_engine import NewsEngine


async def main():
    ne = NewsEngine(blackout_minutes=30)
    await ne.refresh_watchlist_news(["BTCUSD", "NVDA", "AAPL", ".USTECHCash", "EURUSD"], force=True)
    summary = ne.get_dashboard_summary(["BTCUSD", "NVDA", "AAPL", ".USTECHCash", "EURUSD"])
    print("=== CALENDARIO MACRO USD ===")
    print("Escudo activo:", summary["macro"]["active"])
    print("Error calendario:", summary["macro"]["error"])
    print("Eventos alto impacto esta semana:", len(summary["macro"]["upcoming_high_impact"]))
    for ev in summary["macro"]["upcoming_high_impact"][:5]:
        print(f"  - [{ev['time_local']}] {ev['title']} (Pronóstico: {ev['forecast']})")

    print("\n=== TITULARES RSS EN VIVO ===")
    print("Total titulares:", len(summary["headlines_feed"]))
    for sym, d in summary["by_symbol"].items():
        print(f"  {sym:<12} | {d['sentiment']:<15} | Fuente: {d['source']} | Titulares: {len(d['headlines'])}")
        if d["headlines"]:
            print(f"      -> {d['headlines'][0]['title'][:95]}")


if __name__ == "__main__":
    asyncio.run(main())
