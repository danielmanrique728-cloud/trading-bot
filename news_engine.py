"""
Motor Gratuito de Noticias en Vivo y Escudo de Calendario Económico ($0, sin API Keys).
1) Escudo Macro: lee eventos de Alto Impacto en EE. UU. (CPI, Fed/FOMC, NFP, etc.)
   y bloquea nuevas entradas 30 min antes y después del anuncio.
2) Lector de Titulares RSS en vivo por activo (Yahoo Finance + Google News RSS)
   con detector de alertas negativas graves y resumen de sentimiento.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
import re
from typing import Optional
from urllib.parse import quote_plus
import xml.etree.ElementTree as ET

import httpx


# Mapeo limpio de símbolos de MT5 -> consultas de noticias
SYMBOL_NEWS_MAP = {
    "BTCUSD": {"yahoo": "BTC-USD", "query": "Bitcoin BTC price news"},
    "ETHUSD": {"yahoo": "ETH-USD", "query": "Ethereum ETH price news"},
    "SOLUSD": {"yahoo": "SOL-USD", "query": "Solana SOL crypto news"},
    ".USTECHCash": {"yahoo": "^NDX", "query": "Nasdaq 100 tech stocks market"},
    ".US500Cash": {"yahoo": "^GSPC", "query": "S&P 500 stock market"},
    ".US30Cash": {"yahoo": "^DJI", "query": "Dow Jones stock market"},
    "XAUUSD": {"yahoo": "GC=F", "query": "Gold price XAUUSD market"},
    "XAGUSD": {"yahoo": "SI=F", "query": "Silver price XAGUSD market"},
    "EURUSD": {"yahoo": "EURUSD=X", "query": "EUR USD forex Federal Reserve ECB"},
    "USDJPY": {"yahoo": "USDJPY=X", "query": "USD JPY forex Bank of Japan Federal Reserve"},
    "GBPUSD": {"yahoo": "GBPUSD=X", "query": "GBP USD forex Bank of England Federal Reserve"},
}

TRACKED_MACRO_CURRENCIES = {"USD", "EUR", "JPY", "GBP"}

NEGATION_PREFIXES = ("not ", "no ", "denies ", "denying ", "avoids ", "dismisses ", "without ")

SEVERE_NEGATIVE_KEYWORDS = (
    "bankruptcy", "fraud", "sec probe", "sec charges", "sec lawsuit", "indicted",
    "hacked", "exploit", "insolvency", "delisting", "crash", "plunge", "plunges",
    "tumbles", "collapses", "misses earnings", "earnings miss", "guidance cut",
    "slashed forecast", "downgrade", "downgraded", "investigation", "recall",
    "warning", "fined", "antitrust", "layoffs", "halted", "default",
)

POSITIVE_KEYWORDS = (
    "beats earnings", "earnings beat", "record revenue", "upgrade", "upgraded",
    "raises guidance", "strong demand", "surges", "rallies", "breakthrough",
    "partnership", "approved", "approval", "buyback", "outperforms", "bullish",
)

MILD_NEGATIVE_KEYWORDS = (
    "falls", "drops", "slips", "declines", "weak", "concerns", "risk", "selloff",
    "sell-off", "bearish", "lawsuit", "tariff", "inflation fears", "recession",
)


def _has_keyword(text: str, kw: str) -> bool:
    """Coincidencia por límite de palabra con protección básica contra negaciones."""
    m = re.search(rf"\b{re.escape(kw)}\b", text)
    if not m:
        return False
    prefix = text[max(0, m.start() - 14):m.start()]
    return not any(prefix.endswith(neg) for neg in NEGATION_PREFIXES)


def _score_headline(title: str) -> tuple[float, list[str], list[str]]:
    t = title.lower()
    score = 0.0
    neg_hits = []
    pos_hits = []
    for kw in SEVERE_NEGATIVE_KEYWORDS:
        if _has_keyword(t, kw):
            score -= 2.5
            neg_hits.append(kw)
    for kw in MILD_NEGATIVE_KEYWORDS:
        if _has_keyword(t, kw):
            score -= 0.8
    for kw in POSITIVE_KEYWORDS:
        if _has_keyword(t, kw):
            score += 1.4
            pos_hits.append(kw)
    return score, neg_hits, pos_hits


def _currencies_for_symbol(symbol: str) -> set[str]:
    s = symbol.upper()
    currencies = {"USD"}
    for cur in ("EUR", "JPY", "GBP"):
        if cur in s:
            currencies.add(cur)
    return currencies


class NewsEngine:
    def __init__(self, blackout_minutes: int = 30) -> None:
        self.blackout_minutes = blackout_minutes
        self._calendar_cache: list[dict] = []
        self._calendar_fetched_at: Optional[datetime] = None
        self._calendar_error: Optional[str] = None

        # symbol -> {"fetched_at": dt, "items": [...], "sentiment": str, "score": float, "alert": bool, "reason": str}
        self._news_cache: dict[str, dict] = {}

    async def refresh_calendar(self, force: bool = False) -> list[dict]:
        now = datetime.now(timezone.utc)
        if not force and self._calendar_fetched_at and (now - self._calendar_fetched_at) < timedelta(minutes=60):
            return self._calendar_cache

        urls = [
            "https://nfs.faireconomy.media/ff_calendar_thisweek.json",
        ]
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) TradingBotNews/1.0"}
        for url in urls:
            try:
                async with httpx.AsyncClient(timeout=12.0, follow_redirects=True) as client:
                    resp = await client.get(url, headers=headers)
                    resp.raise_for_status()
                    raw = resp.json()
                events = []
                for ev in raw:
                    impact = str(ev.get("impact", "")).strip()
                    country = str(ev.get("country", "")).strip().upper()
                    if impact.lower() != "high" or country not in TRACKED_MACRO_CURRENCIES:
                        continue
                    date_str = str(ev.get("date", "")).strip()
                    try:
                        ev_dt = datetime.fromisoformat(date_str).astimezone(timezone.utc)
                    except Exception:
                        continue
                    events.append({
                        "title": str(ev.get("title", "Evento Macro USD")),
                        "country": country,
                        "impact": "ALTO",
                        "time_utc": ev_dt.isoformat(),
                        "time_local": ev_dt.astimezone().strftime("%d/%m %H:%M"),
                        "forecast": str(ev.get("forecast", "") or "—"),
                        "previous": str(ev.get("previous", "") or "—"),
                    })
                events.sort(key=lambda x: x["time_utc"])
                self._calendar_cache = events
                self._calendar_fetched_at = now
                self._calendar_error = None
                return events
            except Exception as exc:
                self._calendar_error = str(exc)

        return self._calendar_cache

    def get_macro_shield_status(self, currencies: set[str] | None = None) -> dict:
        now = datetime.now(timezone.utc)
        window = timedelta(minutes=self.blackout_minutes)
        blocking = None
        upcoming = []
        allowed_cur = currencies or TRACKED_MACRO_CURRENCIES

        for ev in self._calendar_cache:
            if ev.get("country", "USD") not in allowed_cur:
                continue
            try:
                ev_dt = datetime.fromisoformat(ev["time_utc"])
            except Exception:
                continue
            delta = ev_dt - now
            mins = int(delta.total_seconds() // 60)
            ev_view = dict(ev)
            ev_view["minutes_until"] = mins
            if abs(delta) <= window:
                blocking = ev_view
            if ev_dt >= now - timedelta(minutes=30):
                upcoming.append(ev_view)

        calendar_stale = (
            self._calendar_fetched_at is None
            or (now - self._calendar_fetched_at) > timedelta(hours=6)
        )

        return {
            "active": blocking is not None,
            "blocking_event": blocking,
            "upcoming_high_impact": upcoming[:8],
            "blackout_minutes": self.blackout_minutes,
            "last_updated": self._calendar_fetched_at.astimezone().strftime("%H:%M:%S") if self._calendar_fetched_at else None,
            "calendar_stale": calendar_stale,
            "error": self._calendar_error,
        }

    async def _fetch_rss(self, url: str) -> list[dict]:
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) TradingBotNews/1.0"}
        async with httpx.AsyncClient(timeout=10.0, follow_redirects=True) as client:
            resp = await client.get(url, headers=headers)
            resp.raise_for_status()
            xml_text = resp.text

        root = ET.fromstring(xml_text)
        items = []
        for item in root.findall(".//item")[:8]:
            title = (item.findtext("title") or "").strip()
            link = (item.findtext("link") or "").strip()
            pub_raw = (item.findtext("pubDate") or "").strip()
            source = (item.findtext("source") or "").strip()
            if not title:
                continue
            # Limpiar etiquetas HTML si hubiera
            title = re.sub(r"<[^>]+>", "", title)
            pub_iso = None
            age_hours = 12.0
            if pub_raw:
                try:
                    dt = parsedate_to_datetime(pub_raw)
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=timezone.utc)
                    dt_utc = dt.astimezone(timezone.utc)
                    pub_iso = dt_utc.astimezone().strftime("%d/%m %H:%M")
                    age_hours = max((datetime.now(timezone.utc) - dt_utc).total_seconds() / 3600.0, 0.0)
                except Exception:
                    pass
            sc, neg_hits, pos_hits = _score_headline(title)
            items.append({
                "title": title,
                "link": link,
                "published": pub_iso or "Reciente",
                "age_hours": round(age_hours, 1),
                "source": source or "Finanzas RSS",
                "score": round(sc, 2),
                "risk_keywords": neg_hits,
                "positive_keywords": pos_hits,
            })
        return items

    async def get_symbol_news(self, symbol: str, force: bool = False) -> dict:
        now = datetime.now(timezone.utc)
        cached = self._news_cache.get(symbol)
        if not force and cached and (now - cached["fetched_at"]) < timedelta(minutes=20):
            return cached["data"]

        mapping = SYMBOL_NEWS_MAP.get(symbol)
        yahoo_sym = mapping["yahoo"] if mapping else symbol
        g_query = mapping["query"] if mapping else f"{symbol} stock price news"

        items: list[dict] = []
        source_used = "Yahoo Finance RSS"
        try:
            url_y = f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={quote_plus(yahoo_sym)}&region=US&lang=en-US"
            items = await self._fetch_rss(url_y)
        except Exception:
            items = []

        if not items:
            source_used = "Google News RSS"
            try:
                url_g = f"https://news.google.com/rss/search?q={quote_plus(g_query + ' when:2d')}&hl=en-US&gl=US&ceid=US:en"
                items = await self._fetch_rss(url_g)
            except Exception:
                items = []

        # Evaluar titulares recientes (últimas 36h pesan más)
        recent = [it for it in items if it["age_hours"] <= 36.0] or items[:5]
        total_score = round(sum(it["score"] for it in recent[:6]), 2)
        severe_hits = [kw for it in recent[:6] for kw in it.get("risk_keywords", [])]
        pos_hits = [kw for it in recent[:6] for kw in it.get("positive_keywords", [])]

        alert_negative = False
        alert_positive = False
        if total_score <= -3.0 or len(severe_hits) >= 2:
            sentiment = "Alerta Negativa"
            alert_negative = True
            reason = f"Titulares recientes con alerta negativa fuerte ({', '.join(sorted(set(severe_hits))[:3]) or 'caída brusca'})."
        elif total_score >= 3.0 or len(pos_hits) >= 3:
            sentiment = "Catalizador Positivo"
            alert_positive = True
            reason = f"Titulares con fuerte catalizador alcista ({', '.join(sorted(set(pos_hits))[:3])})."
        elif total_score >= 1.5:
            sentiment = "Positivo"
            reason = "Titulares recientes mayormente favorables."
        elif total_score < -1.0:
            sentiment = "Cautela"
            reason = "Tono mixto/ligeramente negativo en noticias recientes."
        else:
            sentiment = "Neutral"
            reason = "Sin alertas graves en titulares recientes."

        data = {
            "symbol": symbol,
            "source": source_used,
            "sentiment": sentiment,
            "score": total_score,
            "alert_negative": alert_negative,
            "alert_positive": alert_positive,
            "reason": reason,
            "headlines": items[:5],
            "updated_at": now.astimezone().strftime("%H:%M:%S"),
        }
        self._news_cache[symbol] = {"fetched_at": now, "data": data}
        return data

    async def refresh_watchlist_news(self, symbols: list[str], force: bool = False) -> dict:
        await self.refresh_calendar(force=force)
        sem = asyncio.Semaphore(4)

        async def _fetch_one(sym: str) -> tuple[str, dict]:
            async with sem:
                return sym, await self.get_symbol_news(sym, force=force)

        pairs = await asyncio.gather(*(_fetch_one(s) for s in symbols), return_exceptions=False)
        return dict(pairs)

    def check_news_guard_for_signal(self, symbol: str, direction: str) -> tuple[bool, str]:
        """
        Verifica si las noticias bloquean la operación propuesta.
        Retorna (allowed: bool, note_es: str).
        """
        macro = self.get_macro_shield_status(currencies=_currencies_for_symbol(symbol))
        if macro["active"]:
            ev = macro["blocking_event"]
            return False, f"Escudo Macro activo: noticia de alto impacto {ev['country']} ({ev['title']}) muy cerca."

        cached = self._news_cache.get(symbol)
        if cached:
            d = cached["data"]
            if direction == "BUY" and d.get("alert_negative"):
                return False, f"Escudo de Noticias bloqueó compra en {symbol}: {d['reason']}"
            if direction == "SELL" and d.get("alert_positive"):
                return False, f"Escudo de Noticias bloqueó venta en {symbol}: {d['reason']}"
            return True, f"Noticias {symbol}: {d['sentiment']} ({d['reason']})"
        return True, "Sin alertas negativas de noticias."

    def get_dashboard_summary(self, watchlist: list[str]) -> dict:
        macro = self.get_macro_shield_status()
        feed = []
        alerts = []
        for sym in watchlist:
            c = self._news_cache.get(sym)
            if not c:
                continue
            d = c["data"]
            if d["alert_negative"]:
                alerts.append({"symbol": sym, "reason": d["reason"]})
            for h in d["headlines"][:2]:
                feed.append({
                    "symbol": sym,
                    "sentiment": d["sentiment"],
                    "title": h["title"],
                    "published": h["published"],
                    "link": h["link"],
                    "source": h["source"],
                })
        return {
            "macro": macro,
            "alerts": alerts,
            "headlines_feed": feed[:24],
            "by_symbol": {sym: self._news_cache[sym]["data"] for sym in watchlist if sym in self._news_cache},
        }
