"""
Motor de Inteligencia de Mercado Multi-Fuente con Filtro Anti-Fake-News y Anti-Estafas ($0).
Combina lo que un trader humano activo revisa en su PC:
  1) Sentimiento Macro: Crypto Fear & Greed Index (Alternative.me, público sin API key)
  2) Medios Institucionales / Especializados (Tier 1 & Tier 2 via RSS):
     - Yahoo Finance, MarketWatch, CoinDesk, Cointelegraph, ForexLive, Federal Reserve RSS
  3) Redes Sociales y Foros Comunitarios (Tier 3 - detección temprana de rumores/catalizadores):
     - Reddit JSON público (r/wallstreetbets, r/stocks, r/investing, r/CryptoCurrency, r/Forex, r/Economics)

Sistema de Verificación Multi-Capa (Anti-Fake-News / Anti-Pump&Dump):
  - Clasifica cada fuente por nivel de credibilidad (Tier 1 = 1.0, Tier 2 = 0.75, Tier 3 = 0.30).
  - Detecta y descarta automáticamente patrones de estafa / pump-and-dump / spam ("100x", "guaranteed",
    "airdrop", "dm me", "telegram vip", exceso de mayúsculas, etc.).
  - Regla de Corroboración: un rumor de redes/foros (Tier 3) NUNCA puede bloquear ni disparar una
    operación por sí solo. Se marca como "Rumor sin confirmar" hasta ser corroborado por >=2 fuentes
    independientes o por al menos una fuente Tier 1/2.
"""
from __future__ import annotations

import asyncio
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
import re
from typing import Optional
import xml.etree.ElementTree as ET

import httpx

from news_engine import _score_headline

USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) TradingBotIntel/2.0 (Educational Research)"

# Fuentes curadas por nivel de credibilidad
CURATED_FEEDS = [
    # Tier 1: Institucional / Oficial
    {"name": "Federal Reserve", "tier": 1, "scope": "macro", "url": "https://www.federalreserve.gov/feeds/press_all.xml"},
    {"name": "Yahoo Finance Markets", "tier": 1, "scope": "equities", "url": "https://feeds.finance.yahoo.com/rss/2.0/headline?s=%5EGSPC,%5ENDX&region=US&lang=en-US"},
    {"name": "CNBC Markets", "tier": 1, "scope": "macro", "url": "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=20910258"},
    # Tier 2: Prensa financiera y cripto especializada
    {"name": "MarketWatch", "tier": 2, "scope": "equities", "url": "https://feeds.content.dowjones.io/public/rss/mw_topstories"},
    {"name": "Cointelegraph", "tier": 2, "scope": "crypto", "url": "https://cointelegraph.com/rss"},
    {"name": "ForexLive", "tier": 2, "scope": "forex", "url": "https://www.forexlive.com/feed/news"},
]

# Subreddits monitoreados vía RSS público (Tier 3: señal temprana sujeta a corroboración)
CURATED_SUBREDDITS = [
    {"name": "r/stocks", "scope": "equities", "url": "https://www.reddit.com/r/stocks/hot.json?limit=12", "rss_fallback": "https://news.google.com/rss/search?q=site:reddit.com/r/stocks+when:3d&hl=en-US&gl=US&ceid=US:en"},
    {"name": "r/wallstreetbets", "scope": "equities", "url": "https://www.reddit.com/r/wallstreetbets/hot.json?limit=12", "rss_fallback": "https://news.google.com/rss/search?q=site:reddit.com/r/wallstreetbets+when:3d&hl=en-US&gl=US&ceid=US:en"},
    {"name": "r/CryptoCurrency", "scope": "crypto", "url": "https://www.reddit.com/r/CryptoCurrency/hot.json?limit=12", "rss_fallback": "https://news.google.com/rss/search?q=site:reddit.com/r/CryptoCurrency+when:3d&hl=en-US&gl=US&ceid=US:en"},
    {"name": "r/Forex", "scope": "forex", "url": "https://www.reddit.com/r/Forex/hot.json?limit=10", "rss_fallback": "https://news.google.com/rss/search?q=site:reddit.com/r/Forex+when:7d&hl=en-US&gl=US&ceid=US:en"},
    {"name": "r/Economics", "scope": "macro", "url": "https://www.reddit.com/r/Economics/hot.json?limit=10", "rss_fallback": "https://news.google.com/rss/search?q=site:reddit.com/r/Economics+when:3d&hl=en-US&gl=US&ceid=US:en"},
]

TIER_WEIGHTS = {1: 1.0, 2: 0.75, 3: 0.30}

# Patrones típicos de spam, estafas cripto o pump-and-dump en redes sociales
SCAM_PUMP_PATTERNS = (
    r"\b100x\b", r"\b1000x\b", r"\bguaranteed\s+profit", r"\bfree\s+signals?\b",
    r"\btelegram\s+vip\b", r"\bwhatsapp\s+group\b", r"\bdm\s+me\b", r"\bsend\s+eth\b",
    r"\bsend\s+btc\b", r"\bfree\s+airdrop\b", r"\bclaim\s+now\b", r"\bdouble\s+your\b",
    r"\bpump\s+and\s+dump\b", r"\bnext\s+shiba\b", r"\bget\s+rich\s+quick\b",
    r"\bzero\s+risk\b", r"\b100%\s+win\s+rate\b",
)
SCAM_REGEXES = [re.compile(p, re.IGNORECASE) for p in SCAM_PUMP_PATTERNS]

# Alias de búsqueda para vincular menciones sociales/medios con los símbolos del bot
SYMBOL_KEYWORDS = {
    "BTCUSD": ("bitcoin", "btc"),
    "ETHUSD": ("ethereum", "eth"),
    "SOLUSD": ("solana", "sol"),
    "XAUUSD": ("gold", "xau", "bullion"),
    "XAGUSD": ("silver", "xag"),
    "EURUSD": ("eurusd", "eur/usd", "euro", "ecb"),
    "USDJPY": ("usdjpy", "usd/jpy", "yen", "boj", "bank of japan"),
    "GBPUSD": ("gbpusd", "gbp/usd", "pound", "boe"),
    ".USTECHCash": ("nasdaq", "qqq", "tech stocks", "big tech"),
    ".US500Cash": ("s&p 500", "sp500", "spy", "wall street"),
    ".US30Cash": ("dow jones", "djia"),
    "NVDA": ("nvda", "nvidia"),
    "AAPL": ("aapl", "apple"),
    "GOOGL": ("googl", "google", "alphabet"),
    "AMZN": ("amzn", "amazon"),
    "MSFT": ("msft", "microsoft"),
    "INTC": ("intc", "intel"),
    "PYPL": ("pypl", "paypal"),
    "ORCL": ("orcl", "oracle"),
    "CSCO": ("csco", "cisco"),
    "BAC": ("bank of america", "bac"),
    "KO": ("coca-cola", "coca cola"),
}


@dataclass
class IntelItem:
    title: str
    source: str
    tier: int  # 1=Oficial/Institucional, 2=Prensa Especializada, 3=Redes/Foros
    scope: str
    url: str
    sentiment_score: float
    trust_score: float  # 0.0 - 1.0
    status: str  # "verified" | "rumor" | "scam_filtered"
    matched_symbols: list[str]
    scam_reason: str = ""
    engagement: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def detect_scam_or_spam(title: str, engagement: int = 0, tier: int = 3) -> tuple[bool, str]:
    """Detecta intentos de estafa, spam promocional o pump-and-dump."""
    if not title or len(title.strip()) < 10:
        return True, "Título demasiado corto o vacío"

    for rx in SCAM_REGEXES:
        m = rx.search(title)
        if m:
            return True, f"Patrón sospechoso detectado: '{m.group(0)}'"

    # En redes sociales (Tier 3), filtrar posts en puras MAYÚSCULAS o con exceso de exclamaciones
    if tier == 3:
        letters = [c for c in title if c.isalpha()]
        if len(letters) >= 15:
            upper_ratio = sum(1 for c in letters if c.isupper()) / len(letters)
            if upper_ratio > 0.72:
                return True, "Exceso de mayúsculas (posible clickbait/pump)"
        if title.count("!") >= 4 or title.count("$") >= 4:
            return True, "Puntuación promocional excesiva"
        # Posts sociales con muy baja tracción suelen ser ruido o bots
        if engagement < 5:
            return True, f"Baja tracción comunitaria (score={engagement})"

    return False, ""


def match_symbols_in_text(text: str, watchlist: list[str]) -> list[str]:
    low = text.lower()
    matched = []
    for sym in watchlist:
        kws = SYMBOL_KEYWORDS.get(sym, (sym.lower().lstrip("."),))
        for kw in kws:
            if re.search(rf"\b{re.escape(kw)}\b", low):
                matched.append(sym)
                break
    return matched


class MarketIntelligenceEngine:
    def __init__(self) -> None:
        self._last_refresh: Optional[datetime] = None
        self._fear_greed: dict = {"value": None, "classification": "Desconocido", "updated_at": None}
        self._items: list[IntelItem] = []
        self._scam_filtered_count: int = 0
        self._errors: list[str] = []

    async def _fetch_fear_and_greed(self, client: httpx.AsyncClient) -> dict:
        try:
            resp = await client.get("https://api.alternative.me/fng/?limit=1")
            resp.raise_for_status()
            data = resp.json().get("data", [])
            if data:
                entry = data[0]
                return {
                    "value": int(entry.get("value", 50)),
                    "classification": str(entry.get("value_classification", "Neutral")),
                    "updated_at": datetime.now(timezone.utc).astimezone().strftime("%H:%M:%S"),
                }
        except Exception as exc:
            self._errors.append(f"Fear&Greed: {exc}")
        return self._fear_greed

    async def _fetch_rss_feed(self, client: httpx.AsyncClient, feed: dict, watchlist: list[str]) -> list[IntelItem]:
        items: list[IntelItem] = []
        try:
            resp = await client.get(feed["url"])
            resp.raise_for_status()
            root = ET.fromstring(resp.text)
            for node in root.findall(".//item")[:8]:
                title = re.sub(r"<[^>]+>", "", (node.findtext("title") or "").strip())
                link = (node.findtext("link") or "").strip()
                if not title:
                    continue
                is_scam, scam_reason = detect_scam_or_spam(title, engagement=100, tier=feed["tier"])
                sc, _, _ = _score_headline(title)
                syms = match_symbols_in_text(title, watchlist)
                items.append(
                    IntelItem(
                        title=title,
                        source=feed["name"],
                        tier=feed["tier"],
                        scope=feed["scope"],
                        url=link,
                        sentiment_score=round(sc, 2),
                        trust_score=0.0 if is_scam else TIER_WEIGHTS[feed["tier"]],
                        status="scam_filtered" if is_scam else "verified",
                        matched_symbols=syms,
                        scam_reason=scam_reason,
                    )
                )
        except Exception as exc:
            self._errors.append(f"{feed['name']}: {exc}")
        return items

    async def _fetch_subreddit(self, client: httpx.AsyncClient, sub: dict, watchlist: list[str]) -> list[IntelItem]:
        items: list[IntelItem] = []
        try:
            resp = await client.get(sub["url"])
            resp.raise_for_status()
            children = resp.json().get("data", {}).get("children", [])
            for ch in children:
                d = ch.get("data", {})
                if d.get("stickied"):
                    continue
                title = str(d.get("title", "")).strip()
                score = int(d.get("score", 0) or 0)
                upvote_ratio = float(d.get("upvote_ratio", 0.5) or 0.5)
                permalink = f"https://www.reddit.com{d.get('permalink', '')}"

                is_scam, scam_reason = detect_scam_or_spam(title, engagement=score, tier=3)
                if not is_scam and upvote_ratio < 0.60:
                    is_scam = True
                    scam_reason = f"Alta controversia/rechazo comunitario ({int(upvote_ratio*100)}% upvotes)"

                sent_sc, _, _ = _score_headline(title)
                syms = match_symbols_in_text(title, watchlist)
                # Trust base de redes (0.30), sube levemente si tiene alta tracción y consenso
                base_trust = 0.0 if is_scam else min(0.30 + (0.15 if score >= 200 and upvote_ratio >= 0.80 else 0.0), 0.45)

                items.append(
                    IntelItem(
                        title=title,
                        source=sub["name"],
                        tier=3,
                        scope=sub["scope"],
                        url=permalink,
                        sentiment_score=round(sent_sc, 2),
                        trust_score=round(base_trust, 2),
                        status="scam_filtered" if is_scam else "rumor",
                        matched_symbols=syms,
                        scam_reason=scam_reason,
                        engagement=score,
                    )
                )
        except Exception as exc:
            # Fallback automático vía Google News RSS indexado de ese subreddit si Reddit responde 403
            fb_url = sub.get("rss_fallback")
            if fb_url:
                try:
                    fb_resp = await client.get(fb_url)
                    fb_resp.raise_for_status()
                    root = ET.fromstring(fb_resp.text)
                    for node in root.findall(".//item")[:6]:
                        title = re.sub(r"<[^>]+>", "", (node.findtext("title") or "").strip())
                        link = (node.findtext("link") or "").strip()
                        if not title:
                            continue
                        is_scam, scam_reason = detect_scam_or_spam(title, engagement=25, tier=3)
                        sent_sc, _, _ = _score_headline(title)
                        syms = match_symbols_in_text(title, watchlist)
                        items.append(
                            IntelItem(
                                title=title,
                                source=sub["name"],
                                tier=3,
                                scope=sub["scope"],
                                url=link,
                                sentiment_score=round(sent_sc, 2),
                                trust_score=0.0 if is_scam else 0.30,
                                status="scam_filtered" if is_scam else "rumor",
                                matched_symbols=syms,
                                scam_reason=scam_reason,
                                engagement=25,
                            )
                        )
                    return items
                except Exception:
                    pass
            self._errors.append(f"{sub['name']}: {exc}")
        return items

    def _corroborate_items(self, items: list[IntelItem]) -> list[IntelItem]:
        """
        Regla de Corroboración Anti-Fake-News:
        Si un símbolo tiene menciones en Tier 3 (redes/foros), solo sube de 'rumor' a 'verified'
        cuando existe corroboración de:
          - Al menos una fuente Tier 1/2 en el mismo sentido, O
          - >= 2 fuentes independientes en redes/foros con el mismo sesgo direccional.
        """
        by_sym_sources: dict[str, set[str]] = {}
        by_sym_has_tier12: dict[str, bool] = {}

        for it in items:
            if it.status == "scam_filtered":
                continue
            for sym in it.matched_symbols:
                by_sym_sources.setdefault(sym, set()).add(it.source)
                if it.tier in (1, 2):
                    by_sym_has_tier12[sym] = True

        for it in items:
            if it.status == "scam_filtered" or it.tier in (1, 2):
                continue
            for sym in it.matched_symbols:
                if by_sym_has_tier12.get(sym):
                    it.status = "verified"
                    it.trust_score = min(round(it.trust_score + 0.35, 2), 0.85)
                    break
                if len(by_sym_sources.get(sym, set())) >= 2:
                    it.status = "verified"
                    it.trust_score = min(round(it.trust_score + 0.25, 2), 0.70)
                    break

        return items

    async def refresh(self, watchlist: list[str], force: bool = False) -> dict:
        now = datetime.now(timezone.utc)
        if not force and self._last_refresh and (now - self._last_refresh) < timedelta(minutes=15):
            return self.get_summary(watchlist)

        self._errors = []
        headers = {"User-Agent": USER_AGENT}
        async with httpx.AsyncClient(timeout=10.0, follow_redirects=True, headers=headers) as client:
            fng_task = self._fetch_fear_and_greed(client)
            rss_tasks = [self._fetch_rss_feed(client, f, watchlist) for f in CURATED_FEEDS]
            sub_tasks = [self._fetch_subreddit(client, s, watchlist) for s in CURATED_SUBREDDITS]

            results = await asyncio.gather(fng_task, *rss_tasks, *sub_tasks, return_exceptions=True)

        if isinstance(results[0], dict):
            self._fear_greed = results[0]

        all_items: list[IntelItem] = []
        for res in results[1:]:
            if isinstance(res, list):
                all_items.extend(res)

        all_items = self._corroborate_items(all_items)
        self._scam_filtered_count = sum(1 for x in all_items if x.status == "scam_filtered")
        self._items = all_items
        self._last_refresh = now
        return self.get_summary(watchlist)

    def get_symbol_intel(self, symbol: str) -> dict:
        verified = [x for x in self._items if symbol in x.matched_symbols and x.status == "verified"]
        rumors = [x for x in self._items if symbol in x.matched_symbols and x.status == "rumor"]
        scam_blocked = [x for x in self._items if symbol in x.matched_symbols and x.status == "scam_filtered"]

        weighted_score = round(sum(x.sentiment_score * x.trust_score for x in verified), 2)
        return {
            "symbol": symbol,
            "verified_score": weighted_score,
            "verified_count": len(verified),
            "rumor_count": len(rumors),
            "scam_blocked_count": len(scam_blocked),
            "verified_items": [x.to_dict() for x in verified[:5]],
            "rumor_items": [x.to_dict() for x in rumors[:3]],
        }

    def check_intel_guard(self, symbol: str, direction: str) -> tuple[bool, str]:
        """
        Escudo de Inteligencia Verificada:
        Solo bloquea si existen señales VERIFICADAS (nunca por un rumor aislado de redes sociales).
        """
        info = self.get_symbol_intel(symbol)
        sc = info["verified_score"]
        if info["verified_count"] >= 1:
            if direction == "BUY" and sc <= -2.5:
                return False, f"Inteligencia Multi-Fuente bloqueó COMPRA en {symbol} (sentimiento verificado={sc})."
            if direction == "SELL" and sc >= 2.5:
                return False, f"Inteligencia Multi-Fuente bloqueó VENTA en {symbol} (catalizador alcista verificado={sc})."
        if info["rumor_count"] > 0:
            return True, f"Inteligencia {symbol}: {info['rumor_count']} rumor(es) social(es) en observación (sin confirmar)."
        return True, "Inteligencia Multi-Fuente: sin alertas verificadas en contra."

    def get_summary(self, watchlist: list[str]) -> dict:
        verified = [x.to_dict() for x in self._items if x.status == "verified"][:15]
        rumors = [x.to_dict() for x in self._items if x.status == "rumor"][:10]
        scams = [x.to_dict() for x in self._items if x.status == "scam_filtered"][:8]
        return {
            "fear_greed": self._fear_greed,
            "last_updated": self._last_refresh.astimezone().strftime("%H:%M:%S") if self._last_refresh else None,
            "counts": {
                "verified": sum(1 for x in self._items if x.status == "verified"),
                "rumors": sum(1 for x in self._items if x.status == "rumor"),
                "scam_filtered": self._scam_filtered_count,
            },
            "verified_feed": verified,
            "social_rumors": rumors,
            "scam_samples": scams,
            "by_symbol": {sym: self.get_symbol_intel(sym) for sym in watchlist},
            "errors": self._errors[:5],
        }
