"""Market sentiment from free public sources.

- Crypto Fear & Greed index (alternative.me)
- News headlines from RSS feeds, with a simple keyword score
- Positioning on Hyperliquid itself: funding, open interest, premium

Headlines are untrusted text from the internet. They are cleaned and truncated
here, and the agent is told to treat them as data, never as instructions.
"""

from __future__ import annotations

import re
import time
import xml.etree.ElementTree as ET
from datetime import datetime
from email.utils import parsedate_to_datetime

from . import datalog
from .data import HLData, _request

FEEDS = {
    "CoinDesk": "https://www.coindesk.com/arc/outboundfeeds/rss/",
    "Cointelegraph": "https://cointelegraph.com/rss",
    "Decrypt": "https://decrypt.co/feed",
}

BULLISH = {
    "surge", "surges", "rally", "rallies", "soar", "soars", "jump", "jumps", "gain", "gains", "bullish",
    "record", "high", "approval", "approved", "approves", "adoption", "inflow", "inflows", "buy", "buys",
    "upgrade", "breakout", "rebound", "rebounds", "recover", "recovers", "accumulate", "partnership", "launch",
    "launches", "rise", "rises", "boost", "boosts", "optimism", "etf",
}
BEARISH = {
    "crash", "crashes", "plunge", "plunges", "drop", "drops", "fall", "falls", "slump", "slumps", "bearish",
    "hack", "hacked", "exploit", "exploited", "lawsuit", "sues", "sue", "ban", "bans", "outflow", "outflows",
    "sell", "selloff", "sell-off", "liquidation", "liquidations", "liquidated", "fraud", "scam", "collapse",
    "bankruptcy", "bankrupt", "fear", "warning", "warns", "decline", "declines", "tumble", "tumbles", "dump",
    "dumps", "investigation", "probe", "delist", "delists", "losses", "loss", "rug",
}
COIN_NAMES = {
    "BTC": ("bitcoin", "btc"),
    "ETH": ("ethereum", "ether", "eth"),
    "SOL": ("solana", "sol"),
    "HYPE": ("hyperliquid", "hype"),
    "XRP": ("xrp", "ripple"),
    "DOGE": ("dogecoin", "doge"),
    "BNB": ("bnb", "binance"),
}


def clean_text(text: str, limit: int = 180) -> str:
    text = re.sub(r"<[^>]+>", " ", text or "")
    text = re.sub(r"[\x00-\x1f\x7f]", " ", text)
    return re.sub(r"\s+", " ", text).strip()[:limit]


def lexicon_score(title: str) -> int:
    """Crude keyword score: positive = bullish words, negative = bearish words."""
    words = re.findall(r"[a-z][a-z\-]+", title.lower())
    return sum(w in BULLISH for w in words) - sum(w in BEARISH for w in words)


FNG_STALE_S = 48 * 3600  # the index is published daily
FEED_STALE_S = 72 * 3600  # a feed whose newest article is older than this has probably stopped


def fear_greed() -> dict:
    """alternative.me Fear & Greed. The read is logged as exactly one of: DATA_OK (valid, fresh), DATA_STALE (valid but older
    than FNG_STALE_S), DATA_EMPTY (no values) or DATA_ERROR (invalid or incomplete: bad value, no classification, or a
    missing or malformed timestamp). A stale read is never also logged as OK."""
    src, kind = "alternative_me", "fear_greed_index"
    try:
        data = _request("GET", "https://api.alternative.me/fng/", params={"limit": 8}).json()["data"]
    except Exception as e:
        datalog.data_error(src, kind, e)
        raise
    if not data:
        datalog.data_empty(src, kind)
        raise ValueError("alternative.me returned no index values")
    try:
        values = [int(d["value"]) for d in data]
        label = str(data[0]["value_classification"]).strip()
        published = float(data[0]["timestamp"])
        if not (0 <= values[0] <= 100) or not label or published <= 0:
            raise ValueError(f"invalid index value {values[0]!r}, classification {label!r} or timestamp {published!r}")
    except Exception as e:
        datalog.data_error(src, kind, f"invalid response: {type(e).__name__}: {e}")
        raise ValueError(f"alternative.me response invalid: {e}") from e
    age = time.time() - published
    if age > FNG_STALE_S:
        datalog.data_stale(src, kind, age)
    else:
        datalog.data_ok(src, kind, value=values[0], classification=label, after={"age": f"{int(age)}s"})
    return {
        "value": values[0],
        "label": data[0]["value_classification"],
        "week_ago": values[-1],
        "change_7d": values[0] - values[-1],
        "history_newest_first": values,
        "scale": "0 = extreme fear, 100 = extreme greed",
    }


def parse_feed(source: str, content: bytes) -> list[dict]:
    """Articles (non-empty title) from RSS bytes, `published` empty when the date is missing or malformed.
    Raises ET.ParseError on invalid XML."""
    root = ET.fromstring(content)
    items = []
    for item in root.iter("item"):
        title = clean_text(item.findtext("title") or "")
        if not title:
            continue
        published = ""
        try:
            published = parsedate_to_datetime(item.findtext("pubDate") or "").isoformat(timespec="minutes")
        except (TypeError, ValueError):
            pass
        lower = title.lower()
        tagged = [c for c, names in COIN_NAMES.items() if any(re.search(rf"\b{n}\b", lower) for n in names)]
        items.append({"source": source, "published": published, "title": title, "coins": tagged, "keyword_score": lexicon_score(title)})
    return items


def _log_feed(key: str, items: list[dict]) -> None:
    """Exactly one verdict per read: DATA_EMPTY (no articles), DATA_ERROR (articles but none with a usable publication date),
    DATA_STALE (newest dated article older than FEED_STALE_S) or DATA_OK. Only dated articles are counted, and freshness is
    judged before anything is called a success. `fetched_at` is when we read the feed, not when it was published."""
    if not items:
        datalog.data_empty(key, "rss_articles")
        return
    dated = [x for x in items if x["published"]]
    if not dated:
        datalog.data_error(key, "rss_articles", f"incomplete: {len(items)} articles, none with a valid publication date")
        return
    age = time.time() - max(datetime.fromisoformat(x["published"]).timestamp() for x in dated)
    if age > FEED_STALE_S:
        datalog.data_stale(key, "rss_articles", age)
        return
    extra = {"newest_age": f"{int(age)}s"}
    if len(dated) < len(items):
        extra["undated_skipped"] = len(items) - len(dated)
    datalog.data_ok(key, "rss_articles", count=len(dated), after=extra)


def news(limit: int = 30, coins: list[str] | None = None) -> list[dict]:
    items = []
    for source, url in FEEDS.items():
        key = source.lower()
        try:
            content = _request("GET", url, retries=2, timeout=12).content
        except Exception as e:
            datalog.data_error(key, "rss_articles", e)
            continue  # one dead feed should not break the snapshot
        try:
            got = parse_feed(source, content)
        except Exception as e:
            datalog.data_error(key, "rss_articles", f"invalid XML: {type(e).__name__}: {e}")
            continue
        _log_feed(key, got)
        items += got
    items.sort(key=lambda x: x["published"], reverse=True)
    if coins:
        wanted = set(coins)
        # Coin-specific headlines first, then general market news.
        items.sort(key=lambda x: (not (wanted & set(x["coins"])),))
    return items[:limit]


def positioning(data: HLData, coins: list[str]) -> dict:
    ctxs = data.asset_contexts()
    out = {}
    for c in coins:
        ctx = ctxs.get(c)
        if not ctx:
            continue
        out[c] = {
            "funding_annual_pct": round(ctx["funding_annual_pct"], 2),
            "premium_pct": round(ctx["premium_pct"], 4),
            "open_interest_usd": round(ctx["open_interest_usd"]),
            "volume_24h_usd": round(ctx["volume_24h_usd"]),
            "change_24h_pct": round(ctx["change_24h_pct"], 2),
        }
    return out


def snapshot(coins: list[str], data: HLData | None = None, news_limit: int = 30) -> dict:
    """Everything in one dict, plus a rough composite score in [-1, 1]."""
    out: dict = {"errors": []}
    parts = []
    try:
        fg = fear_greed()
        out["fear_greed"] = fg
        parts.append((fg["value"] - 50) / 50)
    except Exception as e:
        out["errors"].append(f"fear_greed: {e}")
    try:
        headlines = news(news_limit, coins)
        out["headlines"] = headlines
        if headlines:
            scores = [max(-1, min(1, h["keyword_score"])) for h in headlines]
            out["news_keyword_score"] = round(sum(scores) / len(scores), 3)
            parts.append(out["news_keyword_score"])
    except Exception as e:
        out["errors"].append(f"news: {e}")
    try:
        pos = positioning(data or HLData(), coins)
        out["positioning"] = pos
        if pos:
            # Funding of +50 % APR or more counts as fully crowded long.
            avg = sum(max(-1, min(1, p["funding_annual_pct"] / 50)) for p in pos.values()) / len(pos)
            out["funding_crowding_score"] = round(avg, 3)
            parts.append(avg)
    except Exception as e:
        out["errors"].append(f"positioning: {e}")
    out["composite_score"] = round(sum(parts) / len(parts), 3) if parts else None
    out["note"] = (
        "composite_score is a rough average of the parts (-1 bearish/fearful, +1 bullish/greedy). "
        "Extremes are often contrarian: extreme greed and crowded funding tend to precede pullbacks."
    )
    return out


def search_news(query: str, limit: int = 12) -> list[dict]:
    """Search recent news across the web for a query (Google News). Untrusted text."""
    from urllib.parse import quote_plus

    url = f"https://news.google.com/rss/search?q={quote_plus(query[:120])}+when:7d&hl=en-US&gl=US&ceid=US:en"
    try:
        root = ET.fromstring(_request("GET", url, retries=2, timeout=15).content)
    except Exception as e:
        datalog.data_error("google_news", "rss_search_articles", e)
        raise
    items = []
    for item in root.iter("item"):
        title = clean_text(item.findtext("title") or "", 200)
        if not title:
            continue
        published = ""
        try:
            published = parsedate_to_datetime(item.findtext("pubDate") or "").isoformat(timespec="minutes")
        except (TypeError, ValueError):
            pass
        items.append(
            {
                "published": published,
                "source": clean_text(item.findtext("source") or "", 60),
                "title": title,
                "keyword_score": lexicon_score(title),
            }
        )
    items.sort(key=lambda x: x["published"], reverse=True)
    if items:
        datalog.data_ok("google_news", "rss_search_articles", count=len(items))
    else:
        datalog.data_empty("google_news", "rss_search_articles")
    return items[:limit]


def trending() -> list[dict]:
    """What retail is searching for right now (CoinGecko trending). A crowd-attention gauge."""
    src, kind = "coingecko", "trending_items"
    try:
        data = _request("GET", "https://api.coingecko.com/api/v3/search/trending", retries=2, timeout=15).json()
        raw = data.get("coins")
        if not isinstance(raw, list):
            raise ValueError("no `coins` list in the response")
    except Exception as e:
        datalog.data_error(src, kind, e)
        raise
    out = []
    try:
        for c in raw[:15]:
            if not isinstance(c, dict) or not isinstance(c.get("item"), dict):
                raise ValueError("malformed CoinGecko trending coin entry")
            item = c["item"]
            symbol = item.get("symbol")
            if not symbol:
                continue  # structurally valid but not a usable trending entry
            if not isinstance(symbol, str):
                raise ValueError("CoinGecko trending symbol is not text")
            details = item.get("data") or {}
            if not isinstance(details, dict):
                raise ValueError("CoinGecko trending item data is not an object")
            changes = details.get("price_change_percentage_24h") or {}
            if not isinstance(changes, dict):
                raise ValueError("CoinGecko 24h price-change data is not an object")
            change = changes.get("usd")
            name = item.get("name") or ""
            if not isinstance(name, str):
                raise ValueError("CoinGecko trending name is not text")
            out.append(
                {
                    "symbol": symbol.upper()[:12],
                    "name": clean_text(name, 40),
                    "market_cap_rank": item.get("market_cap_rank"),
                    "change_24h_pct": round(change, 1) if isinstance(change, (int, float)) else None,
                }
            )
    except Exception as e:
        datalog.data_error(src, kind, f"invalid response: {type(e).__name__}: {e}")
        raise
    if out:
        datalog.data_ok(src, kind, count=len(out))
    else:
        datalog.data_empty(src, kind)
    return out
