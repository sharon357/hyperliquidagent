"""Slow market context for the order-book watcher: polled every minute or quarter-hour, shown to the AI.

Chosen from a review of the evidence (papers, Kaiko / Glassnode / exchange research, practitioner work):
mostly risk and crowding context, not directional signals.

- Funding across venues: Hyperliquid's `predictedFundings` gives HL, Binance and Bybit funding for every
  coin in one call. A wide gap or an extreme level marks crowded positioning.
- Coinbase premium (BTC, ETH): Coinbase spot USD against Binance USDT, in bp. A read on US spot / ETF demand.
- Deribit DVOL (BTC, ETH): 30-day implied volatility index, its level and its change over the last hour.
  A jump of several points in an hour is a risk-off flag.
- Binance long/short ratios (all accounts, top traders by position, taker buy/sell) as a 7-day percentile:
  crowding context, meaningful only at extremes.
- Session and funding-settlement clock.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone

import requests

HL_INFO = "https://api.hyperliquid.xyz/info"


def _get(url: str, params: dict | None = None, timeout: float = 10.0):
    r = requests.get(url, params=params, timeout=timeout)
    r.raise_for_status()
    return r.json()


def predicted_fundings() -> dict[str, dict[str, float]]:
    """{coin: {"hl": annual %, "binance": annual %, "bybit": annual %}} from Hyperliquid's predictedFundings."""
    r = requests.post(HL_INFO, json={"type": "predictedFundings"}, timeout=15)
    r.raise_for_status()
    out: dict[str, dict[str, float]] = {}
    for coin, venues in r.json():
        row = {}
        for venue, d in venues:
            if not d:
                continue
            rate, hours = float(d.get("fundingRate") or 0.0), float(d.get("fundingIntervalHours") or 1.0)
            name = {"HlPerp": "hl", "BinPerp": "binance", "BybitPerp": "bybit"}.get(venue, venue)
            row[name] = round(rate / max(hours, 1e-9) * 24 * 365 * 100, 1)  # annualised %
        out[coin] = row
    return out


def coinbase_premium_bp(coinbase_usd: float, binance_usdt: float, usdt_usd: float = 1.0) -> float:
    return (coinbase_usd / (binance_usdt * usdt_usd) - 1) * 1e4


def coinbase_mid(product: str) -> float:
    d = _get(f"https://api.exchange.coinbase.com/products/{product}/ticker")
    return (float(d["bid"]) + float(d["ask"])) / 2


def binance_spot_mid(symbol: str) -> float:
    d = _get("https://api.binance.com/api/v3/ticker/bookTicker", {"symbol": symbol})
    return (float(d["bidPrice"]) + float(d["askPrice"])) / 2


def dvol(currency: str) -> tuple[float, float] | None:
    """(latest DVOL, change over about an hour) from Deribit's public volatility index."""
    end = int(time.time() * 1000)
    d = _get("https://www.deribit.com/api/v2/public/get_volatility_index_data",
             {"currency": currency, "start_timestamp": end - 3 * 3600 * 1000, "end_timestamp": end, "resolution": "60"})
    rows = (d.get("result") or {}).get("data") or []  # [time, open, high, low, close]
    if not rows:
        return None
    rows.sort(key=lambda r: r[0])
    last = float(rows[-1][4])
    old = next((float(r[4]) for r in rows if r[0] >= rows[-1][0] - 3600 * 1000), float(rows[0][4]))
    return last, last - old


def percentile_of_last(values: list[float]) -> float | None:
    """Where the last value sits among all of them, 0-100."""
    if len(values) < 10:
        return None
    last = values[-1]
    return round(sum(v <= last for v in values) / len(values) * 100)


def binance_ratios(symbol: str) -> dict:
    """7-day percentiles (hourly data) of Binance's long/short ratios for one USDT-M symbol."""
    out = {}
    for key, path, field in (
        ("accounts_long_short", "globalLongShortAccountRatio", "longShortRatio"),
        ("top_traders_long_short", "topLongShortPositionRatio", "longShortRatio"),
        ("taker_buy_sell", "takerlongshortRatio", "buySellRatio"),
    ):
        try:
            rows = _get(f"https://fapi.binance.com/futures/data/{path}", {"symbol": symbol, "period": "1h", "limit": 168})
            vals = [float(r[field]) for r in rows if r.get(field) is not None]
            if vals:
                out[key] = {"now": round(vals[-1], 3), "pct_7d": percentile_of_last(vals)}
        except Exception:
            continue
    return out


def session(now: datetime | None = None) -> dict:
    """Trading session by UTC clock, and minutes to Binance's next 8-hourly funding settlement."""
    now = now or datetime.now(timezone.utc)
    h = now.hour + now.minute / 60
    if now.weekday() >= 5:
        name = "weekend"
    elif 13.5 <= h < 20:
        name = "US cash hours"
    elif 7 <= h < 13.5:
        name = "Europe"
    else:
        name = "Asia / overnight"
    nxt = (int(h // 8) + 1) * 8
    return {"session": name, "minutes_to_binance_funding": int(round((nxt - h) * 60))}
