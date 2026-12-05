"""Slow market context for the order-book watcher: polled every minute or quarter-hour, shown to the AI.

Chosen from a review of the evidence (papers, Kaiko / Glassnode / exchange research, practitioner work):
mostly risk and crowding context, not directional signals.

- Funding across venues: Hyperliquid's `predictedFundings` gives HL, Binance and Bybit funding for every
  coin in one call. A wide gap or an extreme level marks crowded positioning.
- Coinbase-Kraken premium (BTC/USD): Coinbase against Kraken, both USD quotes, in percent. A read on US spot / ETF
  demand. (It used Binance USDT as the reference until Binance began refusing this server with HTTP 451.)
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

from . import datalog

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


def coinbase_ticker(product: str = "BTC-USD", now=time.time) -> dict:
    """Coinbase Exchange ticker with the times needed to compare it with another venue; logs the outcome."""
    try:
        d = _get(f"https://api.exchange.coinbase.com/products/{product}/ticker")
        bid, ask, price = float(d["bid"]), float(d["ask"]), float(d["price"])
        if not (bid > 0 and ask >= bid and price > 0):
            raise ValueError(f"invalid prices bid={bid} ask={ask} price={price}")
        trade_t = datetime.fromisoformat(str(d["time"]).replace("Z", "+00:00")).timestamp()
    except Exception as e:
        datalog.data_error("coinbase", "ticker_rest", e)
        raise
    fetched = now()
    datalog.data_ok("coinbase", "ticker_rest", fetched_at=fetched, symbol=product, bid=bid, ask=ask, last=price,
                    after={"last_trade_age": f"{int(fetched - trade_t)}s"})
    return {"source": "coinbase", "symbol": product, "bid": bid, "ask": ask, "last": price, "mid": (bid + ask) / 2,
            "quote_time": fetched,  # the ticker is a live quote: this is when we received it
            "last_trade_time": trade_t, "fetched_at": fetched}


MAX_PREMIUM_SKEW_S = 30.0  # the two quotes must be from the same moment, or the gap is mostly time, not venue


def coinbase_kraken_premium_pct(coinbase_usd: float, kraken_usd: float) -> float:
    """((coinbase - kraken) / kraken) * 100, both BTC/USD."""
    return (coinbase_usd - kraken_usd) / kraken_usd * 100


def reference_snapshot(coinbase: dict | None, kraken: dict | None, hyperliquid_mid: float | None = None, now: float | None = None) -> dict:
    """BTC/USD reference prices side by side, the Coinbase-Kraken premium, and why a part is missing.

    The premium needs both quotes, both current, and received within MAX_PREMIUM_SKEW_S of each other;
    otherwise it is None and `premium_unavailable` says which condition failed. Hyperliquid's price is shown
    for comparison only: nothing here is an execution price.
    """
    from .kraken import QUOTE_STALE_S

    now = time.time() if now is None else now

    def view(q):
        if not q:
            return None
        row = {k: (round(q[k], 2) if isinstance(q[k], float) else q[k]) for k in ("bid", "ask", "last", "mid", "transport") if k in q}
        row["quote_age_s"] = round(now - q["quote_time"], 1)
        return row

    out: dict = {
        "symbol": "BTC/USD",
        "hyperliquid_mid": None if hyperliquid_mid is None else round(hyperliquid_mid, 2),
        "coinbase": view(coinbase),
        "kraken": view(kraken),
        "coinbase_kraken_premium_pct": None,
        "note": "Hyperliquid is the trading venue and the only execution price. Coinbase and Kraken are read-only references.",
    }
    why = None
    if not coinbase or not kraken:
        why = "missing " + " and ".join(n for n, q in (("coinbase", coinbase), ("kraken", kraken)) if not q)
    elif max(now - coinbase["quote_time"], now - kraken["quote_time"]) > QUOTE_STALE_S:
        why = "a quote is stale"
    elif abs(coinbase["quote_time"] - kraken["quote_time"]) > MAX_PREMIUM_SKEW_S:
        why = f"quotes are more than {int(MAX_PREMIUM_SKEW_S)}s apart"
    if why:
        out["premium_unavailable"] = why
    else:
        out["coinbase_kraken_premium_pct"] = round(coinbase_kraken_premium_pct(coinbase["mid"], kraken["mid"]), 4)
    return out


def binance_spot_mid(symbol: str) -> float:
    d = _get("https://api.binance.com/api/v3/ticker/bookTicker", {"symbol": symbol})
    return (float(d["bidPrice"]) + float(d["askPrice"])) / 2


DVOL_STALE_S = 600.0  # the index is published every minute: a newest point older than this is not current


def dvol(currency: str, now=time.time) -> tuple[float, float] | None:
    """(latest DVOL, change over about an hour) from Deribit's public volatility index.

    Every outcome is logged: DATA_OK only once a valid value has been parsed; an empty answer, an unusable value,
    a request failure or data older than DVOL_STALE_S is DATA_EMPTY, DATA_ERROR or DATA_STALE (and None is returned
    for the last, so a stale number is never shown as current).
    """
    src, kind = "deribit", "volatility_index"
    end = int(now() * 1000)
    try:
        d = _get("https://www.deribit.com/api/v2/public/get_volatility_index_data",
                 {"currency": currency, "start_timestamp": end - 3 * 3600 * 1000, "end_timestamp": end, "resolution": "60"})
        rows = (d.get("result") or {}).get("data") or []  # [time, open, high, low, close]
        if not rows:
            datalog.data_empty(src, kind)
            return None
        rows.sort(key=lambda r: r[0])
        last = float(rows[-1][4])
        if not last > 0:
            raise ValueError(f"invalid {currency} index value {rows[-1][4]!r}")
        old = next((float(r[4]) for r in rows if r[0] >= rows[-1][0] - 3600 * 1000), float(rows[0][4]))
    except Exception as e:
        datalog.data_error(src, kind, f"{currency}: {type(e).__name__}: {e}")
        return None
    fetched = now()
    age = fetched - rows[-1][0] / 1000
    if age > DVOL_STALE_S:
        datalog.data_stale(src, kind, age)
        return None
    datalog.data_ok(src, kind, fetched_at=fetched, after={"age": f"{int(age)}s", "currency": currency}, value=last)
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
