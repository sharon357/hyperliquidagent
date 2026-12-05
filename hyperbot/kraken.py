"""Kraken public market data for BTC/USD: a read-only reference price next to Hyperliquid.

Hyperliquid stays the venue we trade on and the source of every execution price. Kraken is only a second
opinion on where spot is, and the other leg of the Coinbase-Kraken premium. There is no key, no account
access and no order code in this module.

Two reads, so each can be checked on its own:
- REST `Ticker` (bid, ask, last) and `Trades` (the time of the latest trade).
- WebSocket v2 `ticker` for BTC/USD, with Kraken's `heartbeat` channel as the connection-health signal.
A live socket is not taken as proof of fresh data: the age of the last ticker's own timestamp is tracked
separately from the age of the last heartbeat.
"""

from __future__ import annotations

import json
import threading
import time
from datetime import datetime
from typing import Callable

from . import datalog
from .data import _request

REST_URL = "https://api.kraken.com/0/public"
WS_URL = "wss://ws.kraken.com/v2"
REST_PAIR = "XBTUSD"  # Kraken's REST name for BTC/USD
WS_SYMBOL = "BTC/USD"

QUOTE_STALE_S = 120.0  # a BTC/USD ticker older than this is not a current price
HEARTBEAT_STALE_S = 15.0  # Kraken sends a heartbeat about once a second when subscribed


def _iso_to_epoch(text: str) -> float:
    return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()


def parse_rest_ticker(payload: dict) -> dict:
    """bid, ask, last from a `Ticker` response. Raises ValueError when the structure or the numbers are not usable."""
    if payload.get("error"):
        raise ValueError(f"Kraken error: {payload['error']}")
    result = payload.get("result") or {}
    if not result:
        raise ValueError("no result in Ticker response")
    row = next(iter(result.values()))
    try:
        bid, ask, last = float(row["b"][0]), float(row["a"][0]), float(row["c"][0])
    except (KeyError, IndexError, TypeError, ValueError) as e:
        raise ValueError(f"unexpected Ticker structure: {e}") from e
    if not (bid > 0 and ask > 0 and last > 0 and ask >= bid):
        raise ValueError(f"invalid prices bid={bid} ask={ask} last={last}")
    return {"bid": bid, "ask": ask, "last": last}


def parse_rest_last_trade(payload: dict) -> float:
    """Epoch seconds of the newest trade in a `Trades?count=1` response."""
    if payload.get("error"):
        raise ValueError(f"Kraken error: {payload['error']}")
    rows = next((v for k, v in (payload.get("result") or {}).items() if k != "last"), None)
    if not rows:
        raise ValueError("no trades in Trades response")
    return float(rows[-1][2])


def fetch_rest(now: Callable[[], float] = time.time) -> dict:
    """One REST read. Returns the quote, or raises after logging the failure."""
    try:
        t = _request("GET", f"{REST_URL}/Ticker", params={"pair": REST_PAIR}, retries=2, timeout=10).json()
        q = parse_rest_ticker(t)
        trade_t = parse_rest_last_trade(
            _request("GET", f"{REST_URL}/Trades", params={"pair": REST_PAIR, "count": 1}, retries=2, timeout=10).json()
        )
    except Exception as e:
        datalog.data_error("kraken", "ticker_rest", e)
        raise
    fetched = now()
    quote = {
        "source": "kraken", "symbol": WS_SYMBOL, "transport": "rest", **q, "mid": (q["bid"] + q["ask"]) / 2,
        "quote_time": fetched,  # the REST ticker carries no time of its own: this is when we received it
        "last_trade_time": trade_t, "fetched_at": fetched,
    }
    age = fetched - trade_t
    datalog.data_ok("kraken", "ticker_rest", fetched_at=fetched, symbol=WS_SYMBOL, bid=q["bid"], ask=q["ask"], last=q["last"],
                    after={"last_trade_age": f"{int(age)}s"})
    if age > QUOTE_STALE_S:
        datalog.data_stale("kraken", "last_trade_rest", age)
    return quote


class KrakenFeed:
    """BTC/USD ticker over WebSocket v2, with its health tracked. `start()` runs it on a daemon thread."""

    def __init__(self, stop: threading.Event | None = None, log: Callable[[str], None] = lambda m: None):
        self.stop = stop or threading.Event()
        self.log = log
        self.lock = threading.Lock()
        self.connected = False
        self.reconnects = 0
        self.failures = 0
        self.last_error = ""
        self.last_message_at = 0.0
        self.last_heartbeat_at = 0.0
        self.last_ticker: dict | None = None  # parsed ticker, with quote_time from Kraken's own timestamp
        self.last_ticker_at = 0.0  # when we received it

    # ---- the stream loop reports through these two hooks (recorder._stream: writer.write and log)
    def write(self, rec: dict) -> None:
        if rec.get("ch") == "gap":
            with self.lock:
                self.connected = False
                self.failures += 1
                self.last_error = str(rec.get("why", ""))[:120]
            datalog.data_error("kraken", "ticker_ws", f"connection lost: {self.last_error}")

    def note_log(self, msg: str) -> None:
        if msg.endswith(": connected"):
            with self.lock:
                if self.failures:
                    self.reconnects += 1
                self.connected = True
            datalog.sink(f"[DATA_OK] source=kraken type=ws_connected symbol={WS_SYMBOL} fetched_at={datalog.utc_iso()} reconnects={self.reconnects}")

    def handle(self, msg: dict, now: float | None = None) -> list:
        now = time.time() if now is None else now
        ch = msg.get("channel")
        with self.lock:
            self.last_message_at = now
            if ch == "heartbeat":
                self.last_heartbeat_at = now
            elif ch == "ticker" and msg.get("type") in ("snapshot", "update"):
                for d in msg.get("data") or []:
                    try:
                        bid, ask, last = float(d["bid"]), float(d["ask"]), float(d["last"])
                        if d.get("symbol") != WS_SYMBOL or not (bid > 0 and ask >= bid and last > 0):
                            continue
                        self.last_ticker = {
                            "source": "kraken", "symbol": WS_SYMBOL, "transport": "websocket", "bid": bid, "ask": ask, "last": last,
                            "mid": (bid + ask) / 2, "quote_time": _iso_to_epoch(d["timestamp"]), "fetched_at": now,
                        }
                        self.last_ticker_at = now
                    except (KeyError, TypeError, ValueError):
                        continue
        return []

    def start(self) -> "KrakenFeed":
        from .recorder import _stream  # the same reconnect-with-backoff loop the Hyperliquid feeds use

        opening = [{"method": "subscribe", "params": {"channel": "ticker", "symbol": [WS_SYMBOL]}}]
        threading.Thread(
            target=_stream, args=("watch-kraken", WS_URL, opening, self.handle, self, self.note_log, self.stop, {"method": "ping"}),
            daemon=True, name="watch-kraken",
        ).start()
        return self

    def health(self, now: float | None = None) -> dict:
        now = time.time() if now is None else now
        with self.lock:
            t, hb = self.last_ticker, self.last_heartbeat_at
            return {
                "connected": self.connected,
                "reconnects": self.reconnects,
                "connection_failures": self.failures,
                "last_error": self.last_error or None,
                "heartbeat_age_s": round(now - hb, 1) if hb else None,
                "heartbeat_stale": bool(self.connected and (not hb or now - hb > HEARTBEAT_STALE_S)),
                "ticker_age_s": round(now - t["quote_time"], 1) if t else None,  # age of Kraken's own market timestamp
                "ticker_received_age_s": round(now - self.last_ticker_at, 1) if t else None,
                "ticker_stale": not t or now - t["quote_time"] > QUOTE_STALE_S,
            }

    def fresh_quote(self, now: float | None = None) -> dict | None:
        """The latest ticker if it is current, else None. A socket that is up but silent returns None."""
        now = time.time() if now is None else now
        with self.lock:
            t = self.last_ticker
        return t if t and now - t["quote_time"] <= QUOTE_STALE_S else None

    def report(self, now: float | None = None) -> dict:
        """Log the WebSocket's state as DATA_OK / DATA_STALE / DATA_ERROR and return `health`."""
        now = time.time() if now is None else now
        h = self.health(now)
        if not h["connected"]:
            datalog.data_error("kraken", "ticker_ws", f"not connected (failures={h['connection_failures']}, reconnects={h['reconnects']})")
        elif h["heartbeat_stale"]:
            datalog.data_stale("kraken", "ws_heartbeat", h["heartbeat_age_s"] if h["heartbeat_age_s"] is not None else now - self.last_message_at)
        if h["connected"] and h["ticker_stale"]:
            datalog.data_stale("kraken", "ticker_ws", h["ticker_age_s"] if h["ticker_age_s"] is not None else 0)
        elif h["connected"] and self.last_ticker:
            t = self.last_ticker
            datalog.data_ok("kraken", "ticker_ws", fetched_at=self.last_ticker_at, symbol=WS_SYMBOL, bid=t["bid"], ask=t["ask"], last=t["last"],
                            after={"age": f"{int(h['ticker_age_s'])}s", "heartbeat_age": f"{h['heartbeat_age_s']}s"})
        return h
