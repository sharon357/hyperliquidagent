"""Record Hyperliquid's live order book and trades to disk, for research on order-book signals.

Public market data only: no key, no orders. Each message becomes one JSON line in a gzip file
per UTC hour (``<out>/<YYYYMMDD>/<HH>.jsonl.gz``). Three feeds per coin:

    bbo    best bid and ask, sent on every block in which either changes (about every 70 ms):
           {"t": ms, "ch": "bbo", "c": "BTC", "b": [px, sz, n], "a": [px, sz, n]}
    l2     depth, 20 levels per side: a snapshot on subscribe, then diffs about every 0.5 s.
           {"ch": "l2s", "c": .., "b": [[px, sz, n], ..], "a": [..]}   snapshot, best first
           {"ch": "l2d", "c": .., "l": [[[px, sz], ..], [[px, sz], ..]], "r": [[i, ..], [i, ..]]}
           a diff: first remove the levels at indexes ``r`` (positions in the previous bid / ask
           list), then add or replace the levels in ``l`` by price (size 0 means removed).
    trade  {"t": ms, "ch": "trade", "c": "BTC", "s": "B", "px": .., "sz": .., "id": ..}
           side "B" means the aggressor bought.
    gap    {"ch": "gap", "why": ..} marks a reconnect: the book before and after it is not continuous.

``t`` is the exchange's timestamp in ms; ``rt`` is our receive time, kept to measure delay (the two
clocks can differ by seconds, so use ``t`` for research). The slower ``l2Book`` feed (a snapshot
every few seconds) is not used.
"""

from __future__ import annotations

import base64
import gzip
import json
import threading
import time
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

WS_URL = "wss://api.hyperliquid.xyz/ws"


def _lvl(rows, levels: int) -> list:
    return [[float(r["px"]), float(r["sz"]), int(r.get("n", 0))] for r in (rows or [])[:levels]]


def _diff(d: dict, rt: int) -> dict:
    side = lambda rows: [[float(x["p"]), float(x["s"])] for x in rows]
    return {"t": int(d.get("t", rt)), "rt": rt, "ch": "l2d", "c": d.get("c"), "l": [side(x) for x in d.get("l", [[], []])], "r": d.get("r", [[], []])}


def compact(msg: dict, levels: int = 20, recv_ms: int | None = None) -> list[dict]:
    """Turn one websocket message into zero or more compact records."""
    ch, data = msg.get("channel"), msg.get("data")
    rt = recv_ms if recv_ms is not None else int(time.time() * 1000)
    if ch == "bbo" and isinstance(data, dict):
        bid, ask = (data.get("bbo") or [None, None])[:2]
        one = lambda x: [float(x["px"]), float(x["sz"]), int(x.get("n", 0))] if x else None
        return [{"t": int(data.get("time", rt)), "rt": rt, "ch": "bbo", "c": data.get("coin"), "b": one(bid), "a": one(ask)}]
    if ch == "l2" and isinstance(data, dict):
        if "s" in data:
            book = data["s"]
            bids, asks = (book.get("levels") or [[], []])[:2]
            return [{"t": int(book.get("time", rt)), "rt": rt, "ch": "l2s", "c": book.get("coin"), "b": _lvl(bids, levels), "a": _lvl(asks, levels)}]
        if "u" in data:
            return [_diff(data["u"], rt)]
        if "c" in data:  # base64, raw DEFLATE, then the same JSON as "u"
            raw = zlib.decompress(base64.b64decode(data["c"]), wbits=-15)
            return [_diff(json.loads(raw.decode("utf-8")), rt)]
        return []
    if ch == "l2Book" and isinstance(data, dict):
        bids, asks = (data.get("levels") or [[], []])[:2]
        return [{"t": int(data.get("time", rt)), "rt": rt, "ch": "book", "c": data.get("coin"), "b": _lvl(bids, levels), "a": _lvl(asks, levels)}]
    if ch == "trades" and isinstance(data, list):
        # Who traded (wallet addresses) and the transaction hash are left out: not needed, and not ours to keep.
        return [
            {"t": int(x["time"]), "rt": rt, "ch": "trade", "c": x["coin"], "s": x["side"], "px": float(x["px"]), "sz": float(x["sz"]), "id": x.get("tid")}
            for x in data
        ]
    return []


class HourlyWriter:
    """Appends records to one gzip file per UTC hour, flushing every few seconds."""

    def __init__(self, out_dir: Path, flush_seconds: float = 5.0):
        self.out = Path(out_dir)
        self.flush_seconds = flush_seconds
        self._key = None
        self._fh = None
        self._last_flush = 0.0
        self.count = 0

    def _file_for(self, ms: int):
        d = datetime.fromtimestamp(ms / 1000, timezone.utc)
        key = (d.strftime("%Y%m%d"), d.strftime("%H"))
        if key != self._key:
            self.close()
            folder = self.out / key[0]
            folder.mkdir(parents=True, exist_ok=True)
            # Appending to a gzip file adds a new member; readers handle that transparently.
            self._fh = gzip.open(folder / f"{key[1]}.jsonl.gz", "at", encoding="utf-8")
            self._key = key
        return self._fh

    def write(self, rec: dict) -> None:
        fh = self._file_for(rec.get("rt") or rec["t"])
        fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
        self.count += 1
        now = time.time()
        if now - self._last_flush >= self.flush_seconds:
            fh.flush()
            self._last_flush = now

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None
            self._key = None


def subscriptions(coins: list[str]) -> list[dict]:
    subs = []
    for c in coins:
        subs.append({"method": "subscribe", "subscription": {"type": "bbo", "coin": c}})
        subs.append({"method": "subscribe", "subscription": {"type": "l2", "c": c}})
        subs.append({"method": "subscribe", "subscription": {"type": "trades", "coin": c}})
    return subs


def record(coins: list[str], out_dir: Path, levels: int = 20, url: str = WS_URL, log: Callable[[str], None] = print, stop: threading.Event | None = None) -> None:
    """Stream and save until `stop` is set, reconnecting with backoff whenever the connection drops."""
    import websocket  # websocket-client, installed with hyperliquid-python-sdk

    stop = stop or threading.Event()
    writer = HourlyWriter(out_dir)
    backoff, started = 1.0, time.time()
    last_report = time.time()
    try:
        while not stop.is_set():
            ws = None
            try:
                ws = websocket.create_connection(url, timeout=30)
                for s in subscriptions(coins):
                    ws.send(json.dumps(s))
                log(f"connected, recording {len(coins)} coins: {', '.join(coins)}")
                backoff = 1.0
                last_ping = time.time()
                ws.settimeout(10)
                while not stop.is_set():
                    if time.time() - last_ping > 30:  # the server drops connections idle for a minute
                        ws.send(json.dumps({"method": "ping"}))
                        last_ping = time.time()
                    try:
                        raw = ws.recv()
                    except websocket.WebSocketTimeoutException:
                        continue
                    if not raw:
                        raise ConnectionError("empty frame")
                    for rec in compact(json.loads(raw), levels):
                        writer.write(rec)
                    if time.time() - last_report > 600:
                        log(f"{writer.count:,} records in {(time.time() - started) / 3600:.1f}h")
                        last_report = time.time()
            except Exception as e:
                if stop.is_set():
                    break
                now = int(time.time() * 1000)
                writer.write({"t": now, "rt": now, "ch": "gap", "why": f"{type(e).__name__}: {e}"[:200]})
                log(f"connection lost ({type(e).__name__}: {e}); retrying in {backoff:.0f}s")
                stop.wait(backoff)
                backoff = min(backoff * 2, 60.0)
            finally:
                if ws is not None:
                    try:
                        ws.close()
                    except Exception:
                        pass
    finally:
        writer.close()


def read_records(paths) -> "iter[dict]":
    """Iterate the records in one or more recorded files, in file order."""
    for p in sorted(Path(x) for x in paths):
        with gzip.open(p, "rt", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError:
                        continue  # a line cut short by a crash
