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
    gap    {"ch": "gap", "src": .., "why": ..} marks a reconnect: the book before and after it is not continuous.

Binance USDT-M futures for the same coins (free public streams, no key), prefixed bn_:
    bn_bbo    best bid/ask [px, sz], sampled to at most one per coin every 100 ms
    bn_d5     top 5 levels per side, every 100 ms
    bn_trade  aggregated trades, side "B" = aggressor bought
    bn_liq    liquidation orders, side "A" = a long was liquidated (forced sell)
    bn_mark   mark price, index price and funding rate, once a second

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
        self._lock = threading.Lock()  # several streams share one writer

    def _file_for(self, ms: int):
        d = datetime.fromtimestamp(ms / 1000, timezone.utc)
        key = (d.strftime("%Y%m%d"), d.strftime("%H"))
        if key != self._key:
            self._close()
            folder = self.out / key[0]
            folder.mkdir(parents=True, exist_ok=True)
            # Appending to a gzip file adds a new member; readers handle that transparently.
            self._fh = gzip.open(folder / f"{key[1]}.jsonl.gz", "at", encoding="utf-8")
            self._key = key
        return self._fh

    def write(self, rec: dict) -> None:
        line = json.dumps(rec, separators=(",", ":")) + "\n"
        with self._lock:
            fh = self._file_for(rec.get("rt") or rec["t"])
            fh.write(line)
            self.count += 1
            now = time.time()
            if now - self._last_flush >= self.flush_seconds:
                fh.flush()
                self._last_flush = now

    def close(self) -> None:
        with self._lock:
            self._close()

    def _close(self) -> None:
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


BINANCE_BOOK_URL = "wss://fstream.binance.com/public/stream?streams="  # book streams (Binance routing since March 2026)
BINANCE_MARKET_URL = "wss://fstream.binance.com/market/stream?streams="  # trades and liquidations moved here


def binance_symbol(coin: str) -> str:
    """Hyperliquid coin name to Binance USDT-M perpetual symbol (kPEPE is 1000PEPEUSDT there)."""
    if coin.startswith("k") and coin[1:].isupper():
        return "1000" + coin[1:] + "USDT"
    return coin.upper() + "USDT"


class BinanceCompactor:
    """Binance USDT-M futures stream messages to records named like the Hyperliquid ones, with a bn_ prefix.

    Best bid/ask changes hundreds of times a second on BTC; it is sampled to at most one record per
    coin every `bbo_ms` (the latest quote wins), which is plenty for a bot 150 ms or more away.
    """

    def __init__(self, coins: list[str], bbo_ms: int = 100):
        self.coin_of = {binance_symbol(c): c for c in coins}
        self.bbo_ms = bbo_ms
        self._last_bbo: dict[str, int] = {}

    def __call__(self, msg: dict, recv_ms: int | None = None) -> list[dict]:
        d = msg.get("data") or {}
        rt = recv_ms if recv_ms is not None else int(time.time() * 1000)
        e = d.get("e")
        if e == "forceOrder":
            o = d.get("o") or {}
            coin = self.coin_of.get(o.get("s"))
            if not coin:
                return []
            # side is the liquidation order's side: SELL means a long was liquidated
            return [{"t": int(o.get("T", d.get("E", rt))), "rt": rt, "ch": "bn_liq", "c": coin, "s": "A" if o.get("S") == "SELL" else "B",
                     "px": float(o.get("ap") or o.get("p") or 0), "sz": float(o.get("z") or o.get("q") or 0)}]
        coin = self.coin_of.get(d.get("s"))
        if not coin:
            return []
        if e == "bookTicker":
            t = int(d.get("T") or d.get("E") or rt)
            if t - self._last_bbo.get(coin, 0) < self.bbo_ms:
                return []
            self._last_bbo[coin] = t
            return [{"t": t, "rt": rt, "ch": "bn_bbo", "c": coin, "b": [float(d["b"]), float(d["B"])], "a": [float(d["a"]), float(d["A"])]}]
        if e == "depthUpdate":  # the partial-depth stream sends its top levels whole each time
            side = lambda rows: [[float(px), float(q)] for px, q in rows]
            return [{"t": int(d.get("T") or d.get("E") or rt), "rt": rt, "ch": "bn_d5", "c": coin, "b": side(d.get("b", [])), "a": side(d.get("a", []))}]
        if e == "markPriceUpdate":  # once a second: mark, index (spot basket) and the current funding rate
            return [{"t": int(d.get("E") or rt), "rt": rt, "ch": "bn_mark", "c": coin, "mark": float(d["p"]), "index": float(d["i"]), "funding": float(d.get("r") or 0)}]
        if e == "aggTrade":
            # m = the buyer is the maker, so the aggressor sold
            return [{"t": int(d["T"]), "rt": rt, "ch": "bn_trade", "c": coin, "s": "A" if d.get("m") else "B", "px": float(d["p"]), "sz": float(d["q"]), "id": d.get("a")}]
        return []


def _stream(name: str, url: str, opening: list, handle: Callable[[dict], list], writer: HourlyWriter, log, stop: threading.Event, ping: dict | None = None) -> None:
    """Keep one websocket open until `stop`, writing what `handle` makes of each message; reconnect with backoff."""
    import websocket  # websocket-client, installed with hyperliquid-python-sdk

    backoff = 1.0
    while not stop.is_set():
        ws = None
        try:
            ws = websocket.create_connection(url, timeout=30)
            for m in opening:
                ws.send(json.dumps(m))
            log(f"{name}: connected")
            backoff = 1.0
            last_ping = time.time()
            ws.settimeout(10)
            while not stop.is_set():
                if ping and time.time() - last_ping > 30:  # Hyperliquid drops connections idle for a minute
                    ws.send(json.dumps(ping))
                    last_ping = time.time()
                try:
                    raw = ws.recv()  # also answers the server's ping frames
                except websocket.WebSocketTimeoutException:
                    continue
                if not raw:
                    raise ConnectionError("empty frame")
                for rec in handle(json.loads(raw)):
                    writer.write(rec)
        except Exception as e:
            if stop.is_set():
                break
            now = int(time.time() * 1000)
            writer.write({"t": now, "rt": now, "ch": "gap", "src": name, "why": f"{type(e).__name__}: {e}"[:200]})
            log(f"{name}: connection lost ({type(e).__name__}: {e}); retrying in {backoff:.0f}s")
            stop.wait(backoff)
            backoff = min(backoff * 2, 60.0)
        finally:
            if ws is not None:
                try:
                    ws.close()
                except Exception:
                    pass


def record(coins: list[str], out_dir: Path, levels: int = 20, url: str = WS_URL, log: Callable[[str], None] = print,
           stop: threading.Event | None = None, binance: bool = True) -> None:
    """Stream and save Hyperliquid (and, unless turned off, Binance futures) until `stop` is set."""
    stop = stop or threading.Event()
    writer = HourlyWriter(out_dir)
    jobs = [("hyperliquid", url, subscriptions(coins), lambda m: compact(m, levels), {"method": "ping"})]
    if binance:
        bn = BinanceCompactor(coins)
        syms = [binance_symbol(c).lower() for c in coins]
        jobs.append(("binance-book", BINANCE_BOOK_URL + "/".join(f"{x}@bookTicker/{x}@depth5@100ms" for x in syms), [], bn, None))
        jobs.append(("binance-trades", BINANCE_MARKET_URL + "/".join(f"{x}@aggTrade/{x}@forceOrder/{x}@markPrice@1s" for x in syms), [], bn, None))
    threads = [threading.Thread(target=_stream, args=(n, u, o, h, writer, log, stop, p), daemon=True, name=n) for n, u, o, h, p in jobs]
    log(f"recording {len(coins)} coins ({', '.join(coins)}) from {', '.join(j[0] for j in jobs)}")
    for t in threads:
        t.start()
    started = last = time.time()
    try:
        while not stop.is_set() and any(t.is_alive() for t in threads):
            stop.wait(5)
            if time.time() - last > 600:
                log(f"{writer.count:,} records in {(time.time() - started) / 3600:.1f}h")
                last = time.time()
    except KeyboardInterrupt:
        stop.set()
    finally:
        stop.set()
        for t in threads:
            t.join(15)
        writer.close()


def _flat(rec: dict) -> dict:
    """One record as flat columns: best-price pairs split out, book levels kept as JSON text."""
    out = {k: v for k, v in rec.items() if k not in ("b", "a", "l", "r")}
    ch = rec.get("ch")
    if ch in ("bbo", "bn_bbo"):
        for side in ("b", "a"):
            lv = rec.get(side) or [None, None]
            out[f"{side}_px"], out[f"{side}_sz"] = (lv[0], lv[1]) if lv else (None, None)
    else:
        for k in ("b", "a", "l", "r"):
            if k in rec:
                out[k] = json.dumps(rec[k], separators=(",", ":"))
    return out


def export_parquet(src: Path, dst: Path, log: Callable[[str], None] = print) -> int:
    """Convert recorded hourly files into Parquet, one file per channel, coin and UTC day:
    ``<dst>/<channel>/coin=<coin>/date=<YYYYMMDD>/data.parquet``. The current hour's file is skipped
    (still being written). Returns the number of files written. Needs pyarrow."""
    import pandas as pd

    now_key = datetime.now(timezone.utc).strftime("%Y%m%d/%H")
    written = 0
    for day in sorted(p for p in Path(src).iterdir() if p.is_dir() and p.name.isdigit()):
        files = [f for f in sorted(day.glob("*.jsonl.gz")) if f"{day.name}/{f.name[:2]}" != now_key]
        if not files:
            continue
        groups: dict[tuple[str, str], list[dict]] = {}
        for rec in read_records(files):
            groups.setdefault((rec.get("ch", "?"), rec.get("c") or "_all"), []).append(_flat(rec))
        for (ch, coin), rows in groups.items():
            out = Path(dst) / ch / f"coin={coin}" / f"date={day.name}" / "data.parquet"
            out.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows).sort_values("t").to_parquet(out, index=False)
            written += 1
        log(f"{day.name}: {sum(len(r) for r in groups.values()):,} records -> {len(groups)} files")
    return written


def read_records(paths) -> "iter[dict]":
    """Iterate the records in one or more recorded files, in file order.

    A file cut short (the recorder killed mid-write) yields everything up to the damage and then stops.
    """
    for p in sorted(Path(x) for x in paths):
        try:
            with gzip.open(p, "rt", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if line:
                        try:
                            yield json.loads(line)
                        except json.JSONDecodeError:
                            continue  # a line cut short by a crash
        except (EOFError, OSError, zlib.error):
            continue  # truncated or damaged gzip: keep what was read
