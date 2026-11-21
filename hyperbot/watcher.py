"""Order-book watcher: streams prices and trades, and wakes the AI manager when something is worth a decision.

It runs inside `hyperbot serve` next to the autopilot. Every second it looks at each open position:

- a fast move against it: the price moved more than `watch_min_move_pct` (and several times its usual
  size) the wrong way within `watch_window_s` seconds, on Binance or Hyperliquid, whichever moved more;
- a liquidation burst on Binance on that coin, in the direction that hurts the position.

Each event gets a value: roughly the money at stake (position size x the move) times the chance the
manager would change something. The manager is woken only when that value is at least
`watch_value_ratio` times what a review is expected to cost right now (DeepSeek's peak or off-peak
price, from the recent reviews' real cost). A daily budget caps what the watcher may spend, as a guard
against a bad data feed raising alarms all day. Everything it sees and decides goes into the journal.

The watcher never trades. It only decides whether to ask the manager, who sees the event and the
numbers in its review.
"""

from __future__ import annotations

import json
import threading
import time
from collections import defaultdict, deque
from typing import Callable

import requests

from .recorder import BINANCE_BOOK_URL, BINANCE_MARKET_URL, WS_URL, binance_symbol
from .risk import AICostLedger, utc_now

HISTORY_S = 900  # seconds of one-per-second prices kept per coin and venue
ACT_PROBABILITY = 0.5  # rough chance a fast adverse move changes the manager's decision


class PriceBook:
    """One price sample per second per (venue, coin), plus Binance liquidations, for the last 15 minutes."""

    def __init__(self):
        self.px: dict[tuple[str, str], deque] = defaultdict(lambda: deque(maxlen=HISTORY_S))
        self.liq: dict[str, deque] = defaultdict(lambda: deque(maxlen=2000))
        self.lock = threading.Lock()

    def quote(self, venue: str, coin: str, t_ms: int, mid: float) -> None:
        sec = int(t_ms // 1000)
        with self.lock:
            q = self.px[(venue, coin)]
            if q and q[-1][0] == sec:
                q[-1] = (sec, mid)  # latest quote in the same second wins
            elif not q or sec > q[-1][0]:
                q.append((sec, mid))

    def liquidation(self, coin: str, t_ms: int, side: str, notional: float) -> None:
        with self.lock:
            self.liq[coin].append((t_ms / 1000, side, notional))

    def move(self, venue: str, coin: str, window: float, now: float) -> float | None:
        """Return over the last `window` seconds, as a fraction, or None without enough data."""
        with self.lock:
            q = list(self.px.get((venue, coin), ()))
        if len(q) < 2 or now - q[-1][0] > 10:  # stale feed
            return None
        past = [m for s, m in q if s <= now - window]
        if not past:
            return None
        return q[-1][1] / past[-1] - 1

    def usual_move(self, venue: str, coin: str, window: float) -> float | None:
        """Typical absolute size of a `window`-second move over the stored history (median), or None."""
        with self.lock:
            q = list(self.px.get((venue, coin), ()))
        if len(q) < 3 * window:
            return None
        step = max(int(window), 1)
        moves = sorted(abs(q[i][1] / q[i - step][1] - 1) for i in range(step, len(q), step) if q[i][0] - q[i - step][0] <= 2 * window)
        return moves[len(moves) // 2] if moves else None

    def liquidated(self, coin: str, side: str, window: float, now: float) -> float:
        """USD liquidated on `side` ("A" = longs force-sold, "B" = shorts force-bought) in the last `window` seconds."""
        with self.lock:
            return sum(n for t, s, n in self.liq.get(coin, ()) if s == side and t >= now - window)


class MarketWatcher:
    def __init__(self, settings, pilot, wake: threading.Event | None = None, log: Callable[[str], None] = print, binance: bool = True):
        self.s = settings
        self.pilot = pilot
        self.wake = wake or threading.Event()
        self.log = log
        self.book = PriceBook()
        self.binance = binance
        self.ledger = AICostLedger(settings)
        self.stop = threading.Event()
        self.last_event: dict[tuple[str, str], float] = {}
        self.spent = {"day": "", "usd": 0.0}
        self.coins: list[str] = []
        self._positions: dict = {}
        self._positions_at = 0.0
        self.binance_ok: bool | None = None

    # ------------------------------------------------------------------ feeds
    def _on_hl(self, msg: dict) -> list:
        d = msg.get("data")
        if msg.get("channel") == "bbo" and isinstance(d, dict):
            bid, ask = (d.get("bbo") or [None, None])[:2]
            if bid and ask:
                self.book.quote("hl", d["coin"], int(d.get("time", time.time() * 1000)), (float(bid["px"]) + float(ask["px"])) / 2)
        return []

    def _on_bn(self, msg: dict) -> list:
        d = msg.get("data") or {}
        e = d.get("e")
        if e == "bookTicker":
            coin = self._bn_coin.get(d.get("s"))
            if coin:
                self.book.quote("bn", coin, int(d.get("T") or d.get("E") or time.time() * 1000), (float(d["b"]) + float(d["a"])) / 2)
        elif e == "forceOrder":
            o = d.get("o") or {}
            coin = self._bn_coin.get(o.get("s"))
            if coin:
                notional = float(o.get("ap") or o.get("p") or 0) * float(o.get("z") or o.get("q") or 0)
                self.book.liquidation(coin, int(o.get("T") or d.get("E") or time.time() * 1000), "A" if o.get("S") == "SELL" else "B", notional)
        return []

    def _binance_symbols(self, coins: list[str]) -> list[str]:
        """Binance symbols that exist for these coins; [] when Binance cannot be reached from here."""
        try:
            r = requests.get("https://fapi.binance.com/fapi/v1/exchangeInfo", timeout=15)
            r.raise_for_status()
            live = {x["symbol"] for x in r.json().get("symbols", []) if x.get("status") == "TRADING"}
            self.binance_ok = True
        except Exception as e:
            if self.binance_ok is not False:
                self.log(f"watcher: Binance unreachable from this server ({type(e).__name__}: {str(e)[:80]}); watching Hyperliquid only")
            self.binance_ok = False
            return []
        return [binance_symbol(c) for c in coins if binance_symbol(c) in live]

    def _watch_list(self) -> list[str]:
        coins = set(self.s.coins) | set(self.pilot.runner.state.get("applied", {}))
        try:
            from .auto import load_playbook

            coins |= {a["coin"] for a in (load_playbook(self.s) or {}).get("allocations", [])}
        except Exception:
            pass
        return sorted(c for c in coins if c)

    def _run_streams(self) -> None:
        from .recorder import _stream

        while not self.stop.is_set():
            coins = self._watch_list()
            self.coins = coins
            self._bn_coin = {}
            local_stop = threading.Event()
            hl_subs = [{"method": "subscribe", "subscription": {"type": "bbo", "coin": c}} for c in coins]
            jobs = [("watch-hyperliquid", WS_URL, hl_subs, self._on_hl, {"method": "ping"})]
            if self.binance:
                syms = self._binance_symbols(coins)
                self._bn_coin = {s: c for c in coins for s in [binance_symbol(c)] if s in syms}
                if syms:
                    low = [x.lower() for x in syms]
                    jobs.append(("watch-binance-book", BINANCE_BOOK_URL + "/".join(f"{x}@bookTicker" for x in low), [], self._on_bn, None))
                    jobs.append(("watch-binance-liq", BINANCE_MARKET_URL + "/".join(f"{x}@forceOrder" for x in low), [], self._on_bn, None))
            sink = _Discard()
            threads = [threading.Thread(target=_stream, args=(n, u, o, h, sink, lambda m: None, local_stop, p), daemon=True, name=n) for n, u, o, h, p in jobs]
            for t in threads:
                t.start()
            self.log(f"watcher: streaming {len(coins)} coins from {', '.join(j[0].replace('watch-', '') for j in jobs)}")
            # Re-read the watch list every 10 minutes; resubscribe only if it changed.
            while not self.stop.wait(600):
                if self._watch_list() != coins:
                    break
            local_stop.set()
            for t in threads:
                t.join(15)

    # ------------------------------------------------------------------ decisions
    def positions(self) -> dict:
        if time.time() - self._positions_at > 15:
            try:
                with self.pilot.lock:
                    self._positions = dict(self.pilot.executor.account().positions)
                self._positions_at = time.time()
            except Exception:
                pass
        return self._positions

    def events(self, now: float | None = None) -> list[dict]:
        """What is happening to the open positions right now, each with the money at stake."""
        now = now or time.time()
        w = self.s.watch_window_s
        out = []
        for coin, pos in self.positions().items():
            side = 1 if pos.size > 0 else -1
            notional = abs(pos.notional)
            worst = None
            for venue in ("bn", "hl"):
                m = self.book.move(venue, coin, w, now)
                if m is None:
                    continue
                against = -side * m
                usual = self.book.usual_move(venue, coin, w) or 0.0
                if against * 100 >= self.s.watch_min_move_pct and against >= 4 * usual:
                    if worst is None or against > worst[1]:
                        worst = (venue, against, usual)
            if worst:
                venue, against, usual = worst
                out.append({
                    "kind": "fast_move", "coin": coin, "venue": {"bn": "Binance", "hl": "Hyperliquid"}[venue],
                    "move_pct": round(against * 100, 3), "usual_pct": round(usual * 100, 3), "window_s": w,
                    "position_usd": round(pos.notional, 2), "at_stake_usd": round(notional * against * ACT_PROBABILITY, 2),
                    "what": f"{coin} moved {against * 100:.2f}% against the {'long' if side > 0 else 'short'} in {w:.0f}s on "
                            f"{'Binance' if venue == 'bn' else 'Hyperliquid'} (usual {usual * 100:.2f}%)",
                })
            hurt = "A" if side > 0 else "B"  # longs force-sold hurt a long; shorts force-bought hurt a short
            burst = self.book.liquidated(coin, hurt, w, now)
            if burst >= 250_000:
                # A cascade on the big venue tends to carry on for a while; assume it could cost half a percent.
                out.append({
                    "kind": "liquidations", "coin": coin, "liquidated_usd": round(burst), "window_s": w,
                    "position_usd": round(pos.notional, 2), "at_stake_usd": round(notional * 0.005 * ACT_PROBABILITY, 2),
                    "what": f"${burst:,.0f} of {'longs' if hurt == 'A' else 'shorts'} liquidated on Binance {coin} in {w:.0f}s, against our position",
                })
        return out

    def decide(self, now: float | None = None) -> dict | None:
        """Pick the event worth waking the manager for, if any, and record the decision either way."""
        now = now or time.time()
        evs = self.events(now)
        if not evs:
            return None
        day = utc_now().strftime("%Y-%m-%d")
        if self.spent["day"] != day:
            self.spent = {"day": day, "usd": 0.0}
        cost = self.ledger.expected_cycle_cost()
        journal = self.pilot.executor.journal
        best = None
        for ev in sorted(evs, key=lambda e: -e["at_stake_usd"]):
            key = (ev["coin"], ev["kind"])
            if now - self.last_event.get(key, 0) < 600:
                continue  # already raised in the last ten minutes
            self.last_event[key] = now
            worth = ev["at_stake_usd"] >= self.s.watch_value_ratio * cost
            affordable = self.spent["usd"] + cost <= self.s.watch_budget_usd
            ev.update(review_cost_usd=round(cost, 4), worth_a_review=worth, within_budget=affordable)
            journal.write("watcher", event=ev["kind"], **{k: v for k, v in ev.items() if k != "kind"})
            if worth and affordable and best is None:
                best = ev
            elif worth and not affordable:
                self.log(f"watcher: {ev['what']}; worth a review but today's ${self.s.watch_budget_usd:.2f} budget is spent")
        if best:
            self.spent["usd"] += best["review_cost_usd"]
            others = [e["what"] for e in evs if e is not best]
            self.pilot.runner.watcher_event = (
                f"{best['what']}. About ${best['at_stake_usd']:.2f} is at stake against a review costing ${best['review_cost_usd']:.3f}"
                + (f". Also: {'; '.join(others)}" if others else "")
            )
            self.log(f"watcher: waking the manager: {best['what']}")
            self.wake.set()
        return best

    def run(self) -> None:
        threading.Thread(target=self._run_streams, daemon=True, name="watcher-streams").start()
        while not self.stop.wait(1.0):
            try:
                self.decide()
            except Exception as e:
                self.log(f"watcher: check failed ({type(e).__name__}: {e})")

    def start(self) -> "MarketWatcher":
        threading.Thread(target=self.run, daemon=True, name="watcher").start()
        return self


class _Discard:
    """A writer that keeps nothing: the watcher uses the recorder's stream loop for its reconnect logic only."""

    count = 0

    def write(self, rec: dict) -> None:
        pass
