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

It acts by itself in one case only, the one a backtest supported (60 days of 1-minute data on 8 coins,
fees included): a move of at least `watch_act_move_pct` against a position that is on the side of its
24-hour trend. Cutting such a position and staying out for four hours saved about 0.3% after fees over
the next hour and 0.6% over four, on every coin and in both halves of the period; smaller moves, and the
same moves against positions that are not trend trades, were not worth acting on. The watcher then closes
the position (never opens or adds), keeps that side shut for `watch_act_hours`, and wakes the manager to
tell it what it did. The move has to show on both venues when both are streaming, so one bad print cannot
trigger it, and there are daily caps on such closes: per coin, and for all coins together.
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
        self._trend: dict[str, tuple[float, int]] = {}
        self.acted = {"day": "", "count": 0, "by_coin": {}}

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
                    acct = self.pilot.executor.account()
                self._positions = dict(acct.positions)
                self._equity = float(acct.equity)
                self._positions_at = time.time()
            except Exception:
                pass
        return self._positions

    def trend_side(self, coin: str) -> int:
        """+1 / -1 for the side of the coin's 24-hour trend (price against a 24-hour EMA of hourly closes), 0 if unknown."""
        cached = self._trend.get(coin)
        if cached and time.time() - cached[0] < 600:
            return cached[1]
        side = 0
        try:
            from .data import load_history

            close = load_history(coin, "1h", 3, self.s.data_dir)["close"]
            ema = float(close.ewm(span=24, min_periods=24).mean().iloc[-1])
            with self.book.lock:
                q = self.book.px.get(("hl", coin))
                live = q[-1][1] if q else float(close.iloc[-1])
            side = 1 if live > ema else -1 if live < ema else 0
        except Exception:
            side = 0
        self._trend[coin] = (time.time(), side)
        return side

    def events(self, now: float | None = None) -> list[dict]:
        """What is happening to the open positions right now, each with the money at stake."""
        now = now or time.time()
        w = self.s.watch_window_s
        act_at = self.s.watch_act_move_pct / 100
        out = []
        for coin, pos in self.positions().items():
            side = 1 if pos.size > 0 else -1
            notional = abs(pos.notional)
            worst, seen = None, {}
            for venue in ("bn", "hl"):
                m = self.book.move(venue, coin, w, now)
                if m is None:
                    continue
                against = -side * m
                seen[venue] = against
                usual = self.book.usual_move(venue, coin, w) or 0.0
                if against * 100 >= self.s.watch_min_move_pct and against >= 4 * usual:
                    if worst is None or against > worst[1]:
                        worst = (venue, against, usual)
            if worst:
                venue, against, usual = worst
                trend = self.trend_side(coin) == side
                # Every venue that is streaming has to show most of the move, so one bad print cannot close a position.
                confirmed = all(a >= 0.6 * act_at for a in seen.values())
                out.append({
                    "kind": "fast_move", "coin": coin, "venue": {"bn": "Binance", "hl": "Hyperliquid"}[venue],
                    "move_pct": round(against * 100, 3), "usual_pct": round(usual * 100, 3), "window_s": w,
                    "position_usd": round(pos.notional, 2), "at_stake_usd": round(notional * against * ACT_PROBABILITY, 2),
                    "trend_position": trend, "confirmed_on": sorted(seen), "act": bool(trend and confirmed and against >= act_at),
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

    def act(self, ev: dict) -> bool:
        """Close the position the event hit and keep that side shut for `watch_act_hours`. True if it was closed."""
        from .auto import _write

        coin = ev["coin"]
        runner = self.pilot.runner
        with self.pilot.lock:
            pos = self.pilot.executor.account().positions.get(coin)
            if pos is None or (pos.size > 0) != (ev["position_usd"] > 0):
                return False  # already gone or flipped since the event was measured
            side = 1 if pos.size > 0 else -1
            res = self.pilot.executor.set_target(coin, 0.0, source="watcher", reason=f"watcher: {ev['what']}; tested rule: cut trend trades on a fast adverse move")
            if res.get("status") != "executed":
                self.pilot.executor.journal.write("watcher_action", coin=coin, done=False, result=str(res)[:300])
                return False
            state = runner.state
            state.setdefault("blocked", {})[coin] = side
            state.get("applied", {}).pop(coin, None)
            state.get("trail", {}).pop(coin, None)  # whatever opens next starts with its own stop
            state.setdefault("cooldown", {})[coin] = {"side": side, "until": time.time() + self.s.watch_act_hours * 3600}
            if getattr(runner, "path", None):
                _write(runner.path, state)
        self._positions_at = 0.0  # re-read positions next time
        self.pilot.executor.journal.write("watcher_action", coin=coin, done=True, closed_usd=round(pos.notional, 2), side=side,
                                          shut_hours=self.s.watch_act_hours, why=ev["what"])
        self.log(f"watcher: closed {coin} ({ev['what']}); {('long' if side > 0 else 'short')} side shut for {self.s.watch_act_hours:g}h")
        return True

    def decide(self, now: float | None = None) -> dict | None:
        """Act on the events the tested rule covers, wake the manager when it is worth it, and record everything."""
        now = now or time.time()
        evs = self.events(now)
        if not evs:
            return None
        day = utc_now().strftime("%Y-%m-%d")
        if self.spent["day"] != day:
            self.spent = {"day": day, "usd": 0.0}
        if self.acted["day"] != day:
            self.acted = {"day": day, "count": 0, "by_coin": {}}
        cost = self.ledger.expected_cycle_cost()
        journal = self.pilot.executor.journal
        best, done = None, []
        act_at = self.s.watch_act_move_pct
        for ev in sorted(evs, key=lambda e: -e["at_stake_usd"]):
            key = (ev["coin"], ev["kind"])
            if now - self.last_event.get(key, 0) < 600:
                continue  # already raised in the last ten minutes
            self.last_event[key] = now
            room = self.acted["count"] < self.s.watch_act_max_per_day and self.acted["by_coin"].get(ev["coin"], 0) < self.s.watch_act_max_per_coin
            if ev.get("act") and self.s.watch_act and room:
                closed = self.act(ev)
                ev["acted"] = closed
                if closed:
                    self.acted["count"] += 1
                    self.acted["by_coin"][ev["coin"]] = self.acted["by_coin"].get(ev["coin"], 0) + 1
                    done.append(ev)
            # Below the action size, a fast move against a position was not worth acting on in the backtest:
            # log it for the manager's next review instead of paying for one now.
            log_only = ev["kind"] == "fast_move" and ev["move_pct"] < act_at
            # Worth a review only if the money at stake is several times its cost AND a meaningful share of the
            # account (routine BTC liquidation bursts on a small position are not worth waking the manager for).
            floor = self.s.watch_min_stake_pct / 100 * float(getattr(self, "_equity", 0.0) or 0.0)
            worth = not log_only and ev["at_stake_usd"] >= max(self.s.watch_value_ratio * cost, floor)
            affordable = self.spent["usd"] + cost <= self.s.watch_budget_usd
            ev.update(review_cost_usd=round(cost, 4), worth_a_review=worth, within_budget=affordable)
            journal.write("watcher", event=ev["kind"], **{k: v for k, v in ev.items() if k != "kind"})
            if ev.get("acted"):
                continue
            if worth and affordable and best is None:
                best = ev
            elif worth and not affordable:
                self.log(f"watcher: {ev['what']}; worth a review but today's ${self.s.watch_budget_usd:.2f} budget is spent")
        if done:
            # Tell the manager what the code just did, whatever the budget says: it must know its book changed.
            self.spent["usd"] += cost
            self.pilot.runner.watcher_event = (
                "the watcher CLOSED " + "; ".join(f"{e['coin']} ({e['what']})" for e in done)
                + f". This is the tested rule for trend trades hit by a fast move; that side of each coin is shut for "
                f"{self.s.watch_act_hours:g}h. Decide what the freed capital should do and whether the rest of the book is still right"
            )
            self.log(f"watcher: told the manager it closed {', '.join(e['coin'] for e in done)}")
            self.wake.set()
            return done[0]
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
