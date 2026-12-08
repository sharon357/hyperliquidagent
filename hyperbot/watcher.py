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

import numpy as np
import requests

from .config import sprint_min_profit
from .recorder import BINANCE_BOOK_URL, BINANCE_MARKET_URL, WS_URL, binance_symbol
from .risk import AICostLedger, utc_now

DEPTH_BPS = 50  # order-book depth is measured within this distance of the mid (0.5%)
HISTORY_S = 3600  # seconds of one-per-second prices, flows and book readings kept per coin and venue
ACT_PROBABILITY = 0.5  # rough chance a fast adverse move changes the manager's decision


class PriceBook:
    """One price sample per second per (venue, coin), plus Binance liquidations, for the last 15 minutes."""

    def __init__(self):
        self.px: dict[tuple[str, str], deque] = defaultdict(lambda: deque(maxlen=HISTORY_S))
        self.liq: dict[str, deque] = defaultdict(lambda: deque(maxlen=5000))
        # per second: [second, aggressive buy USD, aggressive sell USD]
        self.flow: dict[tuple[str, str], deque] = defaultdict(lambda: deque(maxlen=HISTORY_S))
        # per second: (second, (bid size - ask size) / (bid size + ask size)) at the top of Hyperliquid's book
        self.imb: dict[str, deque] = defaultdict(lambda: deque(maxlen=HISTORY_S))
        # once a minute: (time, funding per hour, open interest USD)
        self.ctx: dict[str, deque] = defaultdict(lambda: deque(maxlen=300))  # 5 hours, for 4h open-interest change
        # per second: (second, USD bid depth within DEPTH_BPS of mid, USD ask depth, spread in bp), Hyperliquid
        self.depth: dict[str, deque] = defaultdict(lambda: deque(maxlen=HISTORY_S))
        # Last second any quote arrived per venue, and when each venue's connection was last re-opened. The
        # best-price feed only sends on a change, so a quiet coin has old samples while its feed is fine.
        self.heard: dict[str, int] = {}
        self.reconnected: dict[str, float] = {}
        self.lock = threading.Lock()

    def quote(self, venue: str, coin: str, t_ms: int, mid: float) -> None:
        sec = int(t_ms // 1000)
        with self.lock:
            self.heard[venue] = max(self.heard.get(venue, 0), sec)  # the connection is alive
            q = self.px[(venue, coin)]
            if q and q[-1][0] == sec:
                q[-1] = (sec, mid)  # latest quote in the same second wins
            elif not q or sec > q[-1][0]:
                q.append((sec, mid))

    def trade(self, venue: str, coin: str, t_ms: int, side: str, usd: float) -> None:
        """An aggressive trade: side "B" = the taker bought."""
        sec = int(t_ms // 1000)
        with self.lock:
            q = self.flow[(venue, coin)]
            if not q or sec > q[-1][0]:
                q.append([sec, 0.0, 0.0])
            elif sec < q[-1][0]:
                return  # late print for a second already closed: drop it
            q[-1][1 if side == "B" else 2] += usd

    def imbalance(self, coin: str, t_ms: int, value: float) -> None:
        sec = int(t_ms // 1000)
        with self.lock:
            q = self.imb[coin]
            if q and q[-1][0] == sec:
                q[-1] = (sec, value)
            elif not q or sec > q[-1][0]:
                q.append((sec, value))

    def context(self, coin: str, t: float, funding_hourly: float, oi_usd: float) -> None:
        with self.lock:
            self.ctx[coin].append((t, funding_hourly, oi_usd))

    def flows(self, venue: str, coin: str, window: float, now: float) -> tuple[float, float]:
        """(aggressive buy USD, aggressive sell USD) over the last `window` seconds."""
        with self.lock:
            q = list(self.flow.get((venue, coin), ()))
        buy = sum(b for t, b, a in q if t > now - window)
        sell = sum(a for t, b, a in q if t > now - window)
        return buy, sell

    def flow_z(self, venue: str, coin: str, window: float, now: float) -> tuple[float | None, float]:
        """How unusual the last `window` seconds' net aggressive flow is (robust z-score against the
        earlier windows in the stored hour), and that net flow in USD."""
        with self.lock:
            q = list(self.flow.get((venue, coin), ()))
        if not q:
            return None, 0.0
        step = int(window)
        nets: dict[int, float] = defaultdict(float)
        for t, b, a in q:
            nets[int((now - t) // step)] += b - a
        cur = nets.pop(0, 0.0)
        hist = [nets.get(k, 0.0) for k in range(1, int(HISTORY_S // step))]
        hist = [x for x in hist if x != 0.0] or hist
        if len(hist) < 10:
            return None, cur
        med = float(np.median(hist))
        mad = float(np.median([abs(x - med) for x in hist])) * 1.4826
        return ((cur - med) / mad if mad > 0 else None), cur

    def volume_ratio(self, venue: str, coin: str, window: float, now: float) -> float | None:
        """Traded volume in the last `window` seconds against the median of earlier windows."""
        with self.lock:
            q = list(self.flow.get((venue, coin), ()))
        if not q:
            return None
        step = int(window)
        vols: dict[int, float] = defaultdict(float)
        for t, b, a in q:
            vols[int((now - t) // step)] += b + a
        cur = vols.pop(0, 0.0)
        hist = [vols.get(k, 0.0) for k in range(1, int(HISTORY_S // step))]
        hist = [x for x in hist if x > 0]
        if len(hist) < 10:
            return None
        med = float(np.median(hist))
        return cur / med if med > 0 else None

    def book_depth(self, coin: str, t_ms: int, bid_usd: float, ask_usd: float, spread_bp: float) -> None:
        sec = int(t_ms // 1000)
        with self.lock:
            q = self.depth[coin]
            if q and q[-1][0] == sec:
                q[-1] = (sec, bid_usd, ask_usd, spread_bp)
            elif not q or sec > q[-1][0]:
                q.append((sec, bid_usd, ask_usd, spread_bp))

    def liquidity(self, coin: str, now: float) -> dict | None:
        """Depth near the price and the spread now, against their medians over the stored hour."""
        with self.lock:
            q = list(self.depth.get(coin, ()))
        if len(q) < 30 or now - q[-1][0] > 30:
            return None
        recent = [x for x in q if x[0] > now - 10] or q[-1:]
        d_now = float(np.mean([b + a for _, b, a, _ in recent]))
        s_now = float(np.mean([sp for *_, sp in recent]))
        d_med = float(np.median([b + a for _, b, a, _ in q]))
        s_med = float(np.median([sp for *_, sp in q]))
        return {"depth_usd": d_now, "depth_vs_normal": d_now / d_med if d_med > 0 else None,
                "spread_bp": s_now, "spread_vs_normal": s_now / s_med if s_med > 0 else None,
                "bid_usd": float(np.mean([b for _, b, _, _ in recent])), "ask_usd": float(np.mean([a for _, _, a, _ in recent]))}

    def avg_imbalance(self, coin: str, window: float, now: float) -> float | None:
        with self.lock:
            q = [v for t, v in self.imb.get(coin, ()) if t > now - window]
        return float(np.mean(q)) if q else None

    def liquidation(self, coin: str, t_ms: int, side: str, notional: float) -> None:
        with self.lock:
            self.liq[coin].append((t_ms / 1000, side, notional))

    def move(self, venue: str, coin: str, window: float, now: float) -> float | None:
        """Return over the last `window` seconds, as a fraction, or None without enough data."""
        with self.lock:
            q = list(self.px.get((venue, coin), ()))
            heard = self.heard.get(venue, 0)
            since = self.reconnected.get(venue, 0.0)
        if len(q) < 2 or now - heard > 10:  # the venue's feed itself has gone quiet: no reading
            return None
        past = [(s, m) for s, m in q if s <= now - window]
        if not past:
            return None
        # With the connection alive the whole time, the last quote before the window is still the price then
        # (quotes only arrive on a change). Across a reconnect it may be stale, so it must be newer than that.
        if past[-1][0] < since and now - past[-1][0] > window + 5:
            return None
        return q[-1][1] / past[-1][1] - 1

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
        self.last_event: dict[tuple[str, str], float] = {}  # (coin, kind) -> when it last caused an action or a review
        self.last_logged: dict[tuple[str, str], tuple[float, float]] = {}
        self.copy_reviews: dict = {}
        self.copy_roster_at = 0.0
        self.copy_roster_checked = 0.0
        self.copy_roster_wait = float(settings.copy_roster_every_min)
        self.sprint_best: dict[str, float] = {}  # best price since each coin's sprint began
        self.sprint_start: dict[str, float] = {}
        try:
            self.winners_seen: set[str] = set((pilot.runner.state.get("watcher", {}) or {}).get("winners", []))  # survives restarts
        except Exception:
            self.winners_seen = set()  # (coin, kind) -> (when, size) last journalled
        self.spent = (getattr(getattr(pilot, "runner", None), "state", {}) or {}).get("watcher", {}).get("spent") or {"day": "", "usd": 0.0}
        self.last_review_at = 0.0  # when the watcher last started a review (pacing)
        self.coins: list[str] = []
        self._positions: dict = {}
        self._positions_at = 0.0
        self.binance_ok: bool | None = None
        self._trend: dict[str, tuple[float, int]] = {}
        saved = getattr(pilot.runner, "state", {}).get("watcher", {}) if hasattr(pilot, "runner") else {}
        self.acted = saved.get("acted") or {"day": "", "count": 0, "by_coin": {}}  # caps survive restarts
        self._bn_coin: dict[str, str] = {}
        self._bs_coin: dict[str, str] = {}
        self.market: dict = {}  # slow context: funding across venues, Coinbase premium, DVOL, ratios, session
        self.ratios: dict = {}

    # ------------------------------------------------------------------ feeds
    def _on_hl(self, msg: dict) -> list:
        d = msg.get("data")
        if msg.get("channel") == "bbo" and isinstance(d, dict):
            bid, ask = (d.get("bbo") or [None, None])[:2]
            if bid and ask:
                t = int(d.get("time", time.time() * 1000))
                self.book.quote("hl", d["coin"], t, (float(bid["px"]) + float(ask["px"])) / 2)
                bs, as_ = float(bid["sz"]), float(ask["sz"])
                if bs + as_ > 0:
                    self.book.imbalance(d["coin"], t, (bs - as_) / (bs + as_))
        elif msg.get("channel") == "l2Book" and isinstance(d, dict):
            levels = d.get("levels") or [[], []]
            if levels[0] and levels[1]:
                bid, ask = float(levels[0][0]["px"]), float(levels[1][0]["px"])
                mid = (bid + ask) / 2
                lo, hi = mid * (1 - DEPTH_BPS / 1e4), mid * (1 + DEPTH_BPS / 1e4)
                bid_usd = sum(float(x["px"]) * float(x["sz"]) for x in levels[0] if float(x["px"]) >= lo)
                ask_usd = sum(float(x["px"]) * float(x["sz"]) for x in levels[1] if float(x["px"]) <= hi)
                self.book.book_depth(d["coin"], int(d.get("time", time.time() * 1000)), bid_usd, ask_usd, (ask - bid) / mid * 1e4)
        elif msg.get("channel") == "trades" and isinstance(d, list):
            for x in d:
                self.book.trade("hl", x["coin"], int(x["time"]), x["side"], float(x["px"]) * float(x["sz"]))
        return []

    def _on_bn(self, msg: dict) -> list:
        d = msg.get("data") or {}
        e = d.get("e")
        if e == "bookTicker":
            coin = self._bn_coin.get(d.get("s"))
            if coin:
                self.book.quote("bn", coin, int(d.get("T") or d.get("E") or time.time() * 1000), (float(d["b"]) + float(d["a"])) / 2)
        elif e == "aggTrade":
            coin = self._bn_coin.get(d.get("s"))
            if coin:
                # m = the buyer is the maker, so the aggressor sold
                self.book.trade("bn", coin, int(d["T"]), "A" if d.get("m") else "B", float(d["p"]) * float(d["q"]))
        elif e == "forceOrder":
            o = d.get("o") or {}
            coin = self._bn_coin.get(o.get("s"))
            if coin:
                notional = float(o.get("ap") or o.get("p") or 0) * float(o.get("z") or o.get("q") or 0)
                self.book.liquidation(coin, int(o.get("T") or d.get("E") or time.time() * 1000), "A" if o.get("S") == "SELL" else "B", notional)
        return []

    def _on_bn_spot(self, msg: dict) -> list:
        d = msg.get("data") or {}
        if d.get("e") == "aggTrade":
            coin = self._bs_coin.get(d.get("s"))
            if coin:
                self.book.trade("bs", coin, int(d["T"]), "A" if d.get("m") else "B", float(d["p"]) * float(d["q"]))
        return []

    def _binance_spot_symbols(self, coins: list[str]) -> list[str]:
        try:
            r = requests.get("https://api.binance.com/api/v3/exchangeInfo", params={"permissions": "SPOT"}, timeout=20)
            r.raise_for_status()
            live = {x["symbol"] for x in r.json().get("symbols", []) if x.get("status") == "TRADING"}
        except Exception:
            return []
        return [c.upper() + "USDT" for c in coins if c.upper() + "USDT" in live]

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
        try:
            with self.pilot.lock:
                applied = list(self.pilot.runner.state.get("applied", {}))
        except Exception:
            applied = []
        coins = set(self.s.coins) | set(applied)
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
            self._bs_coin = {}
            local_stop = threading.Event()
            hl_subs = [{"method": "subscribe", "subscription": {"type": t, "coin": c}} for c in coins for t in ("bbo", "trades", "l2Book")]
            jobs = [("watch-hyperliquid", WS_URL, hl_subs, self._on_hl, {"method": "ping"})]
            if self.binance:
                syms = self._binance_symbols(coins)
                self._bn_coin = {s: c for c in coins for s in [binance_symbol(c)] if s in syms}
                if syms:
                    low = [x.lower() for x in syms]
                    jobs.append(("watch-binance-book", BINANCE_BOOK_URL + "/".join(f"{x}@bookTicker" for x in low), [], self._on_bn, None))
                    jobs.append(("watch-binance-flow", BINANCE_MARKET_URL + "/".join(f"{x}@forceOrder/{x}@aggTrade" for x in low), [], self._on_bn, None))
                spot = self._binance_spot_symbols(coins)
                self._bs_coin = {c.upper() + "USDT": c for c in coins if c.upper() + "USDT" in spot}
                if spot:
                    jobs.append(("watch-binance-spot", "wss://stream.binance.com:9443/stream?streams=" + "/".join(f"{x.lower()}@aggTrade" for x in spot), [], self._on_bn_spot, None))
            sink = _Discard(self.book, self.log)
            threads = [threading.Thread(target=_stream, args=(n, u, o, h, sink, lambda m: None, local_stop, p), daemon=True, name=n) for n, u, o, h, p in jobs]
            for t in threads:
                t.start()
            self.log(f"watcher: streaming {len(coins)} coins from {', '.join(j[0].replace('watch-', '') for j in jobs)}")
            # Re-read the watch list every 10 minutes; resubscribe only if it changed.
            while not self.stop.wait(600):
                try:
                    if self._watch_list() != coins:
                        break
                except Exception as e:
                    self.log(f"watcher: could not refresh the coin list ({type(e).__name__}: {e})")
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

    def _stop_distance_pct(self, coin: str, pos) -> float | None:
        """How far the position's exchange stop is from the current price, in percent (None if it has none)."""
        try:
            stop = float(self.pilot.executor.broker.get_protection(coin).get("stop_px") or 0)
        except Exception:
            return None
        mark = float(getattr(pos, "mark_px", 0) or 0)
        return abs(mark / stop - 1) * 100 if stop > 0 and mark > 0 else None

    def events(self, now: float | None = None) -> list[dict]:
        """What is happening to the open positions right now, each with the money at stake."""
        now = now or time.time()
        w = self.s.watch_window_s
        act_at = self.s.watch_act_move_pct / 100
        out = []
        out += self.sprint_events(now)
        out += self.copy_events(now)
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
                usual_known = self.book.usual_move(venue, coin, w)
                usual = usual_known or 0.0
                if against * 100 >= self.s.watch_min_move_pct and against >= 4 * usual:
                    if worst is None or against > worst[1]:
                        worst = (venue, against, usual, usual_known is not None)
            if worst:
                venue, against, usual, has_history = worst
                trend = self.trend_side(coin) == side
                # Every venue that is streaming has to show most of the move, so one bad print cannot close a position.
                confirmed = all(a >= 0.6 * act_at for a in seen.values())
                act = bool(trend and confirmed and has_history and against >= act_at)
                stop_pct = self._stop_distance_pct(coin, pos) if act else None
                if act and self.s.watch_act_max_stop_pct > 0 and (stop_pct is None or stop_pct > self.s.watch_act_max_stop_pct):
                    act = False  # a wide-stop trend leg rides on its own stop; the move is still reported
                out.append({
                    "kind": "fast_move", "coin": coin, "venue": {"bn": "Binance", "hl": "Hyperliquid"}[venue],
                    "move_pct": round(against * 100, 3), "usual_pct": round(usual * 100, 3), "window_s": w,
                    "position_usd": round(pos.notional, 2), "at_stake_usd": round(notional * against * ACT_PROBABILITY, 2),
                    "trend_position": trend, "confirmed_on": sorted(seen), "act": act,
                    "stop_distance_pct": round(stop_pct, 2) if stop_pct is not None else None,
                    "what": f"{coin} moved {against * 100:.2f}% against the {'long' if side > 0 else 'short'} in {w:.0f}s on "
                            f"{'Binance' if venue == 'bn' else 'Hyperliquid'} (usual {usual * 100:.2f}%)",
                })
            hurt = "A" if side > 0 else "B"  # longs force-sold hurt a long; shorts force-bought hurt a short
            # Squeeze / cascade: our side being liquidated on Binance while price runs against us over 5 minutes.
            m5 = max((-side * m for m in (self.book.move("bn", coin, 300, now), self.book.move("hl", coin, 300, now)) if m is not None), default=None)
            liq5 = self.book.liquidated(coin, hurt, 300, now)
            if m5 is not None and m5 >= 0.01 and liq5 >= 500_000:
                out.append({
                    "kind": "squeeze" if side < 0 else "cascade", "coin": coin, "move_5m_pct": round(m5 * 100, 2), "liquidated_5m_usd": round(liq5),
                    "position_usd": round(pos.notional, 2), "at_stake_usd": round(notional * m5 * ACT_PROBABILITY, 2),
                    "what": f"{'short squeeze' if side < 0 else 'long cascade'} on {coin}: {m5 * 100:.2f}% against us in 5 min with "
                            f"${liq5:,.0f} of {'shorts' if side < 0 else 'longs'} liquidated on Binance",
                })
            # Flow burst: aggressive buying (or selling) far beyond normal, against the position, on either venue.
            for venue, name in (("bn", "Binance"), ("hl", "Hyperliquid")):
                z, net = self.book.flow_z(venue, coin, 60, now)
                if z is not None and -side * z >= 5 and -side * net >= 250_000:
                    usual = self.book.usual_move(venue, coin, 60) or 0.002
                    out.append({
                        "kind": "flow_burst", "coin": coin, "venue": name, "flow_z": round(z, 1), "net_flow_60s_usd": round(net),
                        "position_usd": round(pos.notional, 2), "at_stake_usd": round(notional * max(3 * usual, 0.003) * ACT_PROBABILITY, 2),
                        "what": f"{name} {coin}: ${abs(net):,.0f} net aggressive {'buying' if net > 0 else 'selling'} in 60s "
                                f"({abs(z):.0f}x its usual spread), against our {'long' if side > 0 else 'short'}",
                    })
                    break
            # Liquidity hole: depth near the price has collapsed and the spread has blown out (market makers
            # pulling quotes), the condition in which stops fill far from their level.
            liq_state = self.book.liquidity(coin, now)
            if liq_state and liq_state["depth_vs_normal"] is not None and liq_state["depth_vs_normal"] < 0.3 and (liq_state["spread_vs_normal"] or 0) > 3:
                usual = self.book.usual_move("hl", coin, 300) or 0.003
                out.append({
                    "kind": "liquidity_hole", "coin": coin, "depth_vs_normal": round(liq_state["depth_vs_normal"], 2),
                    "spread_vs_normal": round(liq_state["spread_vs_normal"], 1), "position_usd": round(pos.notional, 2),
                    "at_stake_usd": round(notional * max(2 * usual, 0.005) * ACT_PROBABILITY, 2),
                    "what": f"{coin}: Hyperliquid depth within 0.5% is {liq_state['depth_vs_normal']:.0%} of normal and the spread "
                            f"{liq_state['spread_vs_normal']:.1f}x normal: liquidity is vanishing, stops may fill badly",
                })
            burst = self.book.liquidated(coin, hurt, w, now)
            if burst >= 250_000:
                # A cascade on the big venue tends to carry on for a while; assume it could cost half a percent.
                out.append({
                    "kind": "liquidations", "coin": coin, "liquidated_usd": round(burst), "window_s": w,
                    "position_usd": round(pos.notional, 2), "at_stake_usd": round(notional * 0.005 * ACT_PROBABILITY, 2),
                    "what": f"${burst:,.0f} of {'longs' if hurt == 'A' else 'shorts'} liquidated on Binance {coin} in {w:.0f}s, against our position",
                })
        return out

    def copy_events(self, now: float) -> list[dict]:
        """Fresh copy signals from the scout, as events that wake the manager (within a daily cap and the budget)."""
        scout = getattr(self.pilot.runner, "copy", None)
        if scout is None or self.s.copy_score_only:
            return []  # score-only: the ledger keeps counting, nothing wakes the manager
        day = utc_now().strftime("%Y-%m-%d")
        if self.copy_reviews.get("day") != day:
            self.copy_reviews = {"day": day, "count": 0}
        out = []
        cap = self.s.copy_max_reviews_per_day  # 0 = no cap (the owner's choice); the watcher's AI budget still applies
        roster_ev = self._copy_roster_event(scout, now)
        if roster_ev:
            out.append(roster_ev)
        for sig in scout.take_pending():
            if cap and self.copy_reviews["count"] >= cap:
                break  # still in the ledger; just not worth more reviews today
            self.copy_reviews["count"] += 1
            t = sig["track"]
            burst = ", ".join(f"{k} {v:+.2f}%" for k, v in sig["burst_pct"].items())
            out.append({
                "kind": "copy_signal", "coin": sig["coin"], "always_review": True, "signal_id": sig["id"],
                "at_stake_usd": round(0.02 * float(getattr(self, "_equity", 0.0) or 0.0), 2), "wallet": sig["wallet"],
                "what": f"COPY SIGNAL: wallet {sig['wallet']} ({'up ' + burst if burst else 'burst unknown'}; record: day "
                        f"{t['roi_day'] * 100:+.1f}%, week {t['roi_week'] * 100:+.1f}%, month {t['roi_month'] * 100:+.1f}%, "
                        f"${t['account_usd']:,.0f} account) just {sig['action']} a {sig['side']} {sig['coin']} worth ${sig['their_usd']:,.0f} "
                        f"({sig['their_leverage']}x its account) at {sig['px']:.6g}; {sig['other_leaders_on_this_side']} other watched winner(s) are "
                        f"{sig['side']} {sig['coin']} now. Decide whether to copy it (copy_{sig['side']} with copy_wallet), "
                        f"and check the copy ledger in get_market_pulse first",
            })
        return out

    def _copy_roster_event(self, scout, now: float) -> dict | None:
        """The owner wants copy trades on at all times: while no copy leg is live, show the manager what the watched
        winners hold right now (every `copy_roster_every_min` minutes), so it can put one on without waiting for a
        fresh opening."""
        if self.s.copy_roster_every_min <= 0 or now - self.copy_roster_checked < 60:
            return None
        self.copy_roster_checked = now  # look once a minute, not every second (it reads the playbook from disk)
        try:
            from .auto import load_playbook

            legs = self.pilot.runner.state.get("copy_legs", {})
            # Live = actually in a copy (its last signal is +-1), not merely written in the playbook while flat.
            live = [a for a in (load_playbook(self.s) or {}).get("allocations", []) if a.get("strategy") in ("copy_long", "copy_short")
                    and abs(float(legs.get(f"{str((a.get('params') or {}).get('wallet', '')).lower()}|{a['coin']}|"
                                           f"{1 if a['strategy'] == 'copy_long' else -1}", {}).get("last") or 0)) == 1.0]
        except Exception:
            return None
        if live:
            self.copy_roster_wait = self.s.copy_roster_every_min  # a copy is on: the next gap starts short again
            return None
        if now - self.copy_roster_at < self.copy_roster_wait * 60:
            return None
        roster = scout.roster(limit=5)
        if not roster:
            return None  # the scout has not read the wallets yet, or they hold nothing on our coins
        if self.copy_roster_at:
            # Asked before and still nothing on: the manager found no candidate worth it. Ask less often
            # (30 min, 1 h, 2 h, then every 4 h) instead of paying for the same answer every half hour.
            self.copy_roster_wait = min(self.copy_roster_wait * 2, 240.0)
        self.copy_roster_at = now
        top = "; ".join(f"{g['coin']} {g['side']} ({g['holders']} winner(s), ${g['their_total_usd']:,.0f}, follow {g['best_wallet_to_follow']})" for g in roster)
        return {
            # A low stake so a real winner or sprint event leads any review it shares with this nudge.
            "kind": "copy_roster", "coin": "COPY", "always_review": True, "at_stake_usd": 0.01,
            "what": f"No copy trade is on, and the owner wants at least one copy position live whenever a candidate holds up. "
                    f"What the watched winners hold right now: {top}. Check the strongest with your own data (get_market_pulse "
                    f"for order flow and the full roster; research_coin; search_news / get_trending) and put on a copy leg "
                    f"(copy_long/copy_short with copy_wallet) if one holds up; if none does, say why",
        }

    def live_price(self, coin: str, now: float) -> float | None:
        for venue in ("hl", "bn"):
            with self.book.lock:
                q = self.book.px.get((venue, coin))
                last = q[-1] if q else None
                heard = self.book.heard.get(venue, 0)
                since = self.book.reconnected.get(venue, 0.0)
            if not last:
                continue
            # Quotes only arrive when the best bid or ask changes, so a quiet coin's last quote can be minutes old
            # and still be the price, as long as the connection has been alive since it came in.
            if now - last[0] <= 30 or (now - heard <= 10 and last[0] >= since):
                return last[1]
        return None

    def sprint_events(self, now: float) -> list[dict]:
        """Two owner-requested triggers on open positions, checked every second:
        - winner: a position at least `sprint_min_profit_pct` in profit at live prices with no sprint on it, so the
          manager can decide whether to press it (once per position);
        - sprint_against: a running sprint has given back half its stop distance from its best price, so the
          manager can decide quickly whether to hold, cut the press or close."""
        if not self.s.sprint:
            return []
        try:
            state = self.pilot.runner.state
            sprints = dict(state.get("sprints", {}))
        except Exception:
            return []
        from .auto import load_playbook

        try:
            pb = load_playbook(self.s) or {}
        except Exception:
            pb = {}
        stops = {(a["coin"], a["interval"], a["strategy"]): float(a.get("stop_loss_pct") or 0) for a in pb.get("allocations", []) if a.get("sprint")}
        out = []
        for coin, pos in self.positions().items():
            px = self.live_price(coin, now) or pos.mark_px  # the exchange's mark (at most 15s old) if no live quote
            if not px or not pos.entry_px:
                continue
            side = 1 if pos.size > 0 else -1
            profit_pct = side * (px / pos.entry_px - 1) * 100
            active = [k for k, v in sprints.items() if k.split("|")[0] == coin and v.get("on") and not v.get("cut") and not v.get("done")]
            if not active:
                if profit_pct >= sprint_min_profit(self.s, coin):
                    out.append({
                        "kind": "winner", "coin": coin, "profit_pct": round(profit_pct, 2), "position_usd": round(pos.notional, 2),
                        "entry_px": pos.entry_px, "price": px, "always_review": True, "at_stake_usd": round(abs(pos.notional) * profit_pct / 100, 2),
                        "dedupe": f"{coin}|{pos.entry_px:.6g}",
                        "what": f"{coin} {'long' if side > 0 else 'short'} is {profit_pct:.2f}% in profit (${abs(pos.notional) * profit_pct / 100:.2f}): "
                                f"a winner with no sprint on it. Decide whether to press it with a sprint and at what risk",
                    })
                continue
            start_px = max((float(sprints[k].get("start_px") or 0) for k in active), default=0.0) or px
            if self.sprint_start.get(coin) != start_px:  # a new press: its best starts at its start
                self.sprint_start[coin], self.sprint_best[coin] = start_px, start_px
            best = self.sprint_best.setdefault(coin, px)
            best = max(best, px) if side > 0 else min(best, px)
            self.sprint_best[coin] = best
            stop = max((stops.get(tuple(k.split("|")), 0.0) for k in active), default=0.0) or self.s.sprint_max_stop_pct
            given_back = side * (best / px - 1) * 100  # how far price has come back from the sprint's best, %
            flow_z, flow_net = self.book.flow_z("bn", coin, 60, now)
            if flow_z is None:
                flow_z, flow_net = self.book.flow_z("hl", coin, 60, now)
            # A 5-sigma flow reading is routine on the majors; a cut needs an extreme burst AND a real give-back.
            hard_flow = flow_z is not None and -side * flow_z >= 10 and -side * flow_net > 0
            if given_back >= 0.75 * stop or (hard_flow and given_back >= 0.25 * stop):
                out.append({
                    "kind": "sprint_cut", "coin": coin, "given_back_pct": round(given_back, 2), "stop_pct": stop,
                    "flow_z": None if flow_z is None else round(flow_z, 1), "keys": active, "always_review": True,
                    "position_usd": round(pos.notional, 2), "at_stake_usd": round(abs(pos.notional) * stop / 100, 2),
                    "what": f"the code CUT the {coin} sprint: it gave back {given_back:.2f}% of a {stop:g}% stop"
                            + (f" with a burst of {'selling' if side > 0 else 'buying'} against it" if hard_flow else "")
                            + "; the base position is kept",
                })
            elif given_back >= 0.5 * stop:
                out.append({
                    "kind": "sprint_against", "coin": coin, "given_back_pct": round(given_back, 2), "stop_pct": stop,
                    "profit_pct": round(profit_pct, 2), "position_usd": round(pos.notional, 2), "always_review": True,
                    "at_stake_usd": round(abs(pos.notional) * stop / 100, 2),
                    "what": f"the {coin} sprint has given back {given_back:.2f}% from its best (half its {stop:g}% stop); position "
                            f"{profit_pct:+.2f}% from entry. Decide now: hold the press, cut it, or close",
                })
        for coin in list(self.sprint_best):
            if not any(k.split("|")[0] == coin and v.get("on") and not v.get("cut") and not v.get("done") for k, v in sprints.items()):
                self.sprint_best.pop(coin, None)
                self.sprint_start.pop(coin, None)
        return out

    def cut_sprint(self, ev: dict) -> bool:
        """Switch the coin's sprint legs off and trade the coin back to its base size at once (risk-reducing only)."""
        from .auto import _write, load_playbook

        runner = self.pilot.runner
        with self.pilot.lock:
            for k in ev.get("keys", []):
                runner.state.setdefault("sprints", {}).setdefault(k, {})["cut"] = True
            try:
                pb = load_playbook(self.s) or {"allocations": []}
                acct = self.pilot.executor.account()
                # A read-only look (no stored state moves); the cut sprints above are already excluded from it.
                t = runner.targets(pb, commit=False, positions=acct.positions).get(ev["coin"], {"fraction": 0.0, "stop_loss_pct": None})
                pos = acct.positions.get(ev["coin"])
                target = t["fraction"] * acct.equity
                if t.get("unknown"):
                    ok = False  # the base signal is unavailable: never sell the base on missing data; retry shortly
                elif pos and abs(target) < abs(pos.notional) and (target == 0 or (target > 0) == (pos.notional > 0)):
                    # Only ever smaller; no stop given, so the existing (tight) stop is kept on what is left.
                    res = self.pilot.executor.set_target(ev["coin"], target, source="watcher", reason=f"watcher: {ev['what']}")
                    ok = res.get("status") in ("executed", "hold", "noop", "protection_updated")
                else:
                    ok = True
                self._positions_at = 0.0
            except Exception as e:
                ok = False
                self.pilot.executor.journal.write("error", coin=ev["coin"], error=f"sprint cut failed: {type(e).__name__}: {e}")
            if getattr(runner, "path", None):
                _write(runner.path, runner.state)
        self.pilot.executor.journal.write("watcher_action", coin=ev["coin"], done=ok, action="sprint_cut", why=ev["what"])
        self.log(f"watcher: {ev['what']}")
        return ok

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
        from .agent import review_is_paid

        # The owner counts only DeepSeek's cost: while Claude or OpenAI is answering, a review costs nothing here.
        cost = self.ledger.expected_cycle_cost() if review_is_paid(self.s) else 0.0
        journal = self.pilot.executor.journal
        best, done = None, []
        act_at = self.s.watch_act_move_pct
        for ev in sorted(evs, key=lambda e: (not e.get("always_review"), -e["at_stake_usd"])):
            key = (ev["coin"], ev["kind"])
            if ev["kind"] == "winner" and ev.get("dedupe") in self.winners_seen:
                continue  # each winning position is reported once
            quiet = 1800 if ev["kind"] in ("sprint_against", "sprint_cut") else 600
            if now - self.last_event.get(key, 0) < quiet:
                continue  # already acted on or reviewed recently
            room = self.acted["count"] < self.s.watch_act_max_per_day and self.acted["by_coin"].get(ev["coin"], 0) < self.s.watch_act_max_per_coin
            if ev["kind"] == "sprint_cut":
                ev["acted"] = self.cut_sprint(ev)
                if ev["acted"]:
                    done.append(ev)
                else:
                    self.last_event[key] = now - 600 + 60  # try again in a minute
            elif ev.get("act") and self.s.watch_act and room:
                closed = self.act(ev)
                ev["acted"] = closed
                if not closed:
                    # The close did not go through (rejected, or nothing to close): try again in a minute, not
                    # every second, since each attempt pulls and restores the coin's stop.
                    self.last_event[key] = now - 600 + 60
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
            if ev.get("always_review"):
                # Always worth it, winners included: a sprint is sized from its own stop, not from the base position,
                # so even a small winning position can carry a full-size press (each is reported once).
                worth = True
            else:
                worth = not log_only and ev["at_stake_usd"] >= max(self.s.watch_value_ratio * cost, floor)
            # Copy reviews may not spend the last $1 of the day's budget: that is kept for winners and sprints.
            reserve = 1.0 if ev["kind"] in ("copy_signal", "copy_roster") else 0.0
            affordable = self.spent["usd"] + cost <= self.s.watch_budget_usd - reserve
            ev.update(review_cost_usd=round(cost, 4), worth_a_review=worth, within_budget=affordable)
            # Journal each event once per 10 minutes, or again as soon as it has grown 50%: a 0.7% move builds
            # through 0.3% first, and the smaller reading must not hide the larger one.
            size = float(ev.get("move_pct") or ev.get("liquidated_usd") or ev.get("liquidated_5m_usd") or abs(ev.get("flow_z") or 0) or ev.get("at_stake_usd") or 0)
            seen = self.last_logged.get(key)
            if ev.get("acted") or worth or not seen or now - seen[0] >= 600 or size >= 1.5 * seen[1]:
                journal.write("watcher", event=ev["kind"], **{k: v for k, v in ev.items() if k != "kind"})
                self.last_logged[key] = (now, size)
            if ev.get("acted"):
                self.last_event[key] = now
                continue
            fast = ev["kind"] in ("winner", "sprint_against")
            gap = 60 * (self.s.watch_review_gap_fast_min if fast else self.s.watch_review_gap_min)
            if worth and best is None and affordable and now - self.last_review_at < gap:
                # Paced: a review started a few minutes ago. Keep the event (it is looked at again in a minute and
                # gets its review once the gap has passed, if it still stands) rather than rewriting the book again.
                ev["paced"] = True
                self.last_event[key] = now - quiet + 60
                continue
            if worth:
                # Whether it gets the review or is folded into the one that does (or the budget is spent), an
                # event that deserved a review starts its quiet period: no repeat every second.
                self.last_event[key] = now
                if ev["kind"] == "winner" and affordable:
                    self.winners_seen.add(ev["dedupe"])
                    try:
                        self.pilot.runner.state.setdefault("watcher", {})["winners"] = sorted(self.winners_seen)[-200:]
                    except Exception:
                        pass
                if affordable and best is None:
                    best = ev
                elif not affordable:
                    self.log(f"watcher: {ev['what']}; worth a review but today's ${self.s.watch_budget_usd:.2f} budget is spent")
        try:
            st = self.pilot.runner.state
            st["watcher"] = {**(st.get("watcher") or {}), "acted": self.acted, "spent": self.spent}
        except Exception:
            pass
        if done:
            # Tell the manager what the code just did, whatever the budget says: it must know its book changed.
            self.spent["usd"] += cost
            self._post_event(
                "the watcher acted: " + "; ".join(f"{'CUT the sprint on' if e['kind'] == 'sprint_cut' else 'CLOSED'} {e['coin']} ({e['what']})" for e in done)
                + f". This is the tested rule for trend trades hit by a fast move; that side of each coin is shut for "
                f"{self.s.watch_act_hours:g}h. Decide what the freed capital should do and whether the rest of the book is still right",
                event_type="watcher_action",
            )
            self.log(f"watcher: told the manager it closed {', '.join(e['coin'] for e in done)}")
            self.last_review_at = now
            self.wake.set()
            return done[0]
        if best:
            self.spent["usd"] += best["review_cost_usd"]
            others = [e["what"] for e in evs if e is not best and e.get("worth_a_review")]
            additional = [
                {"type": e["kind"], "message": f"Also: {e['what']}"}
                for e in evs if e is not best and e.get("worth_a_review")
            ]
            self._post_event(
                f"{best['what']}. About ${best['at_stake_usd']:.2f} is at stake against a review costing ${best['review_cost_usd']:.3f}",
                event_type=best["kind"],
                additional_events=additional,
            )
            self.log(f"watcher: waking the manager: {best['what']}")
            self.last_review_at = now
            self.wake.set()
        return best

    def _poll_context(self) -> None:
        """Once a minute: Hyperliquid funding and open interest, funding on HL / Binance / Bybit, the Coinbase
        premium and Deribit DVOL. Every 15 minutes: Binance long/short ratios. Each source fails on its own."""
        from . import context as cx
        from .data import HLData

        data = HLData()
        last_ratios = 0.0
        while not self.stop.is_set():
            now = time.time()
            try:
                ctxs = data.asset_contexts()
                for c in self.coins:
                    x = ctxs.get(c)
                    if x:
                        self.book.context(c, now, float(x.get("funding_hourly") or 0.0), float(x.get("open_interest_usd") or 0.0))
            except Exception:
                pass
            market = dict(self.market)
            try:
                pf = cx.predicted_fundings()
                market["funding_by_venue_annual_pct"] = {c: pf[c] for c in self.coins if c in pf}
            except Exception:
                pass
            prem = {}
            for coin, product in (("BTC", "BTC-USD"), ("ETH", "ETH-USD")):
                try:
                    bn = self.book.px.get(("bn", coin))
                    ref = bn[-1][1] if bn else cx.binance_spot_mid(coin + "USDT")
                    prem[coin] = round(cx.coinbase_premium_bp(cx.coinbase_mid(product), ref), 1)
                except Exception:
                    pass
            if prem:
                market["coinbase_premium_bp"] = prem
            vols = {}
            for cur in ("BTC", "ETH"):
                try:
                    v = cx.dvol(cur)
                    if v:
                        vols[cur] = {"dvol": round(v[0], 1), "change_1h": round(v[1], 1)}
                except Exception:
                    pass
            if vols:
                market["deribit_dvol"] = vols
            market["clock"] = cx.session()
            market["updated"] = utc_now().isoformat(timespec="seconds")
            self.market = market
            if now - last_ratios > 900 and self._bn_coin:
                last_ratios = now
                ratios = {}
                for sym, coin in list(self._bn_coin.items()):
                    r = cx.binance_ratios(sym)
                    if r:
                        ratios[coin] = r
                    if self.stop.wait(0.3):
                        return
                self.ratios = ratios
            self.stop.wait(60)

    def pulse(self, coins: list[str] | None = None, now: float | None = None) -> dict:
        """What the last 5 and 60 minutes looked like per coin: moves on both venues, aggressive order flow,
        volume against normal, liquidations by side, the top of Hyperliquid's book, funding and open interest."""
        now = now or time.time()
        out = {}
        for c in coins or self.coins:
            row: dict = {}
            for venue, name in (("hl", "hyperliquid"), ("bn", "binance")):
                m5, m60 = self.book.move(venue, c, 300, now), self.book.move(venue, c, 3600 - 5, now)
                b5, s5 = self.book.flows(venue, c, 300, now)
                b60, s60 = self.book.flows(venue, c, 3600, now)
                if m5 is None and not (b60 + s60):
                    continue
                z, _ = self.book.flow_z(venue, c, 300, now)
                vr = self.book.volume_ratio(venue, c, 300, now)
                row[name] = {
                    "move_5m_pct": None if m5 is None else round(m5 * 100, 2),
                    "move_60m_pct": None if m60 is None else round(m60 * 100, 2),
                    "net_aggressive_flow_5m_usd": round(b5 - s5), "buy_share_5m": round(b5 / (b5 + s5), 2) if b5 + s5 else None,
                    "net_aggressive_flow_60m_usd": round(b60 - s60), "buy_share_60m": round(b60 / (b60 + s60), 2) if b60 + s60 else None,
                    "flow_5m_unusualness_z": None if z is None else round(z, 1),
                    "volume_5m_vs_normal": None if vr is None else round(vr, 1),
                }
            liq = {k: round(self.book.liquidated(c, side, win, now)) for k, side, win in
                   (("longs_liquidated_5m_usd", "A", 300), ("shorts_liquidated_5m_usd", "B", 300),
                    ("longs_liquidated_60m_usd", "A", 3600), ("shorts_liquidated_60m_usd", "B", 3600))}
            if any(liq.values()):
                row["binance_liquidations"] = liq
            sb5, ss5 = self.book.flows("bs", c, 300, now)
            fb5, fs5 = self.book.flows("bn", c, 300, now)
            if sb5 + ss5 > 0:
                row["binance_spot"] = {
                    "net_aggressive_flow_5m_usd": round(sb5 - ss5),
                    "spot_share_of_volume_5m": round((sb5 + ss5) / (sb5 + ss5 + fb5 + fs5), 2) if (fb5 + fs5) else None,
                }
            liqd = self.book.liquidity(c, now)
            if liqd:
                row["hl_liquidity"] = {
                    "depth_within_0.5pct_usd": round(liqd["depth_usd"]), "depth_vs_normal": None if liqd["depth_vs_normal"] is None else round(liqd["depth_vs_normal"], 2),
                    "spread_bp": round(liqd["spread_bp"], 2), "spread_vs_normal": None if liqd["spread_vs_normal"] is None else round(liqd["spread_vs_normal"], 2),
                }
            if c in self.ratios:
                row["binance_positioning_7d_percentile"] = self.ratios[c]
            fv = (self.market.get("funding_by_venue_annual_pct") or {}).get(c)
            if fv:
                row["funding_by_venue_annual_pct"] = fv
            imb = self.book.avg_imbalance(c, 60, now)
            if imb is not None:
                row["hl_top_of_book_imbalance_60s"] = round(imb, 2)  # +1 all bids, -1 all asks
            with self.book.lock:
                cx = list(self.book.ctx.get(c, ()))
            if cx:
                last = cx[-1]
                old = next((x for x in cx if x[0] >= last[0] - 3600), cx[0])
                row["funding_annual_pct"] = round(last[1] * 24 * 365 * 100, 1)
                if old[2] > 0:
                    row["open_interest_change_60m_pct"] = round((last[2] / old[2] - 1) * 100, 1)
                old4 = next((x for x in cx if x[0] >= last[0] - 4 * 3600), cx[0])
                if old4[2] > 0 and last[0] - old4[0] > 3 * 3600:
                    row["open_interest_change_4h_pct"] = round((last[2] / old4[2] - 1) * 100, 1)
            if row:
                out[c] = row
        return out

    def market_context(self) -> dict:
        m = {k: v for k, v in self.market.items() if k != "funding_by_venue_annual_pct"}
        return m

    def _post_event(self, text: str, event_type: str = "watcher", additional_events: list[dict] | None = None) -> None:
        """Queue individually typed, timestamped watcher events without overwriting events already waiting."""
        runner = self.pilot.runner
        now = time.time()
        queued = [{"type": event_type, "created_at": now, "message": text}]
        for event in additional_events or []:
            queued.append({
                "type": str(event.get("type") or "watcher"),
                "created_at": now,
                "message": str(event.get("message") or ""),
            })
        with self.pilot.lock:
            pending = getattr(runner, "watcher_event", None)
            if isinstance(pending, list):
                queued = pending + queued
            elif pending:
                # Compatibility with a pre-upgrade in-memory event, should a hot reload ever leave one behind.
                queued = [{"type": "legacy", "created_at": now, "message": str(pending)}] + queued
            runner.watcher_event = queued

    def run(self) -> None:
        threading.Thread(target=self._run_streams, daemon=True, name="watcher-streams").start()
        threading.Thread(target=self._poll_context, daemon=True, name="watcher-context").start()
        while not self.stop.wait(1.0):
            try:
                self.decide()
            except Exception as e:
                self.log(f"watcher: check failed ({type(e).__name__}: {e})")

    def start(self) -> "MarketWatcher":
        threading.Thread(target=self.run, daemon=True, name="watcher").start()
        return self


class _Discard:
    """A writer that keeps nothing: the watcher uses the recorder's stream loop for its reconnect logic only.
    It does note each reconnect, so price references from before the gap are not trusted."""

    count = 0
    VENUE = {"watch-hyperliquid": "hl", "watch-binance-book": "bn"}

    def __init__(self, book=None, log=None):
        self.book, self.log = book, log

    def write(self, rec: dict) -> None:
        if rec.get("ch") == "gap" and self.book is not None:
            venue = self.VENUE.get(rec.get("src", ""))
            if venue:
                with self.book.lock:
                    self.book.reconnected[venue] = time.time()
            if self.log:
                self.log(f"watcher: {rec.get('src')} feed dropped ({str(rec.get('why', ''))[:80]}); reconnecting")
