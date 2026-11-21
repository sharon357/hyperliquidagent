"""Shadow test of resting (post-only) entries. Logs only: it never places, changes or cancels an order.

Whenever the bot opens or adds to a position on one of `shadow_maker_coins` with a market order, this
takes the mid price the executor read just before the order (no extra request: nothing may delay a real
order), reads the spread in the background right after, then watches the mid for `shadow_maker_wait_s`
seconds and works out what a post-only order at the touch (best bid for a buy, best ask for a sell)
would have done instead:

- filled, if the mid traded through our price within the wait (a strict rule: touching it is not enough,
  because our order would sit behind the queue already there); it pays the maker fee;
- otherwise the order is cancelled and a market order is sent at the end of the wait, at the mid then
  plus half the spread seen at the start, paying the taker fee.

The saving is the difference between that and what the real market order cost (its actual fill price
plus the taker fee), both measured from the mid before the order. A study on recorded data estimated
+0.4 to +1 bp per trade on these four coins; this measures it on the bot's own trades. Results go to
the journal (`shadow_maker`) and to running totals in the risk state, shown under the risk limits.
"""

from __future__ import annotations

import threading
import time
from typing import Callable


def top_of_book(broker, coin: str, api_url: str = "https://api.hyperliquid.xyz", timeout: float = 2.0) -> tuple[float, float] | None:
    """(best bid, best ask) from whatever the broker can read, or None.

    This runs just before a real order, so it must never hold it up: the exchange read has a hard
    timeout (the SDK's own calls have none), and any failure just means no shadow record.
    """
    try:
        if getattr(broker, "info", None) is not None:
            import requests

            r = requests.post(api_url.rstrip("/") + "/info", json={"type": "l2Book", "coin": coin}, timeout=(1.0, timeout))
            r.raise_for_status()
            bids, asks = r.json()["levels"][:2]
            return float(bids[0]["px"]), float(asks[0]["px"])
        data = getattr(broker, "data", None)
        if data is not None and hasattr(data, "book_levels"):
            bids, asks = data.book_levels(coin)
            return float(bids[0][0]), float(asks[0][0])
    except Exception:
        return None
    return None


def evaluate(side: int, bid: float, ask: float, fill_px: float, mids: list[float], taker: float, maker: float) -> dict:
    """What the post-only order would have done, given the mids seen during the wait (oldest first).

    Costs are fractions of the starting mid, positive = worse for us, fees included.
    """
    mid0 = (bid + ask) / 2
    half_spread = (ask - bid) / 2
    touch = bid if side > 0 else ask
    filled = bool(mids) and (min(mids) < touch if side > 0 else max(mids) > touch)
    if filled:
        px, fee = touch, maker
    else:
        end = mids[-1] if mids else mid0
        px, fee = end + side * half_spread, taker
    shadow_cost = side * (px - mid0) / mid0 + fee
    actual_cost = side * (fill_px - mid0) / mid0 + taker
    return {"filled": filled, "shadow_px": px, "shadow_cost_bp": shadow_cost * 1e4, "actual_cost_bp": actual_cost * 1e4,
            "saved_bp": (actual_cost - shadow_cost) * 1e4}


class ShadowMaker:
    def __init__(self, settings, broker, risk, journal, sleep: Callable[[float], None] = time.sleep):
        self.s, self.broker, self.risk, self.journal = settings, broker, risk, journal
        self.sleep = sleep
        self.lock = threading.Lock()

    def applies(self, coin: str, source: str) -> bool:
        # Exits and anything urgent are never candidates: the watcher's closes, stops and banks must be immediate.
        return bool(self.s.shadow_maker) and coin in self.s.shadow_maker_coins and source not in ("watcher", "bank")

    def before(self, coin: str, side: int, mid: float | None) -> dict | None:
        """Note the decision. Uses only the mid already read for the order, so it costs no time."""
        if not mid or mid <= 0:
            return None
        return {"coin": coin, "side": side, "mid": float(mid), "t": time.time()}

    def after(self, ctx: dict, fill_px: float, usd: float, background: bool = True) -> None:
        job = lambda: self._watch(ctx, fill_px, usd)
        if background:
            threading.Thread(target=job, daemon=True, name=f"shadow-{ctx['coin']}").start()
        else:
            job()

    def _watch(self, ctx: dict, fill_px: float, usd: float) -> None:
        if "bid" not in ctx:
            # The spread right after the order stands in for the one just before it (one tick on these coins).
            top = top_of_book(self.broker, ctx["coin"], getattr(self.s, "api_url", "https://api.hyperliquid.xyz"))
            if not top or top[0] <= 0 or top[1] <= top[0]:
                return
            half = (top[1] - top[0]) / 2
            ctx = {**ctx, "bid": ctx["mid"] - half, "ask": ctx["mid"] + half}
        mids = []
        steps = max(int(self.s.shadow_maker_wait_s), 1)
        for _ in range(steps):
            self.sleep(1.0)
            try:
                m = self.broker.mids().get(ctx["coin"])
                if m:
                    mids.append(float(m))
            except Exception:
                pass
        r = evaluate(ctx["side"], ctx["bid"], ctx["ask"], fill_px, mids, self.s.taker_fee, self.s.maker_fee)
        saved_usd = r["saved_bp"] / 1e4 * abs(usd)
        with self.lock:
            st = self.risk.state
            st["shadow_n"] = int(st.get("shadow_n", 0)) + 1
            st["shadow_filled"] = int(st.get("shadow_filled", 0)) + int(r["filled"])
            st["shadow_saved_usd"] = round(float(st.get("shadow_saved_usd", 0.0)) + saved_usd, 4)
            st["shadow_saved_bp_sum"] = round(float(st.get("shadow_saved_bp_sum", 0.0)) + r["saved_bp"], 3)
            self.risk._save()
        self.journal.write("shadow_maker", coin=ctx["coin"], side=ctx["side"], usd=round(abs(usd), 2), bid=ctx["bid"], ask=ctx["ask"],
                           taker_fill_px=fill_px, wait_s=self.s.shadow_maker_wait_s, samples=len(mids),
                           **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, saved_usd=round(saved_usd, 4))
