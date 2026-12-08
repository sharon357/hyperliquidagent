"""Copy-trade scout: find Hyperliquid wallets that win consistently AND are winning right now, watch what they
open, and hand the strongest openings to the AI manager as copy signals. Everything here is code; the manager
is only woken (through the watcher's budget) for a signal worth deciding on.

- Every `copy_refresh_min` minutes the public leaderboard (about 46,000 wallets) is filtered to wallets with a
  positive day, week, month and all-time return, at least a month of history, a real account, real trading,
  no market-maker turnover and no implausible returns. The best `copy_leaders` by a consistency score are
  watched. A failed download keeps the last list; polling never stops for it.
- Every `copy_poll_s` seconds each watched wallet's positions (by size, not value) and account value are read.
  The account-value history gives its return over the last 5, 15 and 60 minutes (its "burst"); a jump of more
  than 20% between two reads is money moving in or out, not trading, and restarts that history.
- A signal is a watched wallet that is bursting (60-minute return at least `copy_min_burst_pct`) opening a
  position on one of our coins worth at least `copy_min_position_pct` of its account, or adding to one by at
  least 25% in size. Each wallet's position on a coin and side gives at most one signal until it is closed.
- Every signal goes into a ledger at our mid price, and the code scores it after 15 minutes, 1 hour and 4 hours
  net of a round trip of costs (a horizon missed by more than its own length, e.g. during downtime, is skipped
  rather than scored late). The manager sees that ledger.
- `size(wallet, coin, side)` is what a copy leg follows: the wallet's size on that side, 0 if it has none, or
  None while the data is stale.
"""

from __future__ import annotations

import copy as _copy
import json
import os
import re
import threading
import time
from collections import deque
from pathlib import Path
from typing import Callable

import requests

LEADERBOARD_URL = "https://stats-data.hyperliquid.xyz/Mainnet/leaderboard"
COPY_STRATEGIES = ("copy_long", "copy_short")
HORIZONS = ((900, "15m"), (3600, "1h"), (14400, "4h"))
ADDRESS = re.compile(r"^0x[0-9a-f]{40}$")
MAX_SIGNALS = 500


def is_address(x: str) -> bool:
    return bool(ADDRESS.match(str(x or "").strip().lower()))


def _f(x, default=0.0) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def ledger_line(ledger: dict) -> str:
    """The ledger in one log line: signals seen and, per horizon, how copying them would have done after costs."""
    parts = [f"{ledger.get('signals', 0)} signal(s)"]
    for _, lab in HORIZONS:
        h = ledger.get(lab)
        if h:
            parts.append(f"{lab}: {h['avg_net_pct']:+.3f}% avg net over {h['scored']}, {h['win_rate']:.0%} won")
    return "; ".join(parts)


def pick_leaders(rows: list[dict], s) -> list[dict]:
    """The wallets worth watching. Two pools, merged (pure function of the leaderboard rows, tested):

    - "consistent": positive day, week, month and all time, a month+ of history, real trading, no hot streak;
    - "hot_today": winning big today (`copy_hot_min_day_roi` and `copy_hot_min_day_pnl_usd`) whatever their
      record, as long as they really traded today and are not a market maker. The owner wants these too: day
      traders on a run. Whether their coin is worth holding is the manager's call, on its own data.
    """
    consistent, hot = [], []
    for r in rows:
        addr = str(r.get("ethAddress") or "").lower()
        acct = _f(r.get("accountValue"))
        if not is_address(addr) or acct < s.copy_min_account_usd:
            continue
        w = {k: v for k, v in (r.get("windowPerformances") or [])}
        if not all(k in w for k in ("day", "week", "month", "allTime")):
            continue
        roi = {k: _f(w[k].get("roi")) for k in w}
        pnl = {k: _f(w[k].get("pnl")) for k in w}
        turnover = _f(w["month"].get("vlm")) / acct if acct else 1e9
        if turnover > s.copy_max_month_turnover:
            continue  # a market maker or a high-frequency book: its positions are inventory, not views
        row = {"wallet": addr, "account_usd": round(acct), "roi_day": round(roi["day"], 4), "roi_week": round(roi["week"], 4),
               "roi_month": round(roi["month"], 4), "roi_all": round(roi["allTime"], 4), "pnl_day_usd": round(pnl["day"]),
               "pnl_month_usd": round(pnl["month"]), "turnover_month": round(turnover, 1)}
        # Hot today: a big day in dollars and in percent, from real trading today (volume at least the account).
        day_turnover = _f(w["day"].get("vlm")) / acct if acct else 0.0
        # Ranked by dollars made today, not percent: the top of a percent ranking is the most levered gamblers
        # (+40-80% days, often wiped out within hours). A day above +50% or a month below -50% is excluded.
        if (s.copy_hot_min_day_roi <= roi["day"] <= 0.5 and pnl["day"] >= s.copy_hot_min_day_pnl_usd
                and roi["month"] > -0.5 and day_turnover >= 1.0):
            hot.append({**row, "pool": "hot_today", "score": pnl["day"]})
        if min(roi["day"], roi["week"], roi["month"], roi["allTime"]) <= 0 or pnl["month"] < s.copy_min_month_pnl_usd:
            continue
        all_vlm = _f(w["allTime"].get("vlm"))
        if turnover < 2.0:
            continue  # no real trading: the "return" comes from deposits, transfers or a vault
        if roi["week"] > 1.0 or roi["month"] > 3.0:
            continue  # +100% a week / +300% a month is a hot streak (or ROI distorted by deposits), not consistency
        if all_vlm <= 1.2 * _f(w["month"].get("vlm")) or abs(roi["allTime"] - roi["month"]) < 1e-9:
            continue  # less than about a month of history: there is no record to be consistent over
        consistent.append({**row, "pool": "consistent", "score": min(roi["week"], roi["month"] / 4) + 0.25 * roi["day"]})
    consistent.sort(key=lambda x: -x["score"])
    hot.sort(key=lambda x: -x["score"])
    out, seen = [], set()
    for x in consistent[: s.copy_leaders] + hot[: s.copy_hot_leaders]:
        if x["wallet"] not in seen:
            seen.add(x["wallet"])
            out.append(x)
    return out


def score_signal(sig: dict, px_now: float, round_trip_pct: float) -> float:
    """Net return in percent of copying `sig` from its price until `px_now`, after a round trip of costs."""
    side = 1 if sig["side"] == "long" else -1
    return round(side * (px_now / sig["px"] - 1) * 100 - round_trip_pct, 3)


class CopyScout:
    def __init__(self, settings, pilot=None, log: Callable[[str], None] = print, session=None):
        self.s = settings
        self.pilot = pilot
        self.log = log
        self.http = session or requests.Session()
        self.path = Path(settings.state_dir) / "copy_state.json"
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.leaders: list[dict] = []
        self.leaders_at = 0.0
        self.positions: dict[str, dict] = {}  # wallet -> {coin: {"side","sz","usd","entry","lev"}}
        self.seen_at: dict[str, float] = {}  # wallet -> when its positions were last read successfully
        self.values: dict[str, deque] = {}  # wallet -> (t, account value)
        self.accounts: dict[str, float] = {}  # wallet -> live account value
        self.gross: dict[str, float] = {}  # wallet -> live gross leverage (all positions / account)
        self.signalled: set[str] = set()  # wallet|coin|side positions that already gave a signal
        self.signals: list[dict] = []  # the ledger, newest last
        self.pending: list[dict] = []  # signals not yet handed to the watcher
        self.started_at = time.time()  # copy legs count blindness from here, not from before a restart
        self._load()

    # ------------------------------------------------------------------ persistence
    def _load(self) -> None:
        try:
            d = json.loads(self.path.read_text(encoding="utf-8"))
            self.leaders = [x for x in d.get("leaders", []) if is_address(x.get("wallet"))]
            self.signals = d.get("signals", [])[-MAX_SIGNALS:]
            self.signalled = set(d.get("signalled", []))
        except Exception:
            pass

    def _save(self) -> None:
        with self.lock:
            d = json.dumps({"leaders": self.leaders, "signals": self.signals[-MAX_SIGNALS:], "signalled": sorted(self.signalled),
                            "saved": time.time()})
        tmp = self.path.with_name(f"{self.path.name}.{os.getpid()}.tmp")
        try:
            tmp.write_text(d, encoding="utf-8")
            os.replace(tmp, self.path)
        except Exception:
            pass

    # ------------------------------------------------------------------ data
    def _info(self, body: dict):
        r = self.http.post(self.s.api_url.rstrip("/") + "/info", json=body, timeout=(5, 10))
        r.raise_for_status()
        return r.json()

    def refresh_leaders(self) -> None:
        r = self.http.get(LEADERBOARD_URL, timeout=(10, 30))
        r.raise_for_status()
        rows = r.json()
        rows = rows.get("leaderboardRows", rows) if isinstance(rows, dict) else rows
        leaders = pick_leaders(rows, self.s)
        del rows, r
        with self.lock:
            self.leaders, self.leaders_at = leaders, time.time()
        hot = sum(1 for x in leaders if x.get("pool") == "hot_today")
        self.log(f"copy: watching {len(leaders) - hot} consistent winners and {hot} wallets winning big today")

    def watched(self) -> list[str]:
        """The leaders plus any wallet a copy leg in the playbook follows (kept even if it drops off the list)."""
        with self.lock:
            wallets = [x["wallet"] for x in self.leaders]
        try:
            from .auto import load_playbook

            for a in (load_playbook(self.s) or {}).get("allocations", []):
                w = str((a.get("params") or {}).get("wallet") or "").lower()
                if a.get("strategy") in COPY_STRATEGIES and is_address(w) and w not in wallets:
                    wallets.append(w)
        except Exception:
            pass
        return wallets

    def mids(self) -> dict:
        return {k: _f(v) for k, v in self._info({"type": "allMids"}).items()}

    def poll(self, now: float | None = None, mids: dict | None = None) -> list[dict]:
        """Read every watched wallet once; return the new signals."""
        from .data import norm_coin

        now = now or time.time()
        mids = mids if mids is not None else self.mids()
        coins = set(self.s.coins)
        with self.lock:
            info = {x["wallet"]: x for x in self.leaders}
        new = []
        for wallet in self.watched():
            try:
                st = self._info({"type": "clearinghouseState", "user": wallet})
            except Exception:
                continue  # this wallet's data is stale until the next read
            acct = _f((st.get("marginSummary") or {}).get("accountValue"))
            pos = {}
            for p in st.get("assetPositions", []):
                p = p.get("position", {})
                coin, szi = norm_coin(str(p.get("coin", ""))), _f(p.get("szi"))
                if not szi:
                    continue
                usd = abs(szi) * _f(mids.get(coin) or p.get("entryPx"))
                pos[coin] = {"side": "long" if szi > 0 else "short", "sz": abs(szi), "usd": round(usd), "entry": _f(p.get("entryPx")),
                             "lev": round(usd / acct, 2) if acct else None}
            gross = sum(p["usd"] for p in pos.values()) / acct if acct else 0.0
            hist = self.values.setdefault(wallet, deque(maxlen=120))
            if acct > 0:
                if hist and abs(acct / hist[-1][1] - 1) > 0.20:
                    hist.clear()  # money moved in or out: not a trading gain, so restart the history
                hist.append((now, acct))
            burst = {lab: self._ret(hist, sec, now) for sec, lab in ((300, "5m"), (900, "15m"), (3600, "60m"))}
            with self.lock:
                before = self.positions.get(wallet)
                self.positions[wallet], self.seen_at[wallet] = pos, now
                self.accounts[wallet], self.gross[wallet] = acct, gross
                # a position that is closed (or flipped) may signal again next time it is opened
                self.signalled = {k for k in self.signalled if not k.startswith(wallet + "|")
                                  or pos.get(k.split("|")[1], {}).get("side") == k.split("|")[2]}
            if before is None or wallet not in info:
                continue  # first look at this wallet, or one we only follow for an open copy leg: nothing is "new"
            hot = burst["60m"]
            if hot is None or hot < self.s.copy_min_burst_pct:
                continue  # not winning over the last hour (or no clean hour of history yet)
            if gross > self.s.copy_max_wallet_leverage:
                continue  # a book this levered is a gamble one move from liquidation, not a view worth copying
            for coin, p in pos.items():
                if coin not in coins or not mids.get(coin):
                    continue
                key = f"{wallet}|{coin}|{p['side']}"
                prev = before.get(coin)
                opened = prev is None or prev["side"] != p["side"]
                added = not opened and p["sz"] >= 1.25 * max(prev.get("sz", 0.0), 1e-12)  # by size: a price move is not an add
                if not (opened or added) or key in self.signalled or not acct or p["usd"] < self.s.copy_min_position_pct / 100 * acct:
                    continue
                with self.lock:
                    agree = sum(1 for w, ps in self.positions.items() if w in info and w != wallet and ps.get(coin, {}).get("side") == p["side"])
                    self.signalled.add(key)
                new.append({
                    "id": f"{key}|{int(now)}", "time": now, "wallet": wallet, "coin": coin, "side": p["side"], "px": mids[coin],
                    "their_usd": p["usd"], "their_leverage": p["lev"], "their_entry": p["entry"], "action": "opened" if opened else "added",
                    "burst_pct": {k: v for k, v in burst.items() if v is not None},
                    "track": {k: info[wallet][k] for k in ("account_usd", "roi_day", "roi_week", "roi_month", "roi_all", "pnl_month_usd")},
                    "other_leaders_on_this_side": agree, "scores": {}})
        with self.lock:
            self.signals.extend(new)
            self.signals = self.signals[-MAX_SIGNALS:]
            if not self.s.copy_score_only:
                self.pending.extend(new)  # score-only: signals go in the ledger, never to the manager
            self._score(mids, now)
        return new

    @staticmethod
    def _ret(hist, sec: float, now: float) -> float | None:
        past = [v for t, v in hist if t <= now - sec + 30]
        if not past or not hist:
            return None
        return round((hist[-1][1] / past[-1] - 1) * 100, 3)

    def _score(self, mids: dict, now: float) -> None:
        rt = 2 * (self.s.taker_fee + self.s.slippage_bps / 1e4) * 100
        for sig in self.signals:
            if len(sig["scores"]) == len(HORIZONS):
                continue
            for sec, lab in HORIZONS:
                if lab in sig["scores"] or now - sig["time"] < sec:
                    continue
                if now - sig["time"] > 2 * sec + 300:
                    sig["scores"][lab] = None  # missed (downtime): a late price would not be this horizon's result
                elif mids.get(sig["coin"]):
                    sig["scores"][lab] = score_signal(sig, mids[sig["coin"]], rt)

    # ------------------------------------------------------------------ what others read
    def size(self, wallet: str, coin: str, side: int, now: float | None = None) -> float | None:
        """`wallet`'s size on `side` (+1 long / -1 short) of `coin`: 0 if it has none, None if its data is stale."""
        now = now or time.time()
        wallet = wallet.lower()
        with self.lock:
            seen = self.seen_at.get(wallet)
            pos = self.positions.get(wallet)
        if seen is None or pos is None or now - seen > max(5 * self.s.copy_poll_s, 300):
            return None
        p = pos.get(coin)
        return float(p["sz"]) if p and p["side"] == ("long" if side > 0 else "short") else 0.0

    def ledger(self) -> dict:
        """Signals so far and how copying them would have done, net of costs, per horizon."""
        with self.lock:
            sigs = _copy.deepcopy(self.signals)
        out = {"signals": len(sigs)}
        for _, lab in HORIZONS:
            xs = [x["scores"][lab] for x in sigs if x.get("scores", {}).get(lab) is not None]
            if xs:
                out[lab] = {"scored": len(xs), "avg_net_pct": round(sum(xs) / len(xs), 3), "win_rate": round(sum(1 for x in xs if x > 0) / len(xs), 2)}
        out["note"] = "scores assume a fill at our mid when the signal was seen: real copies fill a little later and worse"
        return out

    def roster(self, limit: int = 8) -> list[dict]:
        """What the watched winners hold right now on our coins, strongest first: per coin and side, how many hold
        it, their combined size, and the best wallet to follow (the one having the best day, with a real position).
        This is what lets copying start at once, without waiting for a fresh opening."""
        with self.lock:
            info = {x["wallet"]: x for x in self.leaders}
            positions = _copy.deepcopy(self.positions)
            accounts, gross = dict(self.accounts), dict(self.gross)
        groups: dict[tuple, dict] = {}
        for wallet, ps in positions.items():
            lead = info.get(wallet)
            if not lead or gross.get(wallet, 0.0) > self.s.copy_max_wallet_leverage:
                continue  # not a leader, or a book levered past the point where its positions are worth following
            acct = accounts.get(wallet) or lead.get("account_usd") or 0.0
            for coin, p in ps.items():
                if coin not in self.s.coins:
                    continue
                share = p["usd"] / acct * 100 if acct else 0.0
                if share < self.s.copy_min_position_pct / 2:
                    continue  # a token position is not a view
                g = groups.setdefault((coin, p["side"]), {"coin": coin, "side": p["side"], "holders": 0, "their_total_usd": 0, "wallets": []})
                g["holders"] += 1
                g["their_total_usd"] += p["usd"]
                g["wallets"].append({"wallet": wallet, "pool": lead.get("pool"), "roi_day": lead.get("roi_day"), "pnl_day_usd": lead.get("pnl_day_usd"),
                                     "roi_month": lead.get("roi_month"), "position_usd": p["usd"], "share_of_account_pct": round(share, 1),
                                     "leverage": p["lev"], "wallet_gross_leverage": round(gross.get(wallet, 0.0), 1), "entry": p["entry"]})
        out = []
        for g in groups.values():
            g["wallets"].sort(key=lambda x: -(x.get("pnl_day_usd") or 0))
            g["best_wallet_to_follow"] = g["wallets"][0]["wallet"]
            g["wallets"] = g["wallets"][:4]
            out.append(g)
        out.sort(key=lambda g: (-g["holders"], -g["their_total_usd"]))
        return out[:limit]

    def take_pending(self) -> list[dict]:
        with self.lock:
            out, self.pending = self.pending, []
        return out

    def summary(self, recent_s: float = 7200) -> dict:
        now = time.time()
        with self.lock:
            recent = _copy.deepcopy([x for x in self.signals if now - x["time"] <= recent_s][-15:])
            leaders = _copy.deepcopy(self.leaders[:10])
            stale = sorted(w for w, t in self.seen_at.items() if now - t > max(5 * self.s.copy_poll_s, 300))
            watched = len(self.leaders)
        return {"leaders_watched": watched, "top_leaders": leaders, "roster_now": self.roster(), "recent_signals": recent,
                "ledger": self.ledger(), "stale_wallets": stale[:10],
                "note": "a signal = a consistently winning wallet that is also up in the last hour opening (or adding 25%+ to) a "
                        "position on one of our coins; ledger = what copying every signal at our mid would have made after a "
                        "round trip of costs. Copy one with strategy copy_long/copy_short and copy_wallet: it enters while the "
                        "wallet holds, exits once the wallet has cut below 30% of its largest size, and then stays out until "
                        "you write it again."}

    # ------------------------------------------------------------------ loop
    def run(self) -> None:
        first = True
        while not self.stop.is_set():
            # On start-up, read the wallets (the saved list and any copy legs) before the slow leaderboard download.
            if (not first or not self.leaders) and time.time() - self.leaders_at > self.s.copy_refresh_min * 60:
                try:
                    self.refresh_leaders()
                except Exception as e:
                    # Keep polling the last list (also the one saved before a restart); retry in 10 minutes.
                    self.leaders_at = time.time() - self.s.copy_refresh_min * 60 + 600
                    self.log(f"copy: leaderboard refresh failed ({type(e).__name__}: {str(e)[:120]}); keeping {len(self.leaders)} leaders")
            try:
                new = self.poll()
                if new:
                    self.log(f"copy: {len(new)} new signal(s): " + "; ".join(f"{x['wallet'][:8]} {x['action']} {x['coin']} {x['side']}" for x in new))
                self._save()
            except Exception as e:
                self.log(f"copy: scan failed ({type(e).__name__}: {str(e)[:150]})")
            if first and self.leaders and time.time() - self.leaders_at > self.s.copy_refresh_min * 60:
                first = False
                continue  # now refresh the list, without waiting a whole poll interval
            first = False
            if self.s.copy_score_only and time.time() - getattr(self, "_ledger_logged", 0.0) >= 3600:
                self._ledger_logged = time.time()
                self.log("copy ledger (score only): " + ledger_line(self.ledger()))
            self.stop.wait(self.s.copy_poll_s)

    def start(self) -> "CopyScout":
        threading.Thread(target=self.run, daemon=True, name="copy-scout").start()
        return self
