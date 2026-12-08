"""Hard risk limits and order execution.

Everything that trades (the LLM agent, the strategy runner, the CLI) goes through
`Executor.set_target`. The limits here are plain code: the agent cannot talk its
way past them.
"""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from .config import Settings
from .exchange import AccountState, Broker


_STATE_LOCK = threading.Lock()


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


# The AI manager may move the risk limits, but only inside these outer bounds. They are
# deliberately not adjustable by the model: text it reads from the internet could try to
# talk it into switching protection off, and this is what still stands if that works.
LIMIT_BOUNDS = {
    "max_leverage": (1.0, 20.0),
    "max_position_pct": (50.0, 2000.0),
    "max_alt_position_pct": (25.0, 2000.0),
    "max_daily_loss_pct": (2.0, 50.0),
    "max_drawdown_pct": (5.0, 80.0),
    "max_trades_per_day": (5, 100),
    "max_stop_loss_pct": (2.0, 50.0),
}


def _overrides_path(settings: Settings) -> Path:
    return Path(settings.state_dir) / "risk_overrides.json"


def apply_limit_overrides(settings: Settings) -> dict:
    """Load limits the AI manager set earlier onto the live settings. Returns what was applied."""
    p = _overrides_path(settings)
    if not settings.ai_sets_limits or not p.is_file():
        return {}
    saved = json.loads(p.read_text(encoding="utf-8"))
    for key, value in saved.get("limits", {}).items():
        if key in LIMIT_BOUNDS or key == "require_stop":
            setattr(settings, key, value)
    return saved


def set_limit_overrides(settings: Settings, requested: dict, rationale: str = "") -> dict:
    """Change risk limits at the AI manager's request, clamped to LIMIT_BOUNDS."""
    if not settings.ai_sets_limits:
        return {"error": "the owner has fixed the risk limits (HL_AI_SETS_LIMITS is off)"}
    applied, notes = {}, []
    for key, (lo, hi) in LIMIT_BOUNDS.items():
        if requested.get(key) in (None, "", 0):
            continue
        try:
            value = float(requested[key])
        except (TypeError, ValueError):
            notes.append(f"{key}: not a number, ignored")
            continue
        clamped = min(max(value, lo), hi)
        if clamped != value:
            notes.append(f"{key}: {value:g} is outside the allowed range, set to {clamped:g}")
        applied[key] = int(clamped) if isinstance(lo, int) else clamped
    if isinstance(requested.get("require_stop"), bool):
        applied["require_stop"] = requested["require_stop"]
    for key, value in applied.items():
        setattr(settings, key, value)
    p = _overrides_path(settings)
    saved = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {"limits": {}}
    saved["limits"].update(applied)
    saved.update(updated=utc_now().isoformat(timespec="seconds"), rationale=str(rationale)[:800])
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(saved, indent=2), encoding="utf-8")
    return {"status": "saved", "applied": applied, "notes": notes, "outer_bounds": LIMIT_BOUNDS}


class AICostLedger:
    """Running total of what the LLM has cost, kept next to the account it trades."""

    def __init__(self, settings: Settings):
        self.s = settings
        self.path = Path(settings.state_dir) / "llm_usage.json"

    def load(self) -> dict:
        if self.path.is_file():
            try:
                return json.loads(self.path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError):
                self.path.replace(self.path.with_name(self.path.name + ".corrupt"))
        return {"calls": 0, "cycles": 0, "prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0}

    def peak(self, when: datetime | None = None) -> bool:
        """Whether `when` (default now) falls in the provider's peak-price window: weekdays, UTC hours in `llm_peak_hours`."""
        when = when or utc_now()
        if when.weekday() >= 5:
            return False
        for part in str(self.s.llm_peak_hours or "").split(","):
            try:
                a, b = (int(x) for x in part.split("-"))
            except ValueError:
                continue
            if a <= when.hour < b:
                return True
        return False

    def rate(self, when: datetime | None = None) -> float:
        """Multiplier on the configured (peak) prices: 1 at peak, `llm_offpeak_factor` otherwise."""
        return 1.0 if self.peak(when) else self.s.llm_offpeak_factor

    def price(self, prompt: int, cached: int, completion: int, when: datetime | None = None) -> float:
        s = self.s
        fresh = max(prompt - cached, 0)
        full = (fresh * s.llm_price_input + cached * s.llm_price_input_cached + completion * s.llm_price_output) / 1e6
        return full * self.rate(when)

    def expected_cycle_cost(self, when: datetime | None = None) -> float:
        """What the next decision cycle will probably cost: the median of the recent ones at peak rates, priced for `when`."""
        recent = self.load().get("recent_peak_costs") or []
        base = sorted(recent)[len(recent) // 2] if recent else 0.12
        return base * self.rate(when)

    def add(self, prompt: int, cached: int, completion: int, calls: int) -> float:
        """Record one decision cycle's usage. Returns that cycle's cost in USD."""
        cost = self.price(prompt, cached, completion)
        d = self.load()
        at_peak = cost / max(self.rate(), 1e-9)
        d["recent_peak_costs"] = ((d.get("recent_peak_costs") or []) + [round(at_peak, 5)])[-20:]
        d["calls"] += calls
        d["cycles"] += 1
        d["prompt_tokens"] += prompt
        d["cached_tokens"] += cached
        d["completion_tokens"] += completion
        d["cost_usd"] = round(d["cost_usd"] + cost, 6)
        with _STATE_LOCK:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_name(self.path.name + ".tmp")
            tmp.write_text(json.dumps(d, indent=2), encoding="utf-8")
            os.replace(tmp, self.path)
        return cost

    def total(self) -> float:
        return float(self.load()["cost_usd"])


class Journal:
    """Append-only JSONL log of decisions and trades."""

    def __init__(self, state_dir: Path):
        self.path = Path(state_dir) / "journal.jsonl"

    def write(self, kind: str, **fields) -> dict:
        rec = {"time": utc_now().isoformat(timespec="seconds"), "kind": kind, **fields}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, default=str) + "\n")
        return rec

    def tail(self, n: int = 20, kind: str | None = None) -> list[dict]:
        if not self.path.is_file():
            return []
        out = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if kind is None or rec.get("kind") == kind:
                out.append(rec)
        return out[-n:]


@dataclass
class RiskDecision:
    approved: bool
    target_usd: float
    notes: list[str] = field(default_factory=list)


class RiskManager:
    def __init__(self, settings: Settings):
        self.s = settings
        self.path = Path(settings.state_dir) / "risk_state.json"
        self.state = self._load()
        apply_limit_overrides(settings)

    def _load(self) -> dict:
        if self.path.is_file():
            try:
                return json.loads(self.path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError):
                # A file cut short by an old non-atomic write: keep a copy and start the counters fresh
                # rather than refusing to start (which left the bot down on every restart attempt).
                self.path.replace(self.path.with_name(self.path.name + ".corrupt"))
        return {"day": "", "day_start_equity": 0.0, "high_water_mark": 0.0, "trades_today": 0, "halted": False, "halt_reason": "", "baseline_equity": 0.0}

    def _save(self) -> None:
        # Several threads save the risk state (the trading loop, the shadow test): one at a time, and
        # atomically, so a restart in the middle of a write cannot leave half a file behind.
        with _STATE_LOCK:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_name(self.path.name + ".tmp")
            tmp.write_text(json.dumps(self.state, indent=2, default=str), encoding="utf-8")
            os.replace(tmp, self.path)

    def update(self, equity: float, net_deposits: float | None = None) -> None:
        """Roll the daily counters and trip the kill switch on a drawdown breach.

        `net_deposits` (live accounts) is everything paid in minus everything taken out.
        When it changes, the day's starting balance and the high-water mark move by the
        same amount, so a deposit is not read as profit and a withdrawal is not read as a loss.
        """
        if net_deposits is not None:
            if "net_deposits" not in self.state:
                # First time this account is tracked with deposits: restart the reference points here.
                self.state.update(net_deposits=net_deposits, day_start_equity=equity)
                self.state["high_water_mark"] = max(self.state.get("high_water_mark", 0.0), equity)
            elif abs(net_deposits - self.state["net_deposits"]) > 1e-6:
                moved = net_deposits - self.state["net_deposits"]
                self.state["net_deposits"] = net_deposits
                self.state["day_start_equity"] = max(self.state["day_start_equity"] + moved, 0.0)
                jump = self.state.pop("unexplained_jump", None)
                if jump and moved > 0 and jump["amount"] >= 0.8 * moved and time.time() - jump["time"] < 900:
                    # The balance showed this deposit before the ledger did, and the high-water mark
                    # already rose with it. Shifting it again would count the deposit twice and read
                    # as a huge drawdown, so rebuild it from where it stood before the money arrived.
                    self.state["high_water_mark"] = max(jump["hwm_before"] + moved, 0.0)
                else:
                    self.state["high_water_mark"] = max(self.state["high_water_mark"] + moved, 0.0)
            else:
                last = self.state.get("last_equity")
                if last and equity - last > 0.05 * last:
                    # Up more than 5% between two looks with no deposit on the ledger: remember where
                    # the high-water mark stood, in case this turns out to be a deposit reported late.
                    self.state["unexplained_jump"] = {"amount": equity - last, "time": time.time(), "hwm_before": self.state["high_water_mark"]}
        today = utc_now().strftime("%Y-%m-%d")
        if not self.state.get("baseline_equity") and equity > 0:
            # Equity when the bot first saw the account: the starting point for profit and loss.
            self.state.update(baseline_equity=equity, baseline_time=utc_now().isoformat(timespec="seconds"))
        if self.state["day"] != today:
            self.state.update(day=today, day_start_equity=equity, trades_today=0)
        if equity > self.state["high_water_mark"]:
            self.state["high_water_mark"] = equity
        hwm = self.state["high_water_mark"]
        if hwm > 0 and not self.state["halted"]:
            dd = (1 - equity / hwm) * 100
            if dd >= self.s.max_drawdown_pct:
                self.halt(f"drawdown {dd:.1f}% from the high-water mark reached the {self.s.max_drawdown_pct}% limit")
        self.state["last_equity"] = equity
        self._save()

    def halt(self, reason: str) -> None:
        self.state.update(halted=True, halt_reason=reason)
        self._save()

    def resume(self, equity: float | None = None) -> None:
        self.state.update(halted=False, halt_reason="")
        if equity is not None:
            self.state["high_water_mark"] = equity  # restart drawdown tracking from here
        self._save()

    def pnl(self, equity: float, net_deposits: float | None = None) -> dict:
        """Profit and loss, before and after the LLM bill.

        With `net_deposits` (live accounts) profit is equity minus everything paid in,
        so topping up the account is not mistaken for a gain.
        """
        base = net_deposits if net_deposits else (self.state.get("baseline_equity") or equity)
        gross = equity - base
        ai = AICostLedger(self.s).total()
        net = gross - ai
        return {
            "since": self.state.get("baseline_time", ""),
            "starting_equity_usd": round(base, 2),
            "trading_pnl_usd": round(gross, 2),
            "ai_cost_usd": round(ai, 4),
            "net_pnl_usd": round(net, 2),
            "net_return_pct": round(net / base * 100, 3) if base else 0.0,
            "note": "trading PnL already includes fees, slippage and funding; deposits or withdrawals after the start distort it",
        }

    def daily_pnl_pct(self, equity: float) -> float:
        start = self.state["day_start_equity"]
        return (equity / start - 1) * 100 if start > 0 else 0.0

    def record_trade(self) -> None:
        self.state["trades_today"] += 1
        self._save()

    def status(self, equity: float) -> dict:
        hwm = self.state["high_water_mark"]
        return {
            "halted": self.state["halted"],
            "halt_reason": self.state["halt_reason"],
            "daily_pnl_pct": round(self.daily_pnl_pct(equity), 2),
            "drawdown_pct": round((1 - equity / hwm) * 100, 2) if hwm > 0 else 0.0,
            "trades_today": self.state["trades_today"],
            "limits": self.limits(),
        }

    def limits(self) -> dict:
        s = self.s
        return {
            "allowed_coins": s.coins,
            "max_leverage": s.max_leverage,
            "max_position_pct_of_equity": s.max_position_pct,
            "max_position_pct_for_non_core_coins": min(s.max_position_pct, s.max_alt_position_pct),
            "core_coins": s.core_coins or s.coins,
            "max_daily_loss_pct": s.max_daily_loss_pct,
            "max_drawdown_pct": s.max_drawdown_pct,
            "max_trades_per_day": s.max_trades_per_day,
            "min_order_usd": s.min_order_usd,
            "max_stop_loss_pct": s.max_stop_loss_pct,
            "max_loss_per_trade_pct_of_equity": (
                f"{s.max_risk_per_trade_pct:g}% (owner-fixed): each coin's position is shrunk so hitting its stop, with fees, "
                f"loses at most this; a {s.default_stop_loss_pct:g}% stop allows about "
                f"{s.max_risk_per_trade_pct / (s.default_stop_loss_pct + 2 * (s.taker_fee + s.slippage_bps / 1e4) * 100):.2f}x equity, "
                "so a tighter stop buys a bigger position"
                if s.max_risk_per_trade_pct > 0
                else "none"
            ),
            "stop_loss_required": s.require_stop,
            "default_trailing": (
                f"trail and break-even at {s.default_trail_mult:g}x the stop distance unless a trade sets its own"
                if s.default_trail_mult > 0
                else "none unless a trade sets its own"
            ),
            "owner_profit_target": (
                f"{s.profit_target_pct:g}% of the account per day, banked: each time the account has gained "
                f"{s.profit_target_pct:g}% since the last bank the engine "
                + (
                    "closes every position, then calls you to rebuild from flat"
                    if s.bank_fraction >= 1
                    else f"closes {s.bank_fraction:.0%} of every position, moves the stops on what is left to break-even where it can, and calls you to redeploy the freed capital"
                )
                if s.profit_target_pct > 0
                else "none"
            ),
            "day_trading_sleeve": (
                f"allocations on {', '.join(s.day_intervals)} candles form the day-trading sleeve; the engine switches the whole sleeve off until the next UTC day once it has "
                + " or ".join(
                    x
                    for x in (
                        f"made {s.day_target_pct:g}% of the account" if s.day_target_pct > 0 else "",
                        f"lost {s.day_stop_pct:g}% of the account" if s.day_stop_pct > 0 else "",
                    )
                    if x
                )
                if s.day_intervals and (s.day_target_pct > 0 or s.day_stop_pct > 0)
                else (f"allocations on {', '.join(s.day_intervals)} candles" if s.day_intervals else "none")
            ),
            "owner_trailing_cap": (
                f"every position trails at most {s.max_trail_pct:g}% behind its best price and moves to break-even "
                f"once {s.max_trail_pct:g}% in profit at the latest; a trade may set tighter values, never wider or off"
                if s.max_trail_pct > 0
                else "none"
            ),
            "limits_set_by": "the AI manager, inside fixed outer bounds" if s.ai_sets_limits else "the owner (fixed: the AI manager cannot change them)",
            "shadow_maker": (
                f"post-only entries on {', '.join(s.shadow_maker_coins)} would have saved ${float(self.state.get('shadow_saved_usd', 0.0)):.2f} "
                f"over {int(self.state.get('shadow_n', 0))} trades ({int(self.state.get('shadow_filled', 0))} would have filled within {s.shadow_maker_wait_s:g}s); "
                "log only, no orders"
                if s.shadow_maker
                else "off"
            ),
            "rebalance_band": f"resizes smaller than {s.rebalance_band:.0%} of the position are skipped; fees saved so far ${float(self.state.get('band_fees_saved_usd', 0.0)):.2f} over {int(self.state.get('band_skips', 0))} skips",
            "autopilot_exposure_multiplier": s.exposure_multiplier,
        }

    def risk_cap_usd(self, equity: float, stop_pct: float | None) -> float | None:
        """Largest notional whose stop-out loses at most `max_risk_per_trade_pct` of equity (None = no cap).

        The loss at the stop is the stop distance plus a round trip of fees and slippage. A position with no
        stop is treated as if its stop were at the widest one allowed."""
        s = self.s
        if s.max_risk_per_trade_pct <= 0 or equity <= 0:
            return None
        stop = stop_pct if stop_pct and stop_pct > 0 else s.max_stop_loss_pct
        round_trip = 2 * (s.taker_fee + s.slippage_bps / 1e4) * 100
        return equity * s.max_risk_per_trade_pct / (stop + round_trip)

    def check(self, coin: str, target_usd: float, account: AccountState, stop_pct: float | None = None) -> RiskDecision:
        """Approve, shrink or reject a requested position (signed USD notional).

        `stop_pct` is the stop distance the position will carry, used for the per-trade loss cap."""
        s = self.s
        notes: list[str] = []
        equity = account.equity
        cur = account.positions[coin].notional if coin in account.positions else 0.0
        reducing = abs(target_usd) <= abs(cur) and (target_usd == 0 or (target_usd > 0) == (cur > 0))
        if reducing:
            return RiskDecision(True, target_usd, ["risk-reducing: always allowed"])
        if coin not in s.coins:
            return RiskDecision(False, cur, [f"{coin} is not in the allowed coins {s.coins}"])
        if self.state["halted"]:
            return RiskDecision(False, cur, [f"trading is halted: {self.state['halt_reason']}"])
        if equity <= 0:
            return RiskDecision(False, cur, ["account equity is zero"])
        if self.daily_pnl_pct(equity) <= -s.max_daily_loss_pct:
            return RiskDecision(False, cur, [f"daily loss limit of {s.max_daily_loss_pct}% reached; only reductions allowed today"])
        if self.state["trades_today"] >= s.max_trades_per_day:
            return RiskDecision(False, cur, [f"daily trade limit of {s.max_trades_per_day} reached"])

        sign = 1 if target_usd > 0 else -1
        size = abs(target_usd)
        cap_pct = s.max_position_pct
        if s.core_coins and coin not in s.core_coins:
            cap_pct = min(cap_pct, s.max_alt_position_pct)  # smaller, thinner coins get a tighter cap
        per_coin_cap = equity * cap_pct / 100
        if size > per_coin_cap:
            notes.append(f"clamped to the per-coin cap of ${per_coin_cap:,.0f}")
            size = per_coin_cap
        risk_cap = self.risk_cap_usd(equity, stop_pct)
        if risk_cap is not None and size > risk_cap:
            notes.append(
                f"clamped to ${risk_cap:,.0f} so a stop-out at {stop_pct or s.max_stop_loss_pct:g}% loses at most "
                f"{s.max_risk_per_trade_pct:g}% of equity"
            )
            size = risk_cap
            if size <= abs(cur) and (target_usd > 0) == (cur > 0) and cur != 0:
                # Already at or above the cap on this side: hold, never force a trim through an "increase".
                return RiskDecision(True, cur, notes)
        other = account.gross_exposure - abs(cur)
        gross_cap = equity * s.max_leverage - other
        if size > gross_cap:
            notes.append(f"clamped to keep total leverage at or below {s.max_leverage}x")
            size = max(gross_cap, 0.0)
        if size < s.min_order_usd:
            return RiskDecision(False, cur, notes + ["nothing left to trade after applying limits"])
        return RiskDecision(True, sign * size, notes)


def mid_for_cap(broker: Broker, coin: str) -> float | None:
    try:
        return float(broker.mids().get(coin) or 0) or None
    except Exception:
        return None


class Executor:
    """Moves a coin's position to a target notional, subject to the risk manager."""

    def __init__(self, settings: Settings, broker: Broker, risk: RiskManager, journal: Journal, dry_run: bool = False):
        self.s = settings
        self.broker = broker
        self.risk = risk
        self.journal = journal
        self.dry_run = dry_run
        from .shadow import ShadowMaker

        self.shadow = ShadowMaker(settings, broker, risk, journal)

    def _note_band_skip(self, coin: str, target: float, delta: float) -> None:
        """Count the fees a skipped resize saved (inside the no-trade band). Each new target counts once,
        not every tick it is re-checked."""
        seen = self.__dict__.setdefault("_band_seen", {})
        key = round(target, 0)
        if seen.get(coin) == key:
            return
        seen[coin] = key
        saved = abs(delta) * (self.s.taker_fee + self.s.slippage_bps / 1e4)
        st = self.risk.state
        st["band_skips"] = int(st.get("band_skips", 0)) + 1
        st["band_fees_saved_usd"] = round(float(st.get("band_fees_saved_usd", 0.0)) + saved, 4)
        self.risk._save()
        self.journal.write("band_skip", coin=coin, target_usd=round(target, 2), skipped_usd=round(delta, 2), fee_saved_usd=round(saved, 4), band=self.s.rebalance_band)

    def _deposits(self) -> float | None:
        return getattr(self.broker, "net_deposits", lambda: None)()

    def account(self) -> AccountState:
        acct = self.broker.account()
        deposits = self._deposits()
        last = self.risk.state.get("last_equity")
        if deposits is not None and last and abs(acct.equity - last) > 0.05 * last and hasattr(self.broker, "_deposit_cache"):
            # A move this size between two looks is more likely money going in or out than trading:
            # read the ledger again now instead of trusting a figure cached up to a minute ago.
            self.broker._deposit_cache = None
            deposits = self._deposits()
        self.risk.update(acct.equity, deposits)
        return acct

    def pnl_report(self, equity: float) -> dict:
        return self.risk.pnl(equity, self._deposits())

    def set_target(
        self,
        coin: str,
        target_usd: float,
        stop_loss_pct: float | None = None,
        take_profit_pct: float | None = None,
        source: str = "manual",
        reason: str = "",
        refresh_protection: bool = True,
    ) -> dict:
        """Trade so that `coin` holds `target_usd` of signed notional.

        Stop-loss and take-profit are percentages from the current mark price.
        """
        from .data import norm_coin

        coin = norm_coin(coin)
        coin = next((c for c in self.s.coins if c.lower() == coin.lower()), coin)  # "KPEPE" from anywhere still means kPEPE
        s = self.s
        acct = self.account()
        cur = acct.positions[coin].notional if coin in acct.positions else 0.0
        result: dict = {"coin": coin, "requested_target_usd": round(target_usd, 2), "current_usd": round(cur, 2)}

        # A trade that only shrinks the position without naming a stop (a partial bank, a trim) keeps the
        # levels already on the exchange instead of falling back to the default stop and dropping the target.
        keep_levels = None
        same_side_smaller = cur != 0 and target_usd != 0 and (cur > 0) == (target_usd > 0) and abs(target_usd) < abs(cur)
        if same_side_smaller and (not stop_loss_pct or stop_loss_pct <= 0):
            prot = self.broker.get_protection(coin)
            if prot.get("stop_px"):
                keep_levels = prot
        if target_usd != 0 and keep_levels is None:
            if not stop_loss_pct or stop_loss_pct <= 0:
                if s.require_stop:
                    stop_loss_pct = s.default_stop_loss_pct
                    result["note_stop"] = f"no stop given, using the default {stop_loss_pct}%"
                else:
                    stop_loss_pct = None
                    result["note_stop"] = "no stop-loss on this position"
            if stop_loss_pct and stop_loss_pct > s.max_stop_loss_pct:
                stop_loss_pct = s.max_stop_loss_pct
                result["note_stop"] = f"stop clamped to the maximum {stop_loss_pct}%"

        effective_stop = stop_loss_pct
        if keep_levels is not None and keep_levels.get("stop_px") and mid_for_cap(self.broker, coin):
            effective_stop = abs(mid_for_cap(self.broker, coin) / keep_levels["stop_px"] - 1) * 100
        decision = self.risk.check(coin, target_usd, acct, effective_stop)
        result["risk_notes"] = decision.notes
        if not decision.approved:
            result.update(status="rejected")
            self.journal.write("rejected", source=source, reason=reason, **result)
            return result
        target = decision.target_usd
        delta = target - cur
        result["approved_target_usd"] = round(target, 2)

        mid = self.broker.mids().get(coin)
        if not mid:
            result.update(status="error", error=f"no price for {coin}")
            return result

        flip = cur != 0 and target != 0 and (cur > 0) != (target > 0)
        small = abs(delta) < max(s.min_order_usd, s.rebalance_band * abs(cur))
        trade_needed = target == 0 and cur != 0 or flip or not small
        if not trade_needed and cur != 0 and abs(delta) >= s.min_order_usd:
            self._note_band_skip(coin, target, delta)
        if target == 0 and cur == 0:
            result.update(status="noop", detail="already flat")
            return result

        if not trade_needed and not refresh_protection and (
            not stop_loss_pct or self.broker.get_protection(coin).get("stop_px")
        ):
            # Leave the existing stop where it is: re-placing it every tick would
            # drag it away from a falling price and it would never trigger.
            result.update(status="hold")
            return result

        if self.dry_run:
            result.update(status="dry_run", would_trade_usd=round(delta, 2) if trade_needed else 0.0)
            self.journal.write("dry_run", source=source, reason=reason, **result)
            return result

        fills = []
        if trade_needed:
            # Cancelling the coin's orders removes its stop. Remember it, and if the trade fails for any
            # reason (rejected, or the exchange call raises) put it back before returning, so a failing
            # resize can never leave a position unprotected.
            before = (keep_levels or self.broker.get_protection(coin)) if cur != 0 else {}
            try:
                self.broker.cancel_all(coin)
                if target == 0 or flip:
                    f = self.broker.close(coin)
                    fills.append(f)
                    if not f.ok:
                        self._restore_protection(coin, before)
                        result.update(status="error", error=f"close failed: {f.error}")
                        self.journal.write("error", source=source, reason=reason, **result)
                        return result
                    if flip:
                        self.broker.set_leverage(coin, int(s.max_leverage))
                        shadow = self.shadow.before(coin, 1 if target > 0 else -1, mid) if self.shadow.applies(coin, source) else None
                        fills.append(self.broker.market(coin, target / mid))
                        if shadow and fills[-1].ok:
                            self.shadow.after(shadow, fills[-1].price, target)
                elif abs(target) < abs(cur):
                    fills.append(self.broker.market(coin, delta / mid, reduce_only=True))
                else:
                    self.broker.set_leverage(coin, int(s.max_leverage))
                    shadow = self.shadow.before(coin, 1 if delta > 0 else -1, mid) if self.shadow.applies(coin, source) else None
                    fills.append(self.broker.market(coin, delta / mid))
                    if shadow and fills[-1].ok:
                        self.shadow.after(shadow, fills[-1].price, delta)
            except Exception as e:
                self._restore_protection(coin, before)
                result.update(status="error", error=f"{type(e).__name__}: {str(e)[:200]}")
                self.journal.write("error", source=source, reason=reason, **result)
                return result
            failed = [f for f in fills if not f.ok]
            if failed and len(failed) == len(fills):
                self._restore_protection(coin, before)
                result.update(status="error", error=failed[0].error)
                self.journal.write("error", source=source, reason=reason, **result)
                return result
            if not same_side_smaller and target != 0:
                self.risk.record_trade()  # the daily trade cap counts trades that add risk, not trims and closes
            result["fills"] = [
                {"size": f.size, "price": f.price, "usd": round(f.size * f.price, 2), "ok": f.ok, "error": f.error}
                for f in fills
            ]
        else:
            result["detail"] = "position already within the rebalance band; no trade"

        # (Re)place protection on whatever position is now open.
        if target != 0:
            pos = self.broker.account().positions.get(coin)
            if pos and keep_levels is not None:
                errors = self.broker.set_protection(coin, keep_levels.get("stop_px"), keep_levels.get("tp_px"))
                result["stop_px"], result["take_profit_px"] = keep_levels.get("stop_px"), keep_levels.get("tp_px")
                result["note_stop"] = "kept the existing stop and target"
                if errors:
                    result["protection_errors"] = errors
            elif pos:
                long = pos.size > 0
                stop_px = None
                if stop_loss_pct:
                    stop_px = pos.mark_px * (1 - stop_loss_pct / 100 if long else 1 + stop_loss_pct / 100)
                tp_px = None
                if take_profit_pct and take_profit_pct > 0:
                    tp_px = pos.mark_px * (1 + take_profit_pct / 100 if long else 1 - take_profit_pct / 100)
                errors = self.broker.set_protection(coin, stop_px, tp_px)
                result["stop_px"] = round(stop_px, 6) if stop_px else None
                result["take_profit_px"] = round(tp_px, 6) if tp_px else None
                if errors:
                    result["protection_errors"] = errors
        result["status"] = "executed" if trade_needed else "protection_updated"
        self.journal.write("trade" if trade_needed else "protection", source=source, reason=reason, **result)
        return result

    def _restore_protection(self, coin: str, before: dict) -> None:
        """Put back the stop / target that were on the coin before a trade attempt, if a position is still open."""
        if not before or not (before.get("stop_px") or before.get("tp_px")):
            return
        try:
            if self.broker.account().positions.get(coin):
                errors = self.broker.set_protection(coin, before.get("stop_px"), before.get("tp_px"))
                self.journal.write("protection_restored", coin=coin, stop_px=before.get("stop_px"), tp_px=before.get("tp_px"), errors=errors or None)
        except Exception as e:
            self.journal.write("error", coin=coin, error=f"could not restore protection: {type(e).__name__}: {str(e)[:200]}")

    def flatten_all(self, source: str = "manual", reason: str = "") -> list[dict]:
        out = []
        for coin in list(self.account().positions):
            out.append(self.set_target(coin, 0.0, source=source, reason=reason))
        return out
