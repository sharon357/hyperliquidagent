"""Settings, loaded from environment variables (and a .env file if present)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

MAINNET_URL = "https://api.hyperliquid.xyz"
TESTNET_URL = "https://api.hyperliquid-testnet.xyz"
MODES = ("paper", "testnet", "mainnet")


def _float(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    return float(raw) if raw else default


def _int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    return int(raw) if raw else default


def _bool(name: str, default: bool) -> bool:
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


@dataclass
class Settings:
    # --- where and how to trade
    mode: str = "paper"  # paper | testnet | mainnet
    private_key: str = field(default="", repr=False)
    account_address: str = ""
    coins: list[str] = field(default_factory=lambda: ["BTC", "ETH", "SOL"])
    core_coins: list[str] = field(default_factory=list)  # the configured list; `coins` may grow in auto mode
    universe_mode: str = "fixed"  # fixed = only HL_COINS; auto = also scan the exchange for other liquid perps
    universe_extra: int = 5  # how many scanned coins to research besides the core ones
    min_volume_usd: float = 5_000_000.0  # a perp needs this much 24h volume to be tradable
    max_alt_position_pct: float = 150.0  # per-coin cap (% of equity) for coins outside the core list
    confirm_mainnet: bool = False

    # --- folders
    state_dir: Path = Path("state")
    data_dir: Path = Path("data")
    reports_dir: Path = Path("reports")

    # --- costs (used by the backtester and the paper broker)
    taker_fee: float = 0.00045  # 0.045 % per side
    maker_fee: float = 0.00015  # 0.015 % per side (resting orders)
    shadow_maker: bool = True  # log what post-only entries would have done (never places an order)
    shadow_maker_coins: list[str] = field(default_factory=lambda: ["BTC", "ETH", "SOL", "HYPE"])
    shadow_maker_wait_s: float = 10.0  # how long the shadow order rests before falling back to a market order
    slippage_bps: float = 2.0
    live_slippage: float = 0.01  # max slippage tolerated on live market orders
    paper_equity: float = 10_000.0
    sim_impact: float = 1.0  # multiplier on the simulated market-impact estimate (0 = off)
    sim_impact_halflife_min: float = 30.0  # how fast our own price pressure fades

    # --- hard risk limits (enforced in code, the agent cannot change them)
    max_leverage: float = 3.0  # gross exposure / equity
    max_position_pct: float = 100.0  # one coin's notional as % of equity
    max_daily_loss_pct: float = 5.0
    max_drawdown_pct: float = 20.0
    max_trades_per_day: int = 20
    min_order_usd: float = 10.0
    default_stop_loss_pct: float = 3.0
    max_stop_loss_pct: float = 10.0
    rebalance_band: float = 0.20  # ignore resizes smaller than 20 % of the position (HL_REBALANCE_BAND)
    # Direction lock: once the autopilot has exited a side on a coin, it may not take the opposite side for this many
    # hours (0 = off). Live record: flipping short -> long -> short inside an hour cost the most of any day.
    flip_lock_hours: float = 3.0
    # The owner's bank-and-stop: once trading PnL since the start reaches this many dollars, close everything, halt,
    # and stop reviewing until the owner resumes (0 = off). Trading PnL, so deposits and withdrawals never trigger it.
    bank_and_stop_at_pnl_usd: float = 0.0
    require_stop: bool = True  # every position must carry a stop-loss
    # Owner's cap on what one coin's position may lose if its stop is hit, in % of equity, fees and slippage
    # included (0 = off). Positions are shrunk to fit: size = equity x cap / (stop distance + round-trip cost).
    # Not adjustable by the AI manager.
    max_risk_per_trade_pct: float = 0.0
    bank_fraction: float = 0.5  # share of every position closed when the profit target is hit (1 = close everything)
    day_intervals: list[str] = field(default_factory=list)  # candle sizes that make up the day-trading sleeve, e.g. ['15m']
    day_target_pct: float = 0.0  # the day sleeve stops for the day once it has made this many percent of the account (0 = no target)
    day_stop_pct: float = 0.0  # ... or lost this many (0 = no daily stop)
    profit_target_pct: float = 0.0  # owner's goal in percent of the account: close everything each time this much is gained since the last bank (0 = off)
    vol_target_pct: float = 60.0  # scale the whole book to this forecast annual volatility (0 = off)
    vol_target_min_pct: float = 40.0  # the range inside which the AI manager may choose its own vol target
    vol_target_max_pct: float = 80.0
    vol_scale_max: float = 2.0  # never grow the playbook's sizes by more than this
    vol_scale_min: float = 0.25  # and never shrink them below this share (very volatile books need more than halving)
    net_beta_cap: float = 1.0  # most net exposure in BTC terms, as a multiple of equity (0 = off)
    # Earned risk (the manager's own proposal): while the open book is in profit and the account is not deep in
    # drawdown, the volatility target and the net beta cap widen to these; they fall back the moment it is not.
    risk_boost: bool = True
    risk_boost_vol_target_pct: float = 150.0
    risk_boost_net_beta_cap: float = 2.0
    risk_boost_on_profit_pct: float = 0.5  # open profit (% of equity) that switches it on; off below 0
    risk_boost_max_drawdown_pct: float = 20.0  # never while the account is this far below its peak
    # Sprint legs: short-term leverage on trades that are already winning, sized by the risk to their stop.
    sprint: bool = True
    sprint_risk_pct: float = 3.0  # each sprint loses at most this share of equity if its stop is hit
    sprint_total_risk_pct: float = 9.0  # all sprints together (three at 3%)
    sprint_max_stop_pct: float = 3.0  # a sprint's stop must be at least this tight
    sprint_min_profit_pct: float = 1.0  # only on a same-side position already this far in profit
    # Smaller coins reverse faster and a sprint buys far more of them per dollar of risk (live: a 1.4x-of-equity SEI
    # press reversed in 13 minutes). Outside these majors a sprint risks less and needs a bigger head start.
    sprint_majors: list[str] = field(default_factory=lambda: ["BTC", "ETH", "SOL"])
    sprint_alt_risk_pct: float = 1.5
    sprint_alt_min_profit_pct: float = 2.0
    sprint_max_hours: float = 24.0
    # While a sprint runs, the exchange stop is a backstop this many sprint-stops from its start (for outages);
    # the sprint's own stop is enforced by code and trims only the sprint, the base keeps its own stop.
    sprint_backstop_mult: float = 3.0
    sprint_min_gain_x_fees: float = 5.0  # a sprint's take-profit must be at least this many round-trip costs
    bank_daily_reset: bool = True  # the profit-target bank counts from the start of each UTC day
    kill_switch: bool = True  # switch off a strategy whose live trades keep losing (HL_KILL_SWITCH)
    # Copy-trade scout: watch consistently winning wallets and hand their fresh openings to the manager.
    copy: bool = True
    # Score only: watch the winning wallets and score every signal in the ledger, but never wake the manager or trade
    # a copy leg. Lets the ledger keep measuring whether copying would pay, at no AI cost (HL_COPY_SCORE_ONLY).
    copy_score_only: bool = False
    copy_leaders: int = 20  # consistent winners watched
    copy_hot_leaders: int = 15  # plus wallets winning big today, whatever their record (day traders on a run)
    copy_hot_min_day_roi: float = 0.02  # +2% today or more...
    copy_hot_min_day_pnl_usd: float = 10_000.0  # ...and at least this much made today
    copy_roster_every_min: float = 30.0  # while no copy leg is live, show the manager what winners hold this often
    copy_max_wallet_leverage: float = 10.0  # skip wallets running more than this total leverage
    copy_min_account_usd: float = 50_000.0
    copy_min_month_pnl_usd: float = 10_000.0
    copy_max_month_turnover: float = 150.0  # a month's volume / account above this = a market maker, skipped
    copy_min_burst_pct: float = 0.5  # the wallet must be up at least this much over the last hour
    copy_min_position_pct: float = 10.0  # an opening must be at least this share of the wallet's account
    copy_refresh_min: float = 360.0  # how often the leaderboard is re-read (each read peaks at ~300 MB)
    copy_poll_s: float = 60.0  # how often each watched wallet is read
    copy_max_reviews_per_day: int = 0  # copy signals that may wake the manager per UTC day (0 = no cap)
    kill_min_trades: int = 15  # closed live trades needed before it can trigger
    kill_lookback_days: float = 14.0  # live record it judges
    kill_days: float = 7.0  # how long the strategy stays off
    stop_cooldown_hours: float = 4.0  # after a stop-out, no re-entry on the same side of that coin for this long, whatever the playbook says (0 = off)
    review_move_pct: float = 3.0  # extra manager review when profit or loss moves this many percent of equity since the last one (0 = off)
    max_trail_pct: float = 0.0  # owner's cap on the trailing and break-even distance, in percent; trades may be tighter, never wider or off (0 = no cap)
    default_trail_mult: float = 0.0  # trailing used when a trade does not set its own: this many times its stop distance (0 = none)
    ai_sets_limits: bool = False  # let the AI manager change the risk limits itself, inside fixed outer bounds
    exposure_multiplier: float = 1.0  # autopilot only: scales every playbook position (still capped by max_leverage)

    # --- LLM agent (any OpenAI-compatible API; DeepSeek by default)
    llm_api_key: str = field(default="", repr=False)
    # AI providers, tried in this order for every review: Claude, then OpenAI, then DeepSeek (llm_*). Only DeepSeek's
    # cost is counted (the owner treats the others as free); any of them may be left unset.
    anthropic_api_key: str = field(default="", repr=False)
    claude_model: str = "claude-opus-5-5"
    claude_effort: str = "high"  # low | medium | high | xhigh | max
    openai_api_key: str = field(default="", repr=False)
    openai_model: str = "gpt-5.5"
    openai_effort: str = "high"  # minimal | low | medium | high
    llm_base_url: str = "https://api.deepseek.com"
    agent_model: str = "deepseek-v4-pro"
    agent_effort: str = "high"  # DeepSeek thinking effort: low | high | max ("" = do not send)
    agent_max_steps: int = 25
    agent_max_tokens: int = 32000  # per model call, reasoning included
    # LLM prices in USD per 1M tokens (defaults: deepseek-v4-pro peak rates; off-peak is half)
    llm_price_input: float = 1.32
    llm_price_input_cached: float = 0.044
    llm_price_output: float = 3.96
    # DeepSeek charges half outside its peak windows (Mon-Fri 01:00-04:00 and 06:00-10:00 UTC).
    llm_offpeak_factor: float = 0.5  # 1.0 = no off-peak discount
    llm_peak_hours: str = "1-4,6-10"  # UTC, weekdays only; start inclusive, end exclusive
    # Order-book watcher (`hyperbot serve`): streams the book and wakes the AI when it is worth it.
    watch: bool = True
    watch_value_ratio: float = 5.0  # wake the AI only when the money at stake is this many times the call's cost
    watch_budget_usd: float = 5.0  # most the watcher may spend on AI calls per UTC day (a guard against bugs)
    watch_min_move_pct: float = 0.3  # smallest fast move against a position that counts as an event
    watch_window_s: float = 30.0  # how fast "fast" is
    watch_min_stake_pct: float = 0.5  # and the money at stake must be at least this share of equity
    watch_act: bool = True  # let the watcher close trend trades hit by a fast adverse move (the backtested rule)
    watch_act_move_pct: float = 0.7  # size of that move
    watch_act_hours: float = 4.0  # how long that side stays shut afterwards
    watch_act_max_per_day: int = 12  # most such closes per UTC day, all coins together (room for a market-wide crash)
    watch_act_max_per_coin: int = 2  # most such closes per coin per UTC day (stops a bad feed on one coin from looping)
    # Only positions whose own stop is at most this far from the price are cut on a fast move (0 = all). A trend leg
    # with a 5% stop is sized to ride through a 0.7% wobble: cutting it there replaces the strategy's exit.
    watch_act_max_stop_pct: float = 2.0
    # Pacing: the least time between two reviews the watcher starts. Winners and running sprints are time-critical
    # and use the short gap; everything else (flow, squeezes, copy signals) the long one. What the code itself did
    # (a cut or a close) is always reported at once.
    watch_review_gap_min: float = 12.0
    watch_review_gap_fast_min: float = 4.0

    # --- autopilot research
    research_days: float = 180.0
    research_intervals: list[str] = field(default_factory=lambda: ["1h", "4h"])

    @property
    def api_url(self) -> str:
        """Trading endpoint. Paper mode reads real mainnet prices."""
        return TESTNET_URL if self.mode == "testnet" else MAINNET_URL

    @property
    def is_live(self) -> bool:
        return self.mode in ("testnet", "mainnet")

    def ensure_dirs(self) -> None:
        for d in (self.state_dir, self.data_dir, self.reports_dir):
            d.mkdir(parents=True, exist_ok=True)


def _read_private_key() -> str:
    key = os.getenv("HL_PRIVATE_KEY", "").strip()
    key_file = os.getenv("HL_PRIVATE_KEY_FILE", "").strip()
    if not key and key_file and Path(key_file).is_file():
        key = Path(key_file).read_text(encoding="utf-8").strip()
    return key


def load_settings(env_file: str | None = None) -> Settings:
    load_dotenv(env_file or ".env", override=False)
    mode = os.getenv("HL_MODE", "paper").strip().lower() or "paper"
    if mode not in MODES:
        raise ValueError(f"HL_MODE must be one of {MODES}, got {mode!r}")
    coins = [c.strip().upper() for c in os.getenv("HL_COINS", "BTC,ETH,SOL").split(",") if c.strip()]
    d = Settings()
    universe_mode = os.getenv("HL_UNIVERSE", d.universe_mode).strip().lower() or d.universe_mode
    if universe_mode not in ("fixed", "auto"):
        raise ValueError("HL_UNIVERSE must be 'fixed' or 'auto'")
    _day = [i.strip() for i in os.getenv("HL_DAY_INTERVALS", "").split(",") if i.strip()]
    s = Settings(
        core_coins=list(coins),
        universe_mode=universe_mode,
        universe_extra=_int("HL_UNIVERSE_SIZE", d.universe_extra),
        min_volume_usd=_float("HL_MIN_VOLUME_USD", d.min_volume_usd),
        max_alt_position_pct=_float("HL_MAX_ALT_POSITION_PCT", d.max_alt_position_pct),
        mode=mode,
        private_key=_read_private_key(),
        account_address=os.getenv("HL_ACCOUNT_ADDRESS", "").strip(),
        coins=coins,
        confirm_mainnet=_bool("HL_CONFIRM_MAINNET", False),
        # Real accounts keep their own risk state and journal, apart from the paper account's.
        state_dir=Path(os.getenv("HL_STATE_DIR", "state")) / ("" if mode == "paper" else mode),
        data_dir=Path(os.getenv("HL_DATA_DIR", "data")),
        reports_dir=Path(os.getenv("HL_REPORTS_DIR", "reports")),
        taker_fee=_float("HL_TAKER_FEE", d.taker_fee),
        maker_fee=_float("HL_MAKER_FEE", d.maker_fee),
        shadow_maker=_bool("HL_SHADOW_MAKER", d.shadow_maker),
        shadow_maker_coins=[c.strip().upper() if not c.strip().startswith("k") else c.strip() for c in os.getenv("HL_SHADOW_MAKER_COINS", "BTC,ETH,SOL,HYPE").split(",") if c.strip()],
        shadow_maker_wait_s=min(max(_float("HL_SHADOW_MAKER_WAIT_S", d.shadow_maker_wait_s), 1.0), 120.0),
        slippage_bps=_float("HL_SLIPPAGE_BPS", d.slippage_bps),
        live_slippage=_float("HL_LIVE_SLIPPAGE", d.live_slippage),
        paper_equity=_float("HL_PAPER_EQUITY", d.paper_equity),
        sim_impact=_float("HL_SIM_IMPACT", d.sim_impact),
        sim_impact_halflife_min=_float("HL_SIM_IMPACT_HALFLIFE_MIN", d.sim_impact_halflife_min),
        max_leverage=_float("HL_MAX_LEVERAGE", d.max_leverage),
        max_position_pct=_float("HL_MAX_POSITION_PCT", d.max_position_pct),
        max_daily_loss_pct=_float("HL_MAX_DAILY_LOSS_PCT", d.max_daily_loss_pct),
        max_drawdown_pct=_float("HL_MAX_DRAWDOWN_PCT", d.max_drawdown_pct),
        max_trades_per_day=_int("HL_MAX_TRADES_PER_DAY", d.max_trades_per_day),
        min_order_usd=_float("HL_MIN_ORDER_USD", d.min_order_usd),
        default_stop_loss_pct=_float("HL_DEFAULT_STOP_LOSS_PCT", d.default_stop_loss_pct),
        max_stop_loss_pct=_float("HL_MAX_STOP_LOSS_PCT", d.max_stop_loss_pct),
        rebalance_band=_float("HL_REBALANCE_BAND", d.rebalance_band),
        flip_lock_hours=min(max(_float("HL_FLIP_LOCK_HOURS", d.flip_lock_hours), 0.0), 48.0),
        bank_and_stop_at_pnl_usd=_float("HL_BANK_AND_STOP_AT_PNL_USD", d.bank_and_stop_at_pnl_usd),
        require_stop=_bool("HL_REQUIRE_STOP", d.require_stop),
        max_risk_per_trade_pct=min(max(_float("HL_MAX_RISK_PER_TRADE_PCT", d.max_risk_per_trade_pct), 0.0), 100.0),
        default_trail_mult=_float("HL_DEFAULT_TRAIL_MULT", d.default_trail_mult),
        max_trail_pct=_float("HL_MAX_TRAIL_PCT", d.max_trail_pct),
        review_move_pct=_float("HL_REVIEW_MOVE_PCT", d.review_move_pct),
        stop_cooldown_hours=max(_float("HL_STOP_COOLDOWN_HOURS", d.stop_cooldown_hours), 0.0),
        vol_target_pct=max(_float("HL_VOL_TARGET_PCT", d.vol_target_pct), 0.0),
        vol_target_min_pct=max(_float("HL_VOL_TARGET_MIN_PCT", d.vol_target_min_pct), 5.0),
        vol_target_max_pct=max(_float("HL_VOL_TARGET_MAX_PCT", d.vol_target_max_pct), 5.0),
        vol_scale_max=min(max(_float("HL_VOL_SCALE_MAX", d.vol_scale_max), 1.0), 5.0),
        vol_scale_min=min(max(_float("HL_VOL_SCALE_MIN", d.vol_scale_min), 0.05), 1.0),
        net_beta_cap=max(_float("HL_NET_BETA_CAP", d.net_beta_cap), 0.0),
        risk_boost=_bool("HL_RISK_BOOST", d.risk_boost),
        risk_boost_vol_target_pct=min(max(_float("HL_RISK_BOOST_VOL_TARGET_PCT", d.risk_boost_vol_target_pct), 0.0), 300.0),
        risk_boost_net_beta_cap=min(max(_float("HL_RISK_BOOST_NET_BETA_CAP", d.risk_boost_net_beta_cap), 0.0), 5.0),
        risk_boost_on_profit_pct=max(_float("HL_RISK_BOOST_ON_PROFIT_PCT", d.risk_boost_on_profit_pct), 0.0),
        risk_boost_max_drawdown_pct=max(_float("HL_RISK_BOOST_MAX_DRAWDOWN_PCT", d.risk_boost_max_drawdown_pct), 0.0),
        sprint=_bool("HL_SPRINT", d.sprint),
        sprint_risk_pct=min(max(_float("HL_SPRINT_RISK_PCT", d.sprint_risk_pct), 0.1), 10.0),
        sprint_total_risk_pct=min(max(_float("HL_SPRINT_TOTAL_RISK_PCT", d.sprint_total_risk_pct), 0.1), 20.0),
        sprint_max_stop_pct=min(max(_float("HL_SPRINT_MAX_STOP_PCT", d.sprint_max_stop_pct), 0.2), 10.0),
        sprint_min_profit_pct=max(_float("HL_SPRINT_MIN_PROFIT_PCT", d.sprint_min_profit_pct), 0.0),
        sprint_majors=[c.strip().upper() for c in os.getenv("HL_SPRINT_MAJORS", ",".join(d.sprint_majors)).split(",") if c.strip()],
        sprint_alt_risk_pct=min(max(_float("HL_SPRINT_ALT_RISK_PCT", d.sprint_alt_risk_pct), 0.1), 10.0),
        sprint_alt_min_profit_pct=max(_float("HL_SPRINT_ALT_MIN_PROFIT_PCT", d.sprint_alt_min_profit_pct), 0.0),
        sprint_max_hours=min(max(_float("HL_SPRINT_MAX_HOURS", d.sprint_max_hours), 0.5), 168.0),
        sprint_backstop_mult=min(max(_float("HL_SPRINT_BACKSTOP_MULT", d.sprint_backstop_mult), 1.5), 10.0),
        sprint_min_gain_x_fees=max(_float("HL_SPRINT_MIN_GAIN_X_FEES", d.sprint_min_gain_x_fees), 1.0),
        bank_daily_reset=_bool("HL_BANK_DAILY_RESET", d.bank_daily_reset),
        kill_switch=_bool("HL_KILL_SWITCH", d.kill_switch),
        copy=_bool("HL_COPY", d.copy),
        copy_score_only=_bool("HL_COPY_SCORE_ONLY", d.copy_score_only),
        copy_leaders=min(max(_int("HL_COPY_LEADERS", d.copy_leaders), 0), 100),
        copy_hot_leaders=min(max(_int("HL_COPY_HOT_LEADERS", d.copy_hot_leaders), 0), 100),
        copy_hot_min_day_roi=_float("HL_COPY_HOT_MIN_DAY_ROI", d.copy_hot_min_day_roi),
        copy_hot_min_day_pnl_usd=_float("HL_COPY_HOT_MIN_DAY_PNL_USD", d.copy_hot_min_day_pnl_usd),
        copy_roster_every_min=max(_float("HL_COPY_ROSTER_EVERY_MIN", d.copy_roster_every_min), 0.0),
        copy_max_wallet_leverage=max(_float("HL_COPY_MAX_WALLET_LEVERAGE", d.copy_max_wallet_leverage), 1.0),
        copy_min_account_usd=max(_float("HL_COPY_MIN_ACCOUNT_USD", d.copy_min_account_usd), 1000.0),
        copy_min_month_pnl_usd=max(_float("HL_COPY_MIN_MONTH_PNL_USD", d.copy_min_month_pnl_usd), 0.0),
        copy_max_month_turnover=max(_float("HL_COPY_MAX_MONTH_TURNOVER", d.copy_max_month_turnover), 1.0),
        copy_min_burst_pct=_float("HL_COPY_MIN_BURST_PCT", d.copy_min_burst_pct),
        copy_min_position_pct=max(_float("HL_COPY_MIN_POSITION_PCT", d.copy_min_position_pct), 0.0),
        copy_refresh_min=max(_float("HL_COPY_REFRESH_MIN", d.copy_refresh_min), 15.0),
        copy_poll_s=max(_float("HL_COPY_POLL_S", d.copy_poll_s), 20.0),
        copy_max_reviews_per_day=max(_int("HL_COPY_MAX_REVIEWS_PER_DAY", d.copy_max_reviews_per_day), 0),
        kill_min_trades=int(max(_float("HL_KILL_MIN_TRADES", d.kill_min_trades), 3)),
        kill_lookback_days=min(max(_float("HL_KILL_LOOKBACK_DAYS", d.kill_lookback_days), 1.0), 30.0),
        kill_days=min(max(_float("HL_KILL_DAYS", d.kill_days), 0.5), 60.0),
        profit_target_pct=_float("HL_PROFIT_TARGET_PCT", d.profit_target_pct),
        bank_fraction=min(max(_float("HL_BANK_FRACTION", d.bank_fraction), 0.1), 1.0),
        day_intervals=_day,
        day_target_pct=_float("HL_DAY_TARGET_PCT", d.day_target_pct),
        day_stop_pct=_float("HL_DAY_STOP_PCT", d.day_stop_pct),
        ai_sets_limits=_bool("HL_AI_SETS_LIMITS", d.ai_sets_limits),
        exposure_multiplier=_float("HL_EXPOSURE_MULTIPLIER", d.exposure_multiplier),
        llm_api_key=(os.getenv("HL_LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY") or "").strip(),
        anthropic_api_key=(os.getenv("HL_ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_API_KEY") or "").strip(),
        claude_model=(os.getenv("HL_CLAUDE_MODEL") or d.claude_model).strip(),
        claude_effort=(os.getenv("HL_CLAUDE_EFFORT") or d.claude_effort).strip(),
        openai_api_key=(os.getenv("HL_OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY") or "").strip(),
        openai_model=(os.getenv("HL_OPENAI_MODEL") or d.openai_model).strip(),
        openai_effort=(os.getenv("HL_OPENAI_EFFORT") or d.openai_effort).strip(),
        llm_base_url=os.getenv("HL_LLM_BASE_URL", d.llm_base_url).strip() or d.llm_base_url,
        agent_model=os.getenv("HL_AGENT_MODEL", d.agent_model).strip() or d.agent_model,
        agent_effort=os.getenv("HL_AGENT_EFFORT", d.agent_effort).strip(),
        agent_max_steps=_int("HL_AGENT_MAX_STEPS", d.agent_max_steps),
        agent_max_tokens=_int("HL_AGENT_MAX_TOKENS", d.agent_max_tokens),
        llm_price_input=_float("HL_LLM_PRICE_INPUT", d.llm_price_input),
        llm_price_input_cached=_float("HL_LLM_PRICE_INPUT_CACHED", d.llm_price_input_cached),
        llm_price_output=_float("HL_LLM_PRICE_OUTPUT", d.llm_price_output),
        llm_offpeak_factor=min(max(_float("HL_LLM_OFFPEAK_FACTOR", d.llm_offpeak_factor), 0.0), 1.0),
        llm_peak_hours=os.getenv("HL_LLM_PEAK_HOURS", d.llm_peak_hours),
        watch=os.getenv("HL_WATCH", "yes").strip().lower() not in ("0", "no", "false", "off"),
        watch_value_ratio=max(_float("HL_WATCH_VALUE_RATIO", d.watch_value_ratio), 1.0),
        watch_budget_usd=max(_float("HL_WATCH_BUDGET_USD", d.watch_budget_usd), 0.0),
        watch_min_move_pct=max(_float("HL_WATCH_MIN_MOVE_PCT", d.watch_min_move_pct), 0.05),
        watch_window_s=min(max(_float("HL_WATCH_WINDOW_S", d.watch_window_s), 5.0), 300.0),
        watch_min_stake_pct=max(_float("HL_WATCH_MIN_STAKE_PCT", d.watch_min_stake_pct), 0.0),
        watch_act=os.getenv("HL_WATCH_ACT", "yes").strip().lower() not in ("0", "no", "false", "off"),
        watch_act_move_pct=max(_float("HL_WATCH_ACT_MOVE_PCT", d.watch_act_move_pct), 0.2),
        watch_act_hours=min(max(_float("HL_WATCH_ACT_HOURS", d.watch_act_hours), 0.0), 48.0),
        watch_act_max_per_day=int(max(_float("HL_WATCH_ACT_MAX_PER_DAY", d.watch_act_max_per_day), 0)),
        watch_act_max_per_coin=int(max(_float("HL_WATCH_ACT_MAX_PER_COIN", d.watch_act_max_per_coin), 0)),
        watch_act_max_stop_pct=max(_float("HL_WATCH_ACT_MAX_STOP_PCT", d.watch_act_max_stop_pct), 0.0),
        watch_review_gap_min=min(max(_float("HL_WATCH_REVIEW_GAP_MIN", d.watch_review_gap_min), 0.0), 240.0),
        watch_review_gap_fast_min=min(max(_float("HL_WATCH_REVIEW_GAP_FAST_MIN", d.watch_review_gap_fast_min), 0.0), 240.0),
        research_days=_float("HL_RESEARCH_DAYS", d.research_days),
        # the day sleeve's candle sizes are researched too
        research_intervals=list(dict.fromkeys([i.strip() for i in os.getenv("HL_RESEARCH_INTERVALS", "1h,4h").split(",") if i.strip()] + _day)),
    )
    s.ensure_dirs()
    return s


def sprint_min_profit(s: "Settings", coin: str) -> float:
    """How far in profit a position on `coin` must be before a sprint may start."""
    return s.sprint_min_profit_pct if coin in s.sprint_majors else max(s.sprint_min_profit_pct, s.sprint_alt_min_profit_pct)


def sprint_max_risk(s: "Settings", coin: str) -> float:
    """The most of equity a sprint on `coin` may risk."""
    return s.sprint_risk_pct if coin in s.sprint_majors else min(s.sprint_risk_pct, s.sprint_alt_risk_pct)
