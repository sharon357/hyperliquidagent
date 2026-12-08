import json
import time

import numpy as np
import pandas as pd
import pytest

from pathlib import Path

from hyperbot import indicators as ind
from hyperbot.backtest import BacktestConfig, grid_search, run_backtest, walk_forward
from hyperbot.config import Settings
from hyperbot.data import attach_funding
from hyperbot.exchange import AccountState, PaperBroker, Position
from hyperbot.risk import Executor, Journal, RiskManager
from hyperbot.signals import quant_snapshot
from hyperbot.strategies import REGISTRY, Strategy, get_strategy


def make_df(n=1500, seed=1, drift=0.0002, vol=0.01):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(drift, vol, n)))
    open_ = np.concatenate([[100.0], close[:-1]])
    high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.003, n))
    low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.003, n))
    idx = pd.date_range("2025-01-01", periods=n, freq="1h", tz="UTC")
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": 1.0, "funding": 0.00001}, index=idx
    )


class Fixed(Strategy):
    """Test helper: a constant or scripted signal."""

    name = "fixed"

    def __init__(self, values):
        super().__init__()
        self.values = values

    def signal(self, df):
        if np.isscalar(self.values):
            return pd.Series(float(self.values), index=df.index)
        return pd.Series(self.values, index=df.index, dtype=float)


FREE = BacktestConfig(taker_fee=0.0, slippage_bps=0.0)


def test_indicators_basic():
    df = make_df()
    r = ind.rsi(df["close"]).dropna()
    assert r.between(0, 100).all()
    assert (ind.atr(df).dropna() > 0).all()
    assert set(ind.supertrend(df).unique()) <= {-1.0, 0.0, 1.0}


@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_strategy_signals_in_range_and_causal(name):
    df = make_df()
    strat = get_strategy(name)
    full = strat.signal(df)
    assert len(full) == len(df)
    assert full.between(-1, 1).all()
    # No look-ahead: the signal on a truncated history must match the full run.
    cut = 1000
    part = strat.signal(df.iloc[:cut])
    assert np.allclose(part.to_numpy(), full.iloc[:cut].to_numpy(), equal_nan=True)


@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_live_window_matches_research_signal(name):
    """Live trading recomputes each signal on a trailing window; it must agree with the signal research scored.

    A window shorter than a rule's lookback silently turns it off (a 20-day breakout on 15m candles needs
    1,920 bars), and path-dependent rules drift when they start too late. Checked on 15m candles, the
    fastest interval the bot trades, with the window as a share of the history the way the runner loads it.
    """
    if not REGISTRY[name].research:
        pytest.skip("not researched, so make_playbook never lets it trade")
    df = make_df(n=5000, seed=3)
    df.index = pd.date_range("2025-01-01", periods=len(df), freq="15min", tz="UTC")
    strat = get_strategy(name)
    full = strat.signal(df)
    win = int(len(df) * 0.7)
    ends = np.linspace(win + 50, len(df), 25).astype(int)
    agree = [np.sign(strat.signal(df.iloc[e - win:e]).iloc[-1]) == np.sign(full.iloc[e - 1]) for e in ends]
    assert np.mean(agree) >= 0.96, f"{name}: live-window signal agrees with research only {np.mean(agree):.0%} of the time"


def test_runner_loads_research_history(tmp_path, monkeypatch):
    """The runner must give each strategy at least the history research used, not a fixed 800 bars."""
    from hyperbot import auto

    seen = []
    monkeypatch.setattr(auto, "load_history", lambda coin, interval, days, d: seen.append(days) or make_df())
    s = Settings(data_dir=tmp_path, state_dir=tmp_path, research_days=180.0, research_intervals=["15m", "1h", "4h"])
    auto.PortfolioRunner(s, None).targets({"allocations": [{"coin": "BTC", "interval": "15m", "strategy": "vol_breakout", "params": {}, "weight": 1.0, "stop_loss_pct": 3.0}]})
    assert seen and seen[0] >= 180.0


def test_buy_hold_matches_price_without_costs():
    df = make_df()
    df["funding"] = 0.0
    res = run_backtest(df, get_strategy("buy_hold"), FREE)
    # Enters at the open of bar 1 (signal from bar 0), holds to the last close.
    expected = df["close"].iloc[-1] / df["open"].iloc[1] - 1
    assert res.metrics["total_return_pct"] == pytest.approx(expected * 100, abs=0.02)


def test_costs_and_funding_reduce_equity():
    df = make_df()
    free = run_backtest(df.assign(funding=0.0), get_strategy("buy_hold"), FREE)
    costly = run_backtest(df, get_strategy("buy_hold"), BacktestConfig())
    assert costly.equity.iloc[-1] < free.equity.iloc[-1]
    assert costly.metrics["fees_paid"] > 0
    assert costly.metrics["funding_paid"] > 0  # long pays positive funding


def test_short_profits_when_price_falls():
    df = make_df(drift=-0.001)
    df["funding"] = 0.0
    res = run_backtest(df, Fixed(-1.0), FREE)
    assert res.metrics["total_return_pct"] > 0


def test_signal_is_executed_on_the_next_bar():
    df = make_df(n=50)
    df["funding"] = 0.0
    values = np.zeros(50)
    values[10:] = 1.0  # decided at the close of bar 10
    res = run_backtest(df, Fixed(values), FREE)
    assert (res.exposure.iloc[:11] == 0).all()
    assert res.exposure.iloc[11] > 0
    assert res.trades.iloc[0]["entry_px"] == pytest.approx(df["open"].iloc[11])


def test_stop_loss_caps_the_loss_and_blocks_reentry():
    n = 60
    close = np.concatenate([np.full(10, 100.0), np.linspace(100, 60, 50)])
    idx = pd.date_range("2025-01-01", periods=n, freq="1h", tz="UTC")
    open_ = np.concatenate([[100.0], close[:-1]])
    df = pd.DataFrame({"open": open_, "high": np.maximum(open_, close), "low": np.minimum(open_, close), "close": close, "volume": 1.0, "funding": 0.0}, index=idx)
    res = run_backtest(df, Fixed(1.0), replace_cfg(FREE, stop_loss_pct=5.0))
    assert len(res.trades) == 1
    assert res.trades.iloc[0]["reason"] == "stop_loss"
    assert res.metrics["total_return_pct"] == pytest.approx(-5.0, abs=0.5)


def replace_cfg(cfg, **kw):
    from dataclasses import replace

    return replace(cfg, **kw)


def test_liquidation_at_high_leverage():
    n = 40
    close = np.concatenate([np.full(5, 100.0), np.linspace(100, 70, 35)])
    idx = pd.date_range("2025-01-01", periods=n, freq="1h", tz="UTC")
    open_ = np.concatenate([[100.0], close[:-1]])
    df = pd.DataFrame({"open": open_, "high": np.maximum(open_, close), "low": np.minimum(open_, close), "close": close, "volume": 1.0, "funding": 0.0}, index=idx)
    res = run_backtest(df, Fixed(1.0), replace_cfg(FREE, leverage=10.0))
    assert res.metrics["liquidations"] == 1
    assert res.metrics["total_return_pct"] < -70
    assert res.equity.iloc[-1] >= 0


def test_funding_attaches_to_the_bar_it_settles():
    idx = pd.date_range("2025-01-01", periods=3, freq="4h", tz="UTC")
    df = pd.DataFrame({"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 0.0}, index=idx)
    f = pd.Series(0.001, index=pd.date_range("2025-01-01 01:00", periods=8, freq="1h", tz="UTC"))
    out = attach_funding(df, f, "4h")
    assert out["funding"].tolist() == pytest.approx([0.004, 0.004, 0.0])


def test_grid_search_and_walk_forward_run():
    df = make_df(n=1200)
    ranked = grid_search(df, "ema_cross", BacktestConfig(), grid={"fast": [10, 20], "slow": [50, 100]})
    assert len(ranked) == 4
    wf = walk_forward(df, "ema_cross", BacktestConfig(), grid={"fast": [10, 20], "slow": [50, 100]}, n_splits=3)
    assert len(wf["folds"]) == 3
    assert isinstance(wf["folds"][0]["params"]["fast"], int)
    assert len(wf["oos_equity"]) == len(df) - len(df) // 4


def test_quant_snapshot_is_json_serialisable():
    snap = quant_snapshot(make_df(n=700))
    json.dumps(snap)
    from hyperbot.strategies import tradable_strategies

    assert set(snap["strategy_signals"]) == set(tradable_strategies())
    assert "opening_range" in REGISTRY and "opening_range" not in tradable_strategies()  # kept for backtests only


# ------------------------------------------------------------------ risk + execution
class FakeData:
    def __init__(self):
        self.prices = {"BTC": 100.0, "ETH": 10.0, "DOGE": 1.0}

    def mids(self):
        return dict(self.prices)


@pytest.fixture
def stack(tmp_path):
    s = Settings(state_dir=tmp_path, data_dir=tmp_path, reports_dir=tmp_path, coins=["BTC", "ETH"], paper_equity=10_000, slippage_bps=0.0, taker_fee=0.0)
    data = FakeData()
    broker = PaperBroker(s, data)
    ex = Executor(s, broker, RiskManager(s), Journal(tmp_path))
    return s, data, broker, ex


def test_a_failed_resize_never_leaves_the_position_without_its_stop(stack, monkeypatch):
    s, data, broker, ex = stack
    ex.set_target("BTC", 5000, stop_loss_pct=2)
    stop = broker.get_protection("BTC")["stop_px"]

    def boom(*a, **k):
        raise RuntimeError("HTTP 429")  # the exchange call raises after the stop was cancelled

    monkeypatch.setattr(broker, "market", boom)
    r = ex.set_target("BTC", 8000, stop_loss_pct=2)
    assert r["status"] == "error" and "429" in r["error"]
    assert broker.get_protection("BTC")["stop_px"] == pytest.approx(stop)  # put back
    assert ex.journal.tail(5, kind="protection_restored")


def test_a_trim_without_a_stop_keeps_the_existing_stop_and_target(stack):
    s, data, broker, ex = stack
    ex.set_target("BTC", 5000, stop_loss_pct=4, take_profit_pct=6)
    before = broker.get_protection("BTC")
    r = ex.set_target("BTC", 2500, source="bank")  # a partial bank names no stop
    assert r["status"] == "executed" and r["note_stop"] == "kept the existing stop and target"
    after = broker.get_protection("BTC")
    assert after["stop_px"] == pytest.approx(before["stop_px"]) and after["tp_px"] == pytest.approx(before["tp_px"])
    assert ex.risk.state["trades_today"] == 1  # the trim does not count against the daily trade cap


def test_no_trade_band_skips_small_resizes_and_counts_the_fees_saved(stack):
    s, data, broker, ex = stack
    s.taker_fee, s.slippage_bps = 0.00045, 1.0
    assert s.rebalance_band == 0.20
    ex.set_target("BTC", 5000, stop_loss_pct=2)
    assert ex.set_target("BTC", 5900, stop_loss_pct=2, refresh_protection=False)["status"] == "hold"  # +18%: inside the band
    assert ex.set_target("BTC", 5900, stop_loss_pct=2, refresh_protection=False)["status"] == "hold"  # same target again
    st = ex.risk.state
    assert st["band_skips"] == 1  # one decision, counted once however often it is re-checked
    assert st["band_fees_saved_usd"] == pytest.approx(900 * 0.00055)
    assert "fees saved so far $0.49" in ex.risk.limits()["rebalance_band"]  # 900 x 5.5 bp
    assert ex.set_target("BTC", 6500, stop_loss_pct=2)["status"] == "executed"  # +30%: outside, trades
    assert ex.journal.tail(5, kind="band_skip")[0]["skipped_usd"] == pytest.approx(900)


def test_manager_cannot_see_or_use_the_limits_tool_when_the_owner_fixed_them(stack):
    from hyperbot import auto

    s, data, broker, ex = stack
    s.ai_sets_limits = False
    agent = auto.PortfolioAgent(s, ex, data, client=object(), runner=auto.PortfolioRunner(s, ex))
    assert "set_risk_limits" not in {t["name"] for t in agent.tool_defs}
    assert "error" in agent.tool_set_risk_limits({"max_leverage": 20, "rationale": "x"})
    assert ex.risk.limits()["limits_set_by"].startswith("the owner")
    s.ai_sets_limits = True
    agent2 = auto.PortfolioAgent(s, ex, data, client=object(), runner=auto.PortfolioRunner(s, ex))
    assert "set_risk_limits" in {t["name"] for t in agent2.tool_defs}


def test_shadow_maker_scores_a_resting_order_against_the_real_market_order():
    from hyperbot.shadow import evaluate

    # Buy. Book 100.00 / 100.02, real market order filled at 100.03 (a little slippage).
    filled = evaluate(1, 100.00, 100.02, 100.03, [100.01, 99.99, 100.0], taker=0.00045, maker=0.00015)
    assert filled["filled"] and filled["shadow_px"] == 100.00
    # actual: +2 bp above mid + 4.5 fee = 6.5 bp; shadow: -1 bp below mid + 1.5 fee = 0.5 bp
    assert filled["saved_bp"] == pytest.approx(6.0, abs=0.01)
    # Price runs away: no fill, market order after the wait at the later mid plus half the spread.
    missed = evaluate(1, 100.00, 100.02, 100.03, [100.05, 100.10], taker=0.00045, maker=0.00015)
    assert not missed["filled"] and missed["shadow_px"] == pytest.approx(100.11)
    assert missed["saved_bp"] < 0  # waiting cost more than it saved
    # Sell side mirrors it: rests at the ask, fills when the mid trades above it.
    sell = evaluate(-1, 100.00, 100.02, 99.99, [100.03], taker=0.00045, maker=0.00015)
    assert sell["filled"] and sell["shadow_px"] == 100.02 and sell["saved_bp"] > 0


def test_shadow_maker_only_logs_and_counts(tmp_path):
    import types

    from hyperbot.shadow import ShadowMaker

    s = Settings(state_dir=tmp_path, data_dir=tmp_path)
    placed = []
    broker = types.SimpleNamespace(mids=lambda: {"BTC": 99.98}, market=lambda *a, **k: placed.append(a))
    risk = RiskManager(s)
    sm = ShadowMaker(s, broker, risk, Journal(tmp_path), sleep=lambda x: None)
    assert sm.applies("BTC", "autopilot") and not sm.applies("BTC", "watcher") and not sm.applies("DOGE", "autopilot")

    class NoNetwork:
        def __getattr__(self, name):
            raise AssertionError("before() must not read anything: it runs right before a real order")

    assert ShadowMaker(s, NoNetwork(), risk, Journal(tmp_path)).before("BTC", 1, 100.01)["mid"] == 100.01
    sm.after({"coin": "BTC", "side": 1, "bid": 100.0, "ask": 100.02, "t": 0}, 100.03, 500.0, background=False)
    assert not placed  # never trades
    assert risk.state["shadow_n"] == 1 and risk.state["shadow_filled"] == 1 and risk.state["shadow_saved_usd"] > 0
    assert Journal(tmp_path).tail(1, kind="shadow_maker")[0]["filled"] is True
    assert "would have saved" in risk.limits()["shadow_maker"]


def test_executor_opens_resizes_flips_and_closes(stack):
    s, data, broker, ex = stack
    r = ex.set_target("BTC", 5000, stop_loss_pct=2)
    assert r["status"] == "executed"
    assert broker.account().positions["BTC"].notional == pytest.approx(5000)
    assert broker.get_protection("BTC")["stop_px"] == pytest.approx(98.0)
    assert ex.set_target("BTC", 5100, stop_loss_pct=4)["status"] == "protection_updated"  # inside the band
    assert broker.get_protection("BTC")["stop_px"] == pytest.approx(96.0)
    assert ex.set_target("BTC", -3000, stop_loss_pct=2)["status"] == "executed"
    pos = broker.account().positions["BTC"]
    assert pos.notional == pytest.approx(-3000)
    assert broker.get_protection("BTC")["stop_px"] == pytest.approx(102.0)
    assert ex.set_target("BTC", 0)["status"] == "executed"
    assert "BTC" not in broker.account().positions


def test_risk_limits_clamp_and_reject(stack):
    s, data, broker, ex = stack
    assert ex.set_target("DOGE", 1000, stop_loss_pct=2)["status"] == "rejected"  # not an allowed coin
    r = ex.set_target("BTC", 50_000, stop_loss_pct=50)
    assert r["approved_target_usd"] == pytest.approx(10_000)  # per-coin cap = 100 % of equity
    assert broker.get_protection("BTC")["stop_px"] == pytest.approx(90.0)  # stop clamped to 10 %
    ex.set_target("ETH", 10_000, stop_loss_pct=2)
    acct = broker.account()
    assert acct.gross_exposure <= s.max_leverage * acct.equity + 1


def test_per_trade_loss_cap_sizes_from_the_stop(stack):
    s, data, broker, ex = stack
    s.max_risk_per_trade_pct = 1.0
    r = ex.set_target("BTC", 10_000, stop_loss_pct=2)  # 1% of $10k at a 2% stop = $5,000
    assert r["approved_target_usd"] == pytest.approx(5_000)
    data.prices["BTC"] = 98.0  # stopped out
    assert broker.account().equity == pytest.approx(10_000 - 100)  # lost exactly 1%
    r = ex.set_target("ETH", 10_000, stop_loss_pct=0.5)  # a tighter stop buys a bigger position, still capped per coin
    assert r["approved_target_usd"] == pytest.approx(min(9_900 * 1.0 / 0.5, 9_900), rel=1e-3)


def test_per_trade_loss_cap_never_trims_an_existing_position(stack):
    s, data, broker, ex = stack
    ex.set_target("BTC", 5_000, stop_loss_pct=2)
    s.max_risk_per_trade_pct = 0.5  # owner tightens the cap: the open position is held, not cut
    r = ex.set_target("BTC", 8_000, stop_loss_pct=2)
    assert r["approved_target_usd"] == pytest.approx(5_000)
    assert broker.account().positions["BTC"].notional == pytest.approx(5_000)
    assert ex.set_target("BTC", 0)["status"] == "executed"  # exits are always allowed


def test_per_trade_loss_cap_counts_fees_and_is_off_by_default(tmp_path):
    s = Settings(state_dir=tmp_path, coins=["BTC"], taker_fee=0.00045, slippage_bps=2.0)
    rm = RiskManager(s)
    acct = AccountState(1000, 1000, 0, {})
    assert rm.check("BTC", 1000, acct, stop_pct=1).target_usd == pytest.approx(1000)  # off: unchanged
    s.max_risk_per_trade_pct = 1.0
    cap = 1000 * 1.0 / (1 + 0.13)  # 1% stop + 0.13% round trip
    assert rm.check("BTC", 1000, acct, stop_pct=1).target_usd == pytest.approx(cap, rel=1e-6)
    assert rm.check("BTC", 1000, acct, stop_pct=None).target_usd == pytest.approx(1000 / (s.max_stop_loss_pct + 0.13), rel=1e-6)


def test_daily_loss_limit_blocks_new_risk_but_allows_exit(stack):
    s, data, broker, ex = stack
    ex.set_target("BTC", 10_000, stop_loss_pct=10)
    data.prices["BTC"] = 94.0  # -6 % on 1x: beyond the 5 % daily limit, inside the stop
    assert ex.set_target("ETH", 1000, stop_loss_pct=2)["status"] == "rejected"
    assert ex.set_target("BTC", 0)["status"] == "executed"


def test_drawdown_halts_and_resume_clears(stack):
    s, data, broker, ex = stack
    ex.set_target("BTC", 30_000, stop_loss_pct=10)  # 3x, clamped per coin to 1x
    ex.set_target("ETH", 10_000, stop_loss_pct=10)
    data.prices.update(BTC=91.0, ETH=9.1)
    broker.state["protection"].clear()
    ex.risk.state["high_water_mark"] = 12_500  # as if equity had been higher before
    ex.account()
    assert ex.risk.state["halted"]
    assert ex.set_target("BTC", 20_000, stop_loss_pct=2)["status"] == "rejected"
    ex.flatten_all()
    assert not broker.account().positions
    ex.risk.resume(broker.account().equity)
    assert not ex.risk.state["halted"]


def test_paper_stop_triggers(stack):
    s, data, broker, ex = stack
    ex.set_target("BTC", 5000, stop_loss_pct=2)
    data.prices["BTC"] = 97.0
    acct = broker.account()
    assert "BTC" not in acct.positions
    assert acct.equity == pytest.approx(10_000 - 150)


def test_dry_run_places_nothing(stack):
    s, data, broker, ex = stack
    ex.dry_run = True
    assert ex.set_target("BTC", 5000, stop_loss_pct=2)["status"] == "dry_run"
    assert not broker.account().positions


def test_risk_check_reduction_always_allowed(tmp_path):
    s = Settings(state_dir=tmp_path, coins=["BTC"])
    rm = RiskManager(s)
    rm.halt("test")
    acct = AccountState(1000, 0, 0, {"BTC": Position("BTC", 10, 100, 100)})
    assert rm.check("BTC", 500, acct).approved
    assert not rm.check("BTC", 1500, acct).approved


# ------------------------------------------------------------------ agent loop with a scripted model
class _Obj:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class ScriptedClient:
    """Stands in for the OpenAI/DeepSeek client: replays canned assistant turns."""

    def __init__(self, turns):
        self.turns = list(turns)
        self.requests = []
        self.chat = _Obj(completions=_Obj(create=self._create))

    def _create(self, **kw):
        self.requests.append(json.loads(json.dumps(kw["messages"])))
        turn = self.turns.pop(0)
        calls = [
            _Obj(id=f"call_{i}", function=_Obj(name=name, arguments=json.dumps(args)))
            for i, (name, args) in enumerate(turn.get("calls", []))
        ]
        msg = _Obj(content=turn.get("text", ""), tool_calls=calls or None, reasoning_content=turn.get("reasoning"))
        return _Obj(choices=[_Obj(message=msg, finish_reason="tool_calls" if calls else "stop")], usage=_Obj(prompt_tokens=10, completion_tokens=5))


def test_agent_cycle_executes_tools_and_journals(stack):
    from hyperbot.agent import TradingAgent

    s, data, broker, ex = stack
    client = ScriptedClient(
        [
            {"reasoning": "check the account first", "calls": [("get_account", {})]},
            {
                "calls": [
                    ("set_target_position", {"coin": "BTC", "target_usd": 2000, "stop_loss_pct": 3, "take_profit_pct": 0, "thesis": "test"}),
                    ("set_target_position", {"coin": "DOGE", "target_usd": 500, "stop_loss_pct": 3, "take_profit_pct": 0, "thesis": "not allowed"}),
                ]
            },
            {"text": "Opened a small BTC long."},
        ]
    )
    summary = TradingAgent(s, ex, data, client=client).run_cycle()
    assert summary["report"] == "Opened a small BTC long."
    assert summary["actions"][0]["result"]["status"] == "executed"
    assert "error" in summary["actions"][1]["result"]  # DOGE is refused before it reaches the broker
    assert broker.account().positions["BTC"].notional == pytest.approx(2000)
    # The model's reasoning and every tool result are sent back on the next request.
    second = client.requests[1]
    assert second[2]["reasoning_content"] == "check the account first"
    assert second[3]["role"] == "tool" and "equity_usd" in second[3]["content"]
    assert Journal(s.state_dir).tail(1)[0]["kind"] == "agent_cycle"


# ------------------------------------------------------------------ autopilot
def _card(rows):
    base = {"oos_trades": 20, "oos_folds": 3, "oos_folds_positive": 3, "fitted_sharpe": 1.0, "atr_pct": 1.0, "live_params": {}}
    return {"generated": "2026-01-01T00:00:00+00:00", "days": 180, "rows": [{**base, **r} for r in rows]}


def test_rule_selection_and_playbook_validation(stack):
    from hyperbot.auto import make_playbook, rule_based_allocations

    s, *_ = stack
    card = _card(
        [
            {"coin": "BTC", "interval": "4h", "strategy": "tsmom", "oos_sharpe": 1.5},
            {"coin": "BTC", "interval": "1h", "strategy": "macd", "oos_sharpe": -1.0},
            {"coin": "ETH", "interval": "4h", "strategy": "ema_cross", "oos_sharpe": 0.9, "oos_folds_positive": 1},
        ]
    )
    allocs = rule_based_allocations(s, card)
    assert [(a["coin"], a["strategy"]) for a in allocs] == [("BTC", "tsmom")]
    pb, warnings = make_playbook(
        s,
        card,
        [
            {"coin": "btc", "interval": "4h", "strategy": "tsmom", "weight": 2.5, "stop_loss_pct": 0},
            {"coin": "ETH", "interval": "4h", "strategy": "ema_cross", "weight": 5, "stop_loss_pct": 50},
            {"coin": "DOGE", "interval": "4h", "strategy": "tsmom", "weight": 1, "stop_loss_pct": 2},
            {"coin": "BTC", "interval": "1h", "strategy": "nonsense", "weight": 1, "stop_loss_pct": 2},
        ],
        risk_scale=7,
        source="llm",
    )
    assert [a["coin"] for a in pb["allocations"]] == ["BTC", "ETH"]
    assert sum(a["weight"] for a in pb["allocations"]) <= s.max_leverage + 1e-6
    assert pb["allocations"][0]["stop_loss_pct"] == 3.0  # 3 x ATR
    assert pb["allocations"][1]["stop_loss_pct"] == s.max_stop_loss_pct
    assert pb["risk_scale"] == 1.0
    assert len(warnings) >= 2


def test_portfolio_runner_follows_signals_and_blocks_after_stop(stack, monkeypatch):
    from hyperbot import auto

    s, data, broker, ex = stack
    signal = {"v": 1.0}
    monkeypatch.setattr(auto, "load_history", lambda *a, **k: make_df(n=50))
    monkeypatch.setattr(auto, "get_strategy", lambda name, **p: Fixed(signal["v"]))
    pb = {"risk_scale": 0.5, "allocations": [{"coin": "BTC", "interval": "1h", "strategy": "x", "params": {}, "weight": 0.8, "stop_loss_pct": 2.0}]}
    runner = auto.PortfolioRunner(s, ex)

    assert runner.step(pb)[0]["status"] == "executed"
    assert broker.account().positions["BTC"].notional == pytest.approx(4000)  # 0.8 x 0.5 x 10k
    stop = broker.get_protection("BTC")["stop_px"]

    data.prices["BTC"] = 99.0  # the stop must not be dragged down with the price
    assert runner.step(pb)[0]["status"] == "hold"
    assert broker.get_protection("BTC")["stop_px"] == stop

    data.prices["BTC"] = 97.0  # stop hit
    assert runner.step(pb)[0]["status"] == "noop"
    assert "BTC" not in broker.account().positions
    assert runner.step(pb)[0]["status"] == "noop"  # still long signal: stays out

    signal["v"] = -1.0  # the strategy changes side: the direction lock holds it flat for a while
    assert runner.step(pb)[0]["status"] == "noop"
    assert "BTC" not in broker.account().positions
    runner.state["sides"]["BTC"]["exited"] -= s.flip_lock_hours * 3600 + 1  # lock over: trading resumes
    assert runner.step(pb)[0]["status"] == "executed"
    assert broker.account().positions["BTC"].size < 0

    assert runner.step({"allocations": []})[0]["status"] == "executed"  # empty playbook = flat
    assert not broker.account().positions


def test_direction_lock_closes_instead_of_flipping_and_shows_in_the_playbook(stack, monkeypatch):
    from hyperbot import auto

    s, data, broker, ex = stack
    signal = {"v": 1.0}
    monkeypatch.setattr(auto, "load_history", lambda *a, **k: make_df(n=50))
    monkeypatch.setattr(auto, "get_strategy", lambda name, **p: Fixed(signal["v"]))
    pb = {"risk_scale": 0.5, "allocations": [{"coin": "BTC", "interval": "1h", "strategy": "x", "params": {}, "weight": 0.8, "stop_loss_pct": 5.0}]}
    runner = auto.PortfolioRunner(s, ex)
    runner.step(pb)
    assert broker.account().positions["BTC"].size > 0

    signal["v"] = -1.0  # the manager or the rule wants the other side while the long is still open
    res = runner.step(pb)[0]
    assert "BTC" not in broker.account().positions  # closed, not flipped
    assert any("direction lock" in p for p in res["signals"])
    assert runner.step(pb)[0]["status"] == "noop"  # and stays flat during the lock
    assert "BTC" in runner.flip_locked("BTC", -1, 0.0) or "no short" in runner.flip_locked("BTC", -1, 0.0)

    signal["v"] = 1.0  # the same side as before is not locked
    assert runner.step(pb)[0]["status"] == "executed"
    assert broker.account().positions["BTC"].size > 0

    s.flip_lock_hours = 0.0  # off: the old behaviour, a straight flip
    signal["v"] = -1.0
    runner.step(pb)
    assert broker.account().positions["BTC"].size < 0


def test_watcher_paces_the_reviews_it_starts(stack):
    import threading
    import types

    from hyperbot import auto
    from hyperbot.watcher import MarketWatcher

    s, data, broker, ex = stack
    pilot = types.SimpleNamespace(lock=threading.Lock(), executor=ex, runner=auto.PortfolioRunner(s, ex))
    w = MarketWatcher(s, pilot, log=lambda m: None, binance=False)
    evs = [{"coin": "ETH", "kind": "flow_burst", "what": "ETH flow against us", "at_stake_usd": 50.0, "always_review": True}]
    w.events = lambda now: [dict(e) for e in evs]
    t0 = 1_000_000.0
    assert w.decide(t0) is not None  # the first one wakes the manager
    w.last_event.clear()
    assert w.decide(t0 + 60) is None  # a minute later: paced, no second review
    assert w.decide(t0 + 60 * s.watch_review_gap_min + 1) is not None  # the gap has passed: reviewed
    t1 = t0 + 60 * s.watch_review_gap_min + 1
    evs[0].update(kind="winner", dedupe="ETH|1")  # winners are time-critical: the short gap
    w.last_event.clear()
    assert w.decide(t1 + 60) is None
    assert w.decide(t1 + 60 * s.watch_review_gap_fast_min + 1) is not None


def test_net_deposits_count_the_fee_on_a_transfer_out():
    from hyperbot.exchange import HyperliquidBroker

    b = HyperliquidBroker.__new__(HyperliquidBroker)
    b.address = "0xme"
    b.info = type("I", (), {"post": lambda self, path, body: [
        {"delta": {"type": "deposit", "usdc": "100"}},
        {"delta": {"type": "send", "user": "0xme", "destination": "0x2000", "token": "USDC", "amount": "15.0", "fee": "1.0", "feeToken": "USDC"}},
        {"delta": {"type": "withdraw", "usdc": "24.0", "fee": "1.0"}},
    ]})()
    assert b.net_deposits() == pytest.approx(100 - 16 - 25)


def test_owner_can_ask_for_a_review_through_the_api(stack, monkeypatch):
    from hyperbot import auto
    from hyperbot.service import Service

    s, data, broker, ex = stack
    card = _card([{"coin": "BTC", "interval": "4h", "strategy": "tsmom", "oos_sharpe": 1.5}])
    card["generated"] = auto.utc_now().isoformat()
    monkeypatch.setattr(auto, "load_scorecard", lambda s_: card)
    monkeypatch.setattr(auto, "load_history", lambda *a, **k: make_df(n=50))
    monkeypatch.setattr(auto, "get_strategy", lambda name, **p: Fixed(1.0))
    pilot = auto.AutoPilot(s, ex, use_llm=False, log=lambda m: None)
    reviews = []
    original = pilot.manage
    monkeypatch.setattr(pilot, "manage", lambda c, fresh, event="", **k: (reviews.append(event), original(c, fresh, event, **k))[1])
    svc = Service(s, executor=ex, runner=pilot.runner)
    asked = lambda: [e for e in reviews if "owner asked" in e]  # routine reviews (e.g. after research) are not counted

    pilot.tick()
    pilot.tick()
    assert not asked()

    assert svc.call("review_now", {"note": "is BTC still a short?"})["status"] == "requested"
    pilot.tick()
    assert len(asked()) == 1 and "BTC still a short" in asked()[0]

    svc.call("review_now", {})  # again straight away: capped, no second paid review
    pilot.tick()
    assert len(asked()) == 1
    pilot.last_owner_review -= auto.AutoPilot.OWNER_REVIEW_GAP + 1
    svc.call("review_now", {})
    pilot.tick()
    assert len(asked()) == 2


def test_runner_reuses_signals_until_a_new_bar_closes_and_survives_a_bad_coin(stack, monkeypatch):
    from hyperbot import auto

    s, data, broker, ex = stack
    fetches = []
    fresh = make_df(n=300)
    fresh.index = pd.date_range(end=pd.Timestamp.now(tz="UTC").floor("4h") - pd.Timedelta(hours=4), periods=300, freq="4h")

    def history(coin, interval, days, d):
        fetches.append(coin)
        if coin == "ETH":
            raise RuntimeError("HTTP 429")
        return fresh

    monkeypatch.setattr(auto, "load_history", history)
    monkeypatch.setattr(auto, "get_strategy", lambda name, **p: Fixed(1.0))
    s.vol_target_pct = s.net_beta_cap = 0.0  # this test is about signal caching, not sizing
    runner = auto.PortfolioRunner(s, ex)
    pb = {"allocations": [{"coin": c, "interval": "4h", "strategy": "x", "params": {}, "weight": 0.5, "stop_loss_pct": 3.0} for c in ("BTC", "ETH")]}
    t1 = runner.targets(pb)
    assert t1["BTC"]["fraction"] == pytest.approx(0.5)  # ETH's failure does not stop BTC
    assert t1["ETH"].get("unknown") is True  # and ETH is held as it is, not treated as flat
    assert ex.journal.tail(5, kind="error")
    runner.targets(pb)
    assert fetches.count("BTC") == 1  # the last bar is still the latest closed one: no new download


def test_net_beta_cap_shrinks_the_dominant_side():
    from hyperbot.overlay import cap_net_beta

    w = {"BTC": -0.8, "ETH": -0.6, "SOL": -0.4, "XMR": 0.3}  # a crowded short book with one long hedge
    beta = {"BTC": 1.0, "ETH": 1.2, "SOL": 1.5, "XMR": 0.5}
    out, before, after = cap_net_beta(w, beta, 1.0)
    assert before == pytest.approx(-0.8 - 0.72 - 0.6 + 0.15)
    assert after == pytest.approx(-1.0)
    assert out["XMR"] == 0.3  # the hedge is untouched
    assert out["BTC"] / w["BTC"] == pytest.approx(out["SOL"] / w["SOL"])  # shorts shrunk together
    same, b, a = cap_net_beta({"BTC": -0.5}, beta, 1.0)
    assert same == {"BTC": -0.5} and b == a  # inside the cap: unchanged


def test_vol_target_scales_the_book_within_limits():
    from hyperbot.overlay import portfolio_vol, vol_scale

    daily = 0.03  # 3% a day on one coin -> about 57% a year
    cov = pd.DataFrame([[(daily ** 2) / 6]], index=["BTC"], columns=["BTC"])
    assert portfolio_vol({"BTC": 1.0}, cov) == pytest.approx(daily * np.sqrt(365), rel=1e-6)
    scale, vol = vol_scale({"BTC": 1.0}, cov, 0.40, 2.0, None)
    assert scale == pytest.approx(0.40 / vol)  # shrink to 40%
    assert vol_scale({"BTC": 0.1}, cov, 0.40, 2.0, None)[0] == 2.0  # a tiny book is grown at most 2x
    assert vol_scale({"BTC": 1.0}, cov, 0.40, 2.0, scale * 1.1)[0] == pytest.approx(scale * 1.1)  # inside the 20% band: kept


def test_runner_applies_the_overlay_to_a_crowded_short_book(stack, monkeypatch):
    from hyperbot import auto

    s, data, broker, ex = stack
    rng = np.random.default_rng(5)
    idx = pd.date_range(end=pd.Timestamp.now(tz="UTC").floor("4h") - pd.Timedelta(hours=4), periods=600, freq="4h")
    common = rng.normal(0, 0.012, len(idx))
    def frame(noise):
        close = 100 * np.exp(np.cumsum(common + rng.normal(0, noise, len(idx))))
        return pd.DataFrame({"open": close, "high": close * 1.001, "low": close * 0.999, "close": close, "volume": 1.0, "funding": 0.0}, index=idx)
    frames = {"BTC": frame(0.002), "ETH": frame(0.004), "SOL": frame(0.006)}
    monkeypatch.setattr(auto, "load_history", lambda coin, interval, days, d: frames[coin])
    monkeypatch.setattr(auto, "get_strategy", lambda name, **p: Fixed(-1.0))
    s.vol_target_pct, s.net_beta_cap = 0.0, 1.0
    runner = auto.PortfolioRunner(s, ex)
    pb = {"allocations": [{"coin": c, "interval": "4h", "strategy": "x", "params": {}, "weight": 0.8, "stop_loss_pct": 3.0} for c in frames]}
    t = runner.targets(pb)
    assert sum(abs(x["fraction"]) for x in t.values()) < 2.4 * 0.75  # three -0.8 shorts (~2.4x, beta ~1) cut to ~1x
    assert runner.state["overlay"]["net_beta_capped"] is True and runner.state["overlay"]["net_beta_after"] == pytest.approx(-1.0, abs=1e-6)
    assert any("risk overlay" in p for p in t["BTC"]["parts"])


def test_a_failed_fetch_holds_the_position_instead_of_closing_it(stack, monkeypatch):
    from hyperbot import auto

    s, data, broker, ex = stack
    ex.set_target("BTC", 5000, stop_loss_pct=5)
    runner = auto.PortfolioRunner(s, ex)
    runner.state["applied"]["BTC"] = 1

    def broken(*a, **k):
        raise RuntimeError("HTTP 429")  # just after a restart: no cached signal yet

    monkeypatch.setattr(auto, "load_history", broken)
    pb = {"allocations": [{"coin": "BTC", "interval": "4h", "strategy": "x", "params": {}, "weight": 0.5, "stop_loss_pct": 5.0}]}
    res = runner.step(pb)
    assert broker.account().positions["BTC"].notional == pytest.approx(5000)  # still held
    assert res[0]["status"] == "hold" and "unavailable" in res[0]["signals"][0]


def test_history_falls_back_to_the_cache_when_the_exchange_fails(tmp_path):
    from hyperbot import data as hd

    path = tmp_path / "x.csv"
    idx = pd.date_range("2026-01-01", periods=5, freq="1h", tz="UTC")
    pd.DataFrame({"close": [1.0, 2, 3, 4, 5]}, index=idx).rename_axis("time").to_csv(path)

    def fail(a, b):
        raise RuntimeError("HTTP 503")

    out = hd._cached_fetch(path, fail, 0, int(idx[-1].timestamp() * 1000) + 3_600_000, 3_600_000, refresh=False)
    assert len(out) == 5 and out["close"].iloc[-1] == 5


def test_runner_ignores_legs_on_a_timeframe_that_was_switched_off(stack, monkeypatch):
    from hyperbot import auto

    s, data, broker, ex = stack
    s.research_intervals = ["1h", "4h"]  # the 15m day sleeve is off
    monkeypatch.setattr(auto, "load_history", lambda *a, **k: make_df(n=50))
    monkeypatch.setattr(auto, "get_strategy", lambda name, **p: Fixed(1.0))
    leg = {"coin": "BTC", "strategy": "x", "params": {}, "weight": 0.5, "stop_loss_pct": 3.0}
    targets = auto.PortfolioRunner(s, ex).targets({"allocations": [{**leg, "interval": "15m"}, {**leg, "coin": "ETH", "interval": "4h"}]})
    assert "BTC" not in targets and targets["ETH"]["fraction"] == pytest.approx(0.5)


def test_stop_out_cooldown_survives_a_new_playbook(stack, monkeypatch):
    from hyperbot import auto

    s, data, broker, ex = stack
    monkeypatch.setattr(auto, "load_history", lambda *a, **k: make_df(n=50))
    monkeypatch.setattr(auto, "get_strategy", lambda name, **p: Fixed(1.0))
    pb = {"risk_scale": 0.5, "allocations": [{"coin": "BTC", "interval": "1h", "strategy": "x", "params": {}, "weight": 0.8, "stop_loss_pct": 2.0}]}
    runner = auto.PortfolioRunner(s, ex)
    runner.step(pb)
    data.prices["BTC"] = 97.0  # stopped out of the long
    runner.step(pb)
    assert "BTC" not in broker.account().positions
    assert runner.cooling("BTC") == 1

    runner.state["blocked"].clear()  # what writing a new playbook does
    assert runner.step(pb)[0]["status"] == "noop"  # the cooldown still holds the long side shut
    assert "BTC" not in broker.account().positions

    runner.state["cooldown"]["BTC"]["until"] = 0  # cooldown over
    assert runner.step(pb)[0]["status"] == "executed"
    assert broker.account().positions["BTC"].size > 0


def test_stop_out_cooldown_can_be_turned_off(stack, monkeypatch):
    from hyperbot import auto

    s, data, broker, ex = stack
    s.stop_cooldown_hours = 0.0
    monkeypatch.setattr(auto, "load_history", lambda *a, **k: make_df(n=50))
    monkeypatch.setattr(auto, "get_strategy", lambda name, **p: Fixed(1.0))
    pb = {"risk_scale": 0.5, "allocations": [{"coin": "BTC", "interval": "1h", "strategy": "x", "params": {}, "weight": 0.8, "stop_loss_pct": 2.0}]}
    runner = auto.PortfolioRunner(s, ex)
    runner.step(pb)
    data.prices["BTC"] = 97.0
    runner.step(pb)
    runner.state["blocked"].clear()
    assert runner.step(pb)[0]["status"] == "executed"  # old behaviour: a new playbook re-enters at once


def test_track_record_rebuilds_trades_from_fills_and_tags_strategies():
    from hyperbot import auto

    t0 = 1_763_600_000_000  # ms
    iso = lambda ms: auto.datetime.fromtimestamp(ms / 1000, auto.timezone.utc).isoformat()
    playbooks = [
        {"time": iso(t0 - 60_000), "allocations": [{"coin": "BTC", "interval": "4h", "strategy": "ema_cross"}, {"coin": "ETH", "interval": "15m", "strategy": "carry_trend"}]},
    ]
    f = lambda coin, side, sz, pnl, fee, dt: {"coin": coin, "side": side, "sz": str(sz), "closedPnl": str(pnl), "fee": str(fee), "time": t0 + dt}
    fills = [
        f("BTC", "A", 0.01, 0, 0.1, 0),           # open short
        f("BTC", "B", 0.005, 3.0, 0.05, 3_600_000),  # partial cover
        f("BTC", "B", 0.005, 3.0, 0.05, 7_200_000),  # closed: +6 - 0.2 fees
        f("ETH", "B", 1.0, 0, 0.2, 0),             # long
        f("ETH", "A", 2.0, -5.0, 0.4, 600_000),    # flips to short with a loss
        f("ETH", "B", 1.0, 1.0, 0.2, 1_200_000),   # short closed
    ]
    r = auto.track_record(fills, playbooks)
    assert r["closed_trades"] == 3
    btc = [t for t in r["trades"] if t["coin"] == "BTC"][0]
    assert btc["side"] == "short" and btc["pnl_usd"] == pytest.approx(5.8) and btc["hours"] == 2.0
    assert btc["legs"] == ["ema_cross@4h"]
    eth = [t for t in r["trades"] if t["coin"] == "ETH"]
    assert [t["side"] for t in eth] == ["long", "short"]
    assert eth[0]["pnl_usd"] == pytest.approx(-5.6) and eth[1]["pnl_usd"] == pytest.approx(0.8)
    assert r["by_strategy"]["carry_trend@15m"]["trades"] == 2 and r["by_strategy"]["carry_trend@15m"]["pnl_usd"] == pytest.approx(-4.8)
    assert r["net_pnl_usd"] == pytest.approx(1.0)
    assert not r["still_open"]


def test_track_record_tool_on_a_paper_account(stack):
    from hyperbot import auto

    s, data, broker, ex = stack
    agent = auto.PortfolioAgent(s, ex, data, client=object(), runner=auto.PortfolioRunner(s, ex))
    assert "get_track_record" in {t["name"] for t in agent.tool_defs}
    assert agent.tool_get_track_record({"days": 7})["closed_trades"] == 0


def test_autopilot_falls_back_to_rules_without_llm(stack, monkeypatch):
    from hyperbot import auto

    s, data, broker, ex = stack
    card = _card([{"coin": "BTC", "interval": "4h", "strategy": "tsmom", "oos_sharpe": 1.5}])
    card["generated"] = auto.utc_now().isoformat()
    monkeypatch.setattr(auto, "build_scorecard", lambda *a, **k: card)
    monkeypatch.setattr(auto, "load_history", lambda *a, **k: make_df(n=50))
    monkeypatch.setattr(auto, "get_strategy", lambda name, **p: Fixed(1.0))
    pilot = auto.AutoPilot(s, ex, use_llm=False, log=lambda m: None)
    monkeypatch.setattr(auto, "load_scorecard", lambda s_: None)
    results = pilot.tick()
    assert results[0]["status"] == "executed"
    assert auto.load_playbook(s)["source"] == "rules"
    assert broker.account().positions["BTC"].notional == pytest.approx(10_000)


def test_portfolio_agent_sets_playbook(stack, monkeypatch):
    from hyperbot import auto

    s, data, broker, ex = stack
    card = _card([{"coin": "BTC", "interval": "4h", "strategy": "tsmom", "oos_sharpe": 1.5}])
    monkeypatch.setattr(auto, "load_scorecard", lambda s_: card)
    client = ScriptedClient(
        [
            {"calls": [("get_research", {}), ("get_playbook", {})]},
            {"calls": [("set_playbook", {"allocations": [{"coin": "BTC", "interval": "4h", "strategy": "tsmom", "weight": 0.5, "stop_loss_pct": 0}], "risk_scale": 0.8, "rationale": "best oos"})]},
            {"text": "Running BTC momentum at half weight."},
        ]
    )
    agent = auto.PortfolioAgent(s, ex, data, client=client, runner=auto.PortfolioRunner(s, ex))
    names = {t["function"]["name"] for t in client_tools(agent)}
    assert "set_playbook" in names and "set_target_position" not in names
    summary = agent.run_cycle()
    assert summary["actions"][0]["result"]["status"] == "saved"
    pb = auto.load_playbook(s)
    assert pb["source"] == "llm" and pb["risk_scale"] == 0.8 and pb["allocations"][0]["weight"] == 0.5


def client_tools(agent):
    from hyperbot.agent import openai_tools

    return openai_tools(agent.tool_defs)


# ------------------------------------------------------------------ realistic simulation
def test_walk_book_and_impact():
    from hyperbot.exchange import sqrt_impact_bps, walk_book

    asks = [(100.0, 1.0), (101.0, 1.0), (102.0, 1.0)]
    assert walk_book(asks, 0.5) == pytest.approx(100.0)
    assert walk_book(asks, 2.0) == pytest.approx(100.5)
    assert walk_book(asks, 6.0) > 102.0  # bigger than the visible book: worse than the last level
    assert walk_book([], 1.0) is None
    small, big = sqrt_impact_bps(1e4, 1e9, 3.0), sqrt_impact_bps(1e6, 1e9, 3.0)
    assert big == pytest.approx(small * 10)  # 100x the size, 10x the impact
    assert sqrt_impact_bps(1e4, 0, 3.0) == 0.0


class BookData(FakeData):
    """Fake market with an order book, volume and funding."""

    def book_levels(self, coin):
        m = self.prices[coin]
        return [(m * 0.999, 10.0), (m * 0.99, 100.0)], [(m * 1.001, 10.0), (m * 1.01, 100.0)]

    def asset_contexts(self):
        return {c: {"volume_24h_usd": 1e8, "funding_hourly": 0.0001} for c in self.prices}

    def daily_vol_pct(self, coin):
        return 4.0


def test_paper_fills_pay_spread_depth_impact_and_funding(tmp_path):
    import time as _time

    s = Settings(state_dir=tmp_path, coins=["BTC"], paper_equity=1_000_000, taker_fee=0.0, max_leverage=3)
    data = BookData()
    broker = PaperBroker(s, data)
    f1 = broker.market("BTC", 5.0)  # $500: inside the first level
    assert f1.price > 100.1  # spread plus a little impact
    f2 = broker.market("BTC", 50.0)  # $5,000: eats into the second level
    assert f2.price > f1.price  # deeper book + bigger impact + pressure from the first buy
    costs = broker.state["costs"]
    assert costs["spread_and_depth"] > 0 and costs["impact"] > 0
    # Selling straight after a buy gets no rebate from our own buy pressure.
    sell = broker.market("BTC", -5.0)
    assert sell.price < 99.9
    # Funding: a long pays when the rate is positive.
    broker.state["funding_time"] = _time.time() - 2 * 3600
    before = broker.state["cash"]
    broker.account()
    assert broker.state["cash"] < before
    assert costs["funding"] == pytest.approx(50.0 * 100.0 * 0.0001 * 2, rel=0.01)


def test_sim_tracker_reports(tmp_path):
    from hyperbot.sim import SimTracker

    s = Settings(state_dir=tmp_path, coins=["BTC", "ETH"], paper_equity=5000, taker_fee=0.0, slippage_bps=0.0)
    data = FakeData()
    broker = PaperBroker(s, data)
    tracker = SimTracker(s, broker)
    broker.market("BTC", 25.0)  # $2,500 long
    tracker.record(broker.account(), data.mids())
    data.prices.update(BTC=110.0, ETH=9.0)
    tracker.record(broker.account(), data.mids())
    rep = tracker.report()
    assert rep["starting_amount"] == 5000
    assert rep["trading_return_pct"] == pytest.approx(5.0)  # +10% on half the account
    assert rep["buy_and_hold_return_pct"] == pytest.approx(0.0)  # +10% and -10%
    assert rep["trades"] == 1


# ------------------------------------------------------------------ service, API
@pytest.fixture
def service(stack, monkeypatch):
    from hyperbot import service as svc_mod

    s, data, broker, ex = stack
    monkeypatch.setattr(svc_mod, "make_broker", lambda settings: broker)
    svc = svc_mod.Service(s)
    svc.data = svc.tools.data = data
    return svc


def test_service_trades_through_risk_engine(service):
    assert service.call("account")["equity_usd"] == 10_000
    r = service.call("set_target", {"coin": "BTC", "target_usd": "50000", "stop_loss_pct": 2})
    assert r["status"] == "executed" and r["approved_target_usd"] == pytest.approx(10_000)  # clamped
    assert service.call("set_target", {"coin": "DOGE", "target_usd": 100, "stop_loss_pct": 2})["status"] == "rejected"
    assert service.call("kill")["halted"] is True
    assert service.call("account")["positions"] == []
    assert service.call("set_target", {"coin": "BTC", "target_usd": 100, "stop_loss_pct": 2})["status"] == "rejected"
    assert service.call("resume") == {"halted": False}
    assert "error" in service.call("nope")
    assert "error" in service.call("signals", {})  # missing argument comes back as an error, not a crash
    assert "ema_cross" in service.call("strategies")


def test_api_auth_and_methods(service):
    from fastapi.testclient import TestClient

    from hyperbot.api import create_app

    client = TestClient(create_app(service, token="secret"))
    assert client.get("/health").json()["ok"] is True
    assert client.get("/v1/account").status_code == 401
    h = {"Authorization": "Bearer secret"}
    assert client.get("/v1/account", headers=h).json()["equity_usd"] == 10_000
    assert "set_target" in client.get("/v1", headers=h).json()["operations"]
    assert client.get("/v1/set_target", headers=h).status_code == 405  # trading needs POST
    r = client.post("/v1/set_target", headers=h, json={"coin": "ETH", "target_usd": -1000, "stop_loss_pct": 3})
    assert r.json()["status"] == "executed"
    assert client.post("/v1/unknown", headers=h, json={}).status_code == 404
    for path in ("/docs", "/redoc", "/openapi.json"):  # a public server publishes no map of itself
        assert client.get(path).status_code in (401, 404), path


# ------------------------------------------------------------------ order-book recorder
def test_recorder_compacts_messages_and_writes_hourly_files(tmp_path):
    from hyperbot import recorder

    book = {"channel": "l2Book", "data": {"coin": "BTC", "time": 1763650000123, "levels": [
        [{"px": "60000", "sz": "1.5", "n": 3}, {"px": "59999", "sz": "2", "n": 1}],
        [{"px": "60001", "sz": "0.5", "n": 2}],
    ]}}
    trades = {"channel": "trades", "data": [
        {"coin": "BTC", "side": "B", "px": "60001", "sz": "0.1", "time": 1763650000456, "tid": 7, "hash": "0xabc", "users": ["0x1", "0x2"]},
    ]}
    b = recorder.compact(book, levels=1, recv_ms=1763650000200)
    assert b == [{"t": 1763650000123, "rt": 1763650000200, "ch": "book", "c": "BTC", "b": [[60000.0, 1.5, 3]], "a": [[60001.0, 0.5, 2]]}]
    t = recorder.compact(trades, recv_ms=1763650000500)
    assert t[0]["s"] == "B" and t[0]["px"] == 60001.0 and "users" not in t[0] and "hash" not in t[0]
    assert recorder.compact({"channel": "subscriptionResponse", "data": {}}) == []

    w = recorder.HourlyWriter(tmp_path)
    for rec in b + t:
        w.write(rec)
    w.write({"t": 1763653600000, "rt": 1763653600000, "ch": "gap", "why": "test"})  # next hour: new file
    w.close()
    files = sorted(tmp_path.rglob("*.jsonl.gz"))
    assert len(files) == 2
    back = list(recorder.read_records(files))
    assert [r["ch"] for r in back] == ["book", "trade", "gap"]


def test_recorder_exports_parquet_by_channel_coin_and_day(tmp_path):
    pytest.importorskip("pyarrow")
    from hyperbot import recorder

    w = recorder.HourlyWriter(tmp_path / "raw")
    t0 = 1763650000000  # 2025-11-20, long past: never "the current hour"
    w.write({"t": t0, "rt": t0, "ch": "bbo", "c": "BTC", "b": [100.0, 1.0, 2], "a": [101.0, 2.0, 1]})
    w.write({"t": t0 + 1, "rt": t0 + 1, "ch": "trade", "c": "BTC", "s": "B", "px": 101.0, "sz": 0.5, "id": 1})
    w.write({"t": t0 + 2, "rt": t0 + 2, "ch": "l2s", "c": "ETH", "b": [[10.0, 1.0, 1]], "a": [[11.0, 1.0, 1]]})
    w.close()
    assert recorder.export_parquet(tmp_path / "raw", tmp_path / "pq", log=lambda m: None) == 3
    bbo = pd.read_parquet(next((tmp_path / "pq" / "bbo" / "coin=BTC").rglob("data.parquet")))
    assert bbo.loc[0, "b_px"] == 100.0 and bbo.loc[0, "a_sz"] == 2.0
    l2 = pd.read_parquet(next((tmp_path / "pq" / "l2s" / "coin=ETH").rglob("data.parquet")))
    assert json.loads(l2.loc[0, "b"]) == [[10.0, 1.0, 1]]


def test_recorder_service_prunes_old_days_and_guards_downloads(tmp_path):
    import threading
    import urllib.error
    import urllib.request
    from datetime import datetime, timezone
    from http.server import ThreadingHTTPServer

    from hyperbot.recorder_service import make_handler, prune

    for day in ("20261001", "20261120", "20261121"):
        (tmp_path / day).mkdir()
        (tmp_path / day / "07.jsonl.gz").write_bytes(b"x" * 10)
    assert prune(tmp_path, 30, now=datetime(2026, 11, 21, tzinfo=timezone.utc)) == ["20261001"]
    assert not (tmp_path / "20261001").exists() and (tmp_path / "20261120").exists()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(tmp_path, "tok"))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"

    def get(path, token=None):
        req = urllib.request.Request(base + path, headers={"Authorization": f"Bearer {token}"} if token else {})
        try:
            with urllib.request.urlopen(req, timeout=5) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            return e.code, b""

    try:
        assert get("/health")[0] == 200
        assert get("/files")[0] == 401 and get("/files", "wrong")[0] == 401
        code, body = get("/files", "tok")
        assert code == 200 and {r["path"] for r in json.loads(body)} == {"20261120/07.jsonl.gz", "20261121/07.jsonl.gz"}
        assert get("/files/20261121/07.jsonl.gz", "tok") == (200, b"x" * 10)
        assert get("/files/../secret", "tok")[0] == 404 and get("/files/20261121/..%2F..%2Fx", "tok")[0] == 404
    finally:
        srv.shutdown()


def test_recorder_subscribes_to_book_and_trades():
    from hyperbot.recorder import subscriptions

    subs = subscriptions(["BTC", "ETH"])
    got = {(s["subscription"]["type"], s["subscription"].get("coin") or s["subscription"].get("c")) for s in subs}
    assert got == {(k, c) for k in ("bbo", "l2", "trades") for c in ("BTC", "ETH")}
    assert all("c" in s["subscription"] for s in subs if s["subscription"]["type"] == "l2")  # this feed names the coin "c"


def test_recorder_reads_best_price_and_compressed_book_diffs():
    import base64
    import zlib

    from hyperbot.recorder import compact

    bbo = {"channel": "bbo", "data": {"coin": "BTC", "time": 5, "bbo": [{"px": "100", "sz": "2", "n": 3}, None]}}
    assert compact(bbo, recv_ms=6) == [{"t": 5, "rt": 6, "ch": "bbo", "c": "BTC", "b": [100.0, 2.0, 3], "a": None}]

    snap = {"channel": "l2", "data": {"s": {"coin": "ETH", "time": 7, "levels": [[{"px": "10", "sz": "1", "n": 1}], [{"px": "11", "sz": "2", "n": 2}]]}}}
    assert compact(snap, recv_ms=8)[0] == {"t": 7, "rt": 8, "ch": "l2s", "c": "ETH", "b": [[10.0, 1.0, 1]], "a": [[11.0, 2.0, 2]]}

    diff = {"c": "ETH", "t": 9, "l": [[{"p": "10.5", "s": "3"}], []], "r": [[0], []]}
    co = zlib.compressobj(wbits=-15)
    packed = base64.b64encode(co.compress(json.dumps(diff).encode()) + co.flush()).decode()
    rec = compact({"channel": "l2", "data": {"c": packed}}, recv_ms=10)[0]
    assert rec == {"t": 9, "rt": 10, "ch": "l2d", "c": "ETH", "l": [[[10.5, 3.0]], []], "r": [[0], []]}
    assert compact({"channel": "l2", "data": {"u": diff}}, recv_ms=10)[0] == rec


def test_recorder_reads_binance_futures_streams():
    from hyperbot.recorder import BinanceCompactor, binance_symbol

    assert binance_symbol("BTC") == "BTCUSDT" and binance_symbol("kPEPE") == "1000PEPEUSDT"
    bn = BinanceCompactor(["BTC", "kPEPE"], bbo_ms=100)
    tick = lambda T, b: {"stream": "btcusdt@bookTicker", "data": {"e": "bookTicker", "s": "BTCUSDT", "b": str(b), "B": "1", "a": str(b + 1), "A": "2", "T": T, "E": T}}
    first = bn(tick(1000, 100), recv_ms=1001)
    assert first == [{"t": 1000, "rt": 1001, "ch": "bn_bbo", "c": "BTC", "b": [100.0, 1.0], "a": [101.0, 2.0]}]
    assert bn(tick(1050, 101)) == []  # within 100 ms of the last sample
    assert bn(tick(1100, 102))[0]["b"][0] == 102.0
    trade = {"data": {"e": "aggTrade", "s": "1000PEPEUSDT", "p": "0.01", "q": "500", "T": 5, "m": True, "a": 9}}
    assert bn(trade, recv_ms=6) == [{"t": 5, "rt": 6, "ch": "bn_trade", "c": "kPEPE", "s": "A", "px": 0.01, "sz": 500.0, "id": 9}]
    liq = {"data": {"e": "forceOrder", "E": 7, "o": {"s": "BTCUSDT", "S": "SELL", "ap": "99", "z": "0.5", "T": 7}}}
    assert bn(liq, recv_ms=8)[0] == {"t": 7, "rt": 8, "ch": "bn_liq", "c": "BTC", "s": "A", "px": 99.0, "sz": 0.5}
    depth = {"data": {"e": "depthUpdate", "s": "BTCUSDT", "T": 9, "b": [["100", "1"]], "a": [["101", "2"]]}}
    assert bn(depth, recv_ms=10)[0] == {"t": 9, "rt": 10, "ch": "bn_d5", "c": "BTC", "b": [[100.0, 1.0]], "a": [[101.0, 2.0]]}
    assert bn({"data": {"e": "aggTrade", "s": "DOGEUSDT", "p": "1", "q": "1", "T": 1}}) == []  # not a recorded coin
    mark = {"data": {"e": "markPriceUpdate", "E": 11, "s": "BTCUSDT", "p": "100.5", "i": "100.4", "r": "0.0001"}}
    assert bn(mark, recv_ms=12)[0] == {"t": 11, "rt": 12, "ch": "bn_mark", "c": "BTC", "mark": 100.5, "index": 100.4, "funding": 0.0001}


# ------------------------------------------------------------------ order-book watcher
def _watcher(tmp_path, positions, **settings):
    import threading
    import types

    from hyperbot.watcher import MarketWatcher

    s = Settings(state_dir=tmp_path, data_dir=tmp_path, **settings)
    journal = Journal(tmp_path)
    executor = types.SimpleNamespace(journal=journal, account=lambda: AccountState(1000.0, 1000.0, 0.0, positions))
    pilot = types.SimpleNamespace(lock=threading.Lock(), executor=executor, runner=types.SimpleNamespace(state={}, watcher_event=None))
    w = MarketWatcher(s, pilot, log=lambda m: None, binance=False)
    w.trend_side = lambda coin: 0  # no trend read (and no network) unless a test says otherwise
    return w, journal


def _watcher_event_text(runner):
    """Return human-readable watcher messages from the structured event queue."""
    pending = runner.watcher_event
    if isinstance(pending, str):
        return pending
    return " ".join(str(event.get("message") or "") for event in (pending or []))


def _feed(w, venue, coin, prices, start=1_000_000):
    for i, px in enumerate(prices):
        w.book.quote(venue, coin, (start + i) * 1000, px)
    return start + len(prices) - 1  # the last second fed


def test_watcher_wakes_the_manager_when_the_stake_is_worth_a_review(tmp_path):
    # $2,000 long; quiet for ten minutes, then down 1% in 30 s: about $10 at stake, a review costs ~$0.06-0.12.
    w, journal = _watcher(tmp_path, {"BTC": Position("BTC", 20.0, 100.0, 100.0)})
    quiet = [100.0 + 0.001 * (i % 3) for i in range(600)]
    now = _feed(w, "hl", "BTC", quiet + [100.0 - 0.034 * k for k in range(1, 31)])
    ev = w.decide(now)
    assert ev and ev["kind"] == "fast_move" and ev["move_pct"] > 0.9 and ev["at_stake_usd"] > 5
    assert w.wake.is_set() and "BTC moved" in _watcher_event_text(w.pilot.runner)
    assert [e["event"] for e in journal.tail(5, kind="watcher")] == ["fast_move"]
    w.wake.clear()
    assert w.decide(now + 1) is None and not w.wake.is_set()  # the same event is not raised twice in ten minutes


def test_watcher_ignores_small_stakes_and_moves_in_our_favour(tmp_path):
    # A $40 position: the same 1% drop puts about $0.20 at stake, not worth a review.
    w, journal = _watcher(tmp_path, {"BTC": Position("BTC", 0.4, 100.0, 100.0)})
    quiet = [100.0 + 0.001 * (i % 3) for i in range(600)]
    now = _feed(w, "hl", "BTC", quiet + [100.0 - 0.034 * k for k in range(1, 31)])
    assert w.decide(now) is None and not w.wake.is_set()
    assert journal.tail(5, kind="watcher")[0]["worth_a_review"] is False  # still logged for the manager to see

    # A short gains from the same drop: nothing against it; only the "winner" alert (a press is possible).
    w2, j2 = _watcher(tmp_path / "b", {"BTC": Position("BTC", -20.0, 100.0, 100.0)})
    now = _feed(w2, "hl", "BTC", quiet + [100.0 - 0.034 * k for k in range(1, 31)])
    ev = w2.decide(now)
    assert ev is not None and ev["kind"] == "winner"
    assert {e["event"] for e in j2.tail(5, kind="watcher")} == {"winner"}


def test_watcher_daily_budget_stops_reviews_but_not_logging(tmp_path):
    w, journal = _watcher(tmp_path, {"BTC": Position("BTC", 20.0, 100.0, 100.0), "ETH": Position("ETH", 20.0, 100.0, 100.0)}, watch_budget_usd=0.0)
    quiet = [100.0 + 0.001 * (i % 3) for i in range(600)]
    drop = [100.0 - 0.034 * k for k in range(1, 31)]
    _feed(w, "hl", "BTC", quiet + drop)
    now = _feed(w, "hl", "ETH", quiet + drop)
    assert w.decide(now) is None and not w.wake.is_set()
    assert {e["coin"] for e in journal.tail(5, kind="watcher")} == {"BTC", "ETH"}
    assert all(e["worth_a_review"] and not e["within_budget"] for e in journal.tail(5, kind="watcher"))


def test_watcher_counts_binance_liquidations_against_the_position(tmp_path):
    w, _ = _watcher(tmp_path, {"BTC": Position("BTC", 50.0, 100.0, 100.0)})
    now = _feed(w, "hl", "BTC", [100.0] * 10)
    w.book.liquidation("BTC", now * 1000, "A", 400_000)  # longs force-sold: bad for our long
    kinds = [e["kind"] for e in w.events(now)]
    assert "liquidations" in kinds
    w2, _ = _watcher(tmp_path / "b", {"BTC": Position("BTC", -50.0, 100.0, 100.0)})
    _feed(w2, "hl", "BTC", [100.0] * 10)
    w2.book.liquidation("BTC", now * 1000, "A", 400_000)  # the same burst helps a short
    assert not w2.events(now)


def test_watcher_only_logs_moves_below_the_action_size(tmp_path):
    # 0.45% against a $5,000 long: dollars at stake look large, but the backtest said such moves are not worth acting on.
    w, journal = _watcher(tmp_path, {"BTC": Position("BTC", 50.0, 100.0, 100.0)})
    quiet = [100.0 + 0.001 * (i % 3) for i in range(600)]
    now = _feed(w, "hl", "BTC", quiet + [100.0 - 0.015 * k for k in range(1, 31)])
    assert w.decide(now) is None and not w.wake.is_set()
    e = journal.tail(1, kind="watcher")[0]
    assert e["event"] == "fast_move" and e["worth_a_review"] is False and e["act"] is False


def test_watcher_closes_a_trend_trade_on_a_big_fast_move_and_tells_the_manager(stack, monkeypatch):
    import threading
    import types

    from hyperbot import auto
    from hyperbot.watcher import MarketWatcher

    s, data, broker, ex = stack
    s.watch_act_max_stop_pct = 0.0  # the original rule: every trend trade, whatever its stop
    monkeypatch.setattr(auto, "load_history", lambda *a, **k: make_df(n=50))
    monkeypatch.setattr(auto, "get_strategy", lambda name, **p: Fixed(1.0))  # the strategy still says long
    assert ex.set_target("BTC", 2000.0, stop_loss_pct=5.0, source="test")["status"] == "executed"
    runner = auto.PortfolioRunner(s, ex)
    runner.state["applied"]["BTC"] = 1
    pilot = types.SimpleNamespace(lock=threading.Lock(), executor=ex, runner=runner)
    w = MarketWatcher(s, pilot, log=lambda m: None, binance=False)
    w.trend_side = lambda coin: 1  # the long is with the 24h trend
    w._positions_at = 0.0
    quiet = [100.0 + 0.001 * (i % 3) for i in range(600)]
    now = _feed(w, "hl", "BTC", quiet + [100.0 - 0.034 * k for k in range(1, 31)])  # -1% in 30 s

    ev = w.decide(now)
    assert ev and ev["acted"] is True
    assert "BTC" not in broker.account().positions  # the code closed it
    assert runner.cooling("BTC") == 1 and runner.state["cooldown"]["BTC"]["until"] > time.time() + 3.9 * 3600
    assert "CLOSED BTC" in _watcher_event_text(runner) and w.wake.is_set()
    assert ex.journal.tail(5, kind="watcher_action")[-1]["done"] is True
    # The runner does not mistake our own close for a stop-out, and does not re-buy the long while it cools down.
    out = runner.step({"allocations": [{"coin": "BTC", "interval": "1h", "strategy": "x", "params": {}, "weight": 0.5, "stop_loss_pct": 3.0}]})
    assert "BTC" not in broker.account().positions and runner.review_requested is None


@pytest.mark.parametrize("stop, cut", [(5.0, False), (1.5, True)])
def test_watcher_leaves_wide_stop_trend_legs_to_their_stops(stack, monkeypatch, stop, cut):
    import threading
    import types

    from hyperbot import auto
    from hyperbot.watcher import MarketWatcher

    s, data, broker, ex = stack
    s.watch_act_max_stop_pct = 2.0
    monkeypatch.setattr(auto, "load_history", lambda *a, **k: make_df(n=50))
    monkeypatch.setattr(auto, "get_strategy", lambda name, **p: Fixed(1.0))
    assert ex.set_target("BTC", 2000.0, stop_loss_pct=stop, source="test")["status"] == "executed"
    runner = auto.PortfolioRunner(s, ex)
    runner.state["applied"]["BTC"] = 1
    pilot = types.SimpleNamespace(lock=threading.Lock(), executor=ex, runner=runner)
    w = MarketWatcher(s, pilot, log=lambda m: None, binance=False)
    w.trend_side = lambda coin: 1
    w._positions_at = 0.0
    quiet = [100.0 + 0.001 * (i % 3) for i in range(600)]
    now = _feed(w, "hl", "BTC", quiet + [100.0 - 0.034 * k for k in range(1, 31)])  # -1% in 30 s
    fast = [e for e in w.events(now) if e["kind"] == "fast_move"]
    assert fast and fast[0]["act"] is cut and fast[0]["stop_distance_pct"] == pytest.approx(stop, abs=1.1)
    w.decide(now)
    assert ("BTC" not in broker.account().positions) is cut


def test_watcher_closes_when_checked_every_second_as_in_production(stack, monkeypatch):
    """The move builds through 0.3% (log only) before it reaches 0.7%: the small reading must not mute the close."""
    import threading
    import types

    from hyperbot import auto
    from hyperbot.watcher import MarketWatcher

    s, data, broker, ex = stack
    s.watch_act_max_stop_pct = 0.0  # the original rule: every trend trade, whatever its stop
    s.watch_min_stake_pct = 0.0
    monkeypatch.setattr(auto, "load_history", lambda *a, **k: make_df(n=50))
    monkeypatch.setattr(auto, "get_strategy", lambda name, **p: Fixed(1.0))
    ex.set_target("BTC", 2000.0, stop_loss_pct=5.0, source="test")
    runner = auto.PortfolioRunner(s, ex)
    runner.state["applied"]["BTC"] = 1
    w = MarketWatcher(s, types.SimpleNamespace(lock=threading.Lock(), executor=ex, runner=runner), log=lambda m: None, binance=False)
    w.trend_side = lambda coin: 1
    start = 1_000_000
    for i in range(600):
        w.book.quote("hl", "BTC", (start + i) * 1000, 100.0 + 0.001 * (i % 3))
    closed_at = None
    for k in range(1, 31):  # -1% over 30 s, checked every second
        sec = start + 599 + k
        w.book.quote("hl", "BTC", sec * 1000, 100.0 - 0.034 * k)
        w.decide(sec)
        if "BTC" not in broker.account().positions:
            closed_at = k
            break
    assert closed_at is not None, "the watcher never closed the trend trade"
    logged = [e for e in ex.journal.tail(20, kind="watcher") if e["event"] == "fast_move"]
    assert logged and logged[-1]["move_pct"] >= 0.7


def test_watcher_does_not_auto_close_without_a_usual_move_reference(tmp_path):
    """Right after a restart there is no history for the "4x its usual move" guard: log, but never auto-close."""
    w, journal = _watcher(tmp_path, {"BTC": Position("BTC", 20.0, 100.0, 100.0)})
    w.trend_side = lambda coin: 1
    now = _feed(w, "hl", "BTC", [100.0] * 31 + [99.0])  # 32 s of history only
    evs = [e for e in w.events(now) if e["kind"] == "fast_move"]
    assert evs and evs[0]["act"] is False


def test_watcher_daily_cap_on_closes(stack, monkeypatch):
    import threading
    import types

    from hyperbot import auto
    from hyperbot.watcher import MarketWatcher

    s, data, broker, ex = stack
    s.watch_act_max_per_day = 0
    s.watch_min_stake_pct = 0.0  # about close limits, not the stake floor
    ex.set_target("BTC", 2000.0, stop_loss_pct=5.0, source="test")
    pilot = types.SimpleNamespace(lock=threading.Lock(), executor=ex, runner=auto.PortfolioRunner(s, ex))
    w = MarketWatcher(s, pilot, log=lambda m: None, binance=False)
    w.trend_side = lambda coin: 1
    quiet = [100.0 + 0.001 * (i % 3) for i in range(600)]
    now = _feed(w, "hl", "BTC", quiet + [100.0 - 0.034 * k for k in range(1, 31)])
    w.decide(now)
    assert "BTC" in broker.account().positions  # capped: no close, the manager is asked instead
    assert "BTC moved" in _watcher_event_text(pilot.runner)


def test_watcher_per_coin_cap_on_closes(stack):
    import threading
    import types

    from hyperbot import auto
    from hyperbot.watcher import MarketWatcher

    s, data, broker, ex = stack
    pilot = types.SimpleNamespace(lock=threading.Lock(), executor=ex, runner=auto.PortfolioRunner(s, ex))
    w = MarketWatcher(s, pilot, log=lambda m: None, binance=False)
    assert s.watch_act_max_per_coin == 2 and s.watch_act_max_per_day == 12
    s.watch_min_stake_pct = 0.0  # about close limits, not the stake floor
    w.acted = {"day": auto.utc_now().strftime("%Y-%m-%d"), "count": 2, "by_coin": {"BTC": 2}}  # BTC already closed twice today
    w.trend_side = lambda coin: 1
    ex.set_target("BTC", 2000.0, stop_loss_pct=5.0, source="test")
    quiet = [100.0 + 0.001 * (i % 3) for i in range(600)]
    now = _feed(w, "hl", "BTC", quiet + [100.0 - 0.034 * k for k in range(1, 31)])
    w.decide(now)
    assert "BTC" in broker.account().positions  # third close on one coin: left to the manager instead
    assert "BTC moved" in _watcher_event_text(pilot.runner)


def test_bank_status_matches_when_the_bank_fires(stack, monkeypatch):
    """The manager is shown the exact equity at which the engine banks, and the engine banks there."""
    from hyperbot import auto

    s, data, broker, ex = stack
    s.profit_target_pct = 5.0
    monkeypatch.setattr(auto, "load_history", lambda *a, **k: make_df(n=50))
    monkeypatch.setattr(auto, "get_strategy", lambda name, **p: Fixed(1.0))
    pilot = auto.AutoPilot(s, ex, use_llm=False, log=lambda m: None)
    pilot.runner.state["bank_ref"] = 300.0  # profit when it last banked
    st = auto.bank_status(s, pilot.runner.state, 10_000.0, 9_500.0)  # profit now 500: gain 200 on a 9,800 base
    assert st["gain_since_last_bank_usd"] == pytest.approx(200.0)
    assert st["needed_usd"] == pytest.approx(490.0)
    assert st["next_bank_at_equity_usd"] == pytest.approx(10_290.0) and st["to_go_usd"] == pytest.approx(290.0)
    assert pilot._bank(10_289.0, 10_289.0 - 9_500.0) == ""  # a dollar short: nothing
    assert auto.bank_status(s, {}, 10_000.0, 9_500.0).startswith("not known")
    s.profit_target_pct = 0.0
    assert auto.bank_status(s, {"bank_ref": 0.0}, 10_000.0, 0.0) == "no profit target set"


def test_kill_switch_turns_off_a_strategy_that_keeps_losing_live(stack, monkeypatch):
    from hyperbot import auto

    s, data, broker, ex = stack
    s.kill_min_trades = 3
    pilot = auto.AutoPilot(s, ex, use_llm=False, log=lambda m: None)
    ex.journal.write("playbook", source="llm", allocations=[{"coin": "BTC", "interval": "15m", "strategy": "rsi_reversion"}, {"coin": "ETH", "interval": "4h", "strategy": "ema_cross"}])
    t0 = int(time.time() * 1000) + 1_000  # trades after the playbook that tags them
    f = lambda coin, side, sz, pnl, dt: {"coin": coin, "side": side, "sz": str(sz), "closedPnl": str(pnl), "fee": "0.01", "time": t0 + dt + 120_000}
    fills = []
    for k in range(4):  # four losing round trips on the 15m rule, one winner on the 4h rule
        fills += [f("BTC", "B", 1, 0, k * 60_000), f("BTC", "A", 1, -1.0, k * 60_000 + 30_000)]
    fills += [f("ETH", "B", 1, 0, 0), f("ETH", "A", 1, 5.0, 30_000)]
    monkeypatch.setattr(broker, "fills", lambda since: fills, raising=False)
    pilot._kill_switch()
    assert "rsi_reversion@15m" in pilot.runner.killed() and "ema_cross@4h" not in pilot.runner.killed()
    assert ex.journal.tail(5, kind="kill_switch")[0]["leg"] == "rsi_reversion@15m"
    monkeypatch.setattr(auto, "load_history", lambda *a, **k: make_df(n=50))
    monkeypatch.setattr(auto, "get_strategy", lambda name, **p: Fixed(1.0))
    s.research_intervals = ["15m", "1h", "4h"]
    t = pilot.runner.targets({"allocations": [{"coin": "BTC", "interval": "15m", "strategy": "rsi_reversion", "params": {}, "weight": 0.5, "stop_loss_pct": 3}]})
    assert "BTC" not in t  # the switched-off strategy trades nothing


def test_kill_switch_blames_only_signalling_legs_and_ignores_manager_closes(stack, monkeypatch):
    from hyperbot import auto

    s, data, broker, ex = stack
    s.kill_min_trades = 3
    pilot = auto.AutoPilot(s, ex, use_llm=False, log=lambda m: None)
    ex.journal.write("playbook", source="llm", allocations=[{"coin": "BTC", "interval": "4h", "strategy": "ema_cross"}, {"coin": "BTC", "interval": "4h", "strategy": "tsmom"}])
    t0 = time.time() + 1
    fills = []
    for k in range(4):  # four losing BTC trades opened by the autopilot while only tsmom was signalling
        open_t = t0 + k * 300
        ex.journal.write("trade", source="autopilot", coin="BTC", reason="ema_cross@4h=+0.00, tsmom@4h=+1.00", requested_target_usd=100.0)
        fills += [{"coin": "BTC", "side": "B", "sz": "1", "closedPnl": "0", "fee": "0.01", "time": int(open_t * 1000)},
                  {"coin": "BTC", "side": "A", "sz": "1", "closedPnl": "-1", "fee": "0.01", "time": int((open_t + 60) * 1000)}]
    monkeypatch.setattr(broker, "fills", lambda since: fills, raising=False)
    monkeypatch.setattr(auto, "datetime", auto.datetime)
    # journal times are "now"; shift the fills onto them so the open matches the journal entries
    now = time.time()
    for i, f in enumerate(fills):  # four separate round trips, one second apart, each closed half a second later
        f["time"] = int((now + (i // 2) * 1.0 + (0.5 if i % 2 else 0)) * 1000)
    pilot._kill_switch()
    killed = pilot.runner.killed()
    assert "tsmom@4h" in killed and "ema_cross@4h" not in killed  # the leg that was not signalling is not blamed
    assert "kill switch" in (pilot.runner.review_requested or "")


def test_watcher_needs_a_meaningful_stake_to_wake_the_manager(tmp_path):
    w, journal = _watcher(tmp_path, {"BTC": Position("BTC", 50.0, 100.0, 100.0)})
    w._equity = 100_000.0  # a $5,000 position in a $100k account: 0.5% of equity is $500
    w.positions = lambda: {"BTC": Position("BTC", 50.0, 100.0, 100.0)}  # keep this equity: no account re-read
    now = _feed(w, "hl", "BTC", [100.0] * 10)
    w.book.liquidation("BTC", now * 1000, "A", 400_000)  # about $12.50 at stake
    assert w.decide(now) is None and not w.wake.is_set()
    assert journal.tail(1, kind="watcher")[0]["worth_a_review"] is False


def test_watcher_spots_a_short_squeeze_and_a_flow_burst_against_a_short(tmp_path):
    w, journal = _watcher(tmp_path, {"BTC": Position("BTC", -50.0, 100.0, 100.0)})  # a $5,000 short
    w._equity = 1000.0
    start = 1_000_000
    rng = np.random.default_rng(11)
    for i in range(1200):  # 20 quiet minutes: noisy two-way flow
        sec = start + i
        w.book.quote("bn", "BTC", sec * 1000, 100.0)
        w.book.trade("bn", "BTC", sec * 1000, "B" if rng.random() < 0.5 else "A", float(rng.uniform(2_000, 18_000)))
    now = start + 1200
    for k in range(300):  # 5 minutes: price +1.5%, heavy taker buying, shorts force-bought
        sec = now + k
        w.book.quote("bn", "BTC", sec * 1000, 100.0 * (1 + 0.015 * (k + 1) / 300))
        w.book.trade("bn", "BTC", sec * 1000, "B", 20_000.0)
    end = now + 299
    w.book.liquidation("BTC", end * 1000, "B", 800_000)
    kinds = {e["kind"] for e in w.events(end)}
    assert "squeeze" in kinds and "flow_burst" in kinds
    ev = w.decide(end)
    assert ev and w.wake.is_set() and w.pilot.runner.watcher_event
    pulse = w.pulse(["BTC"], end)["BTC"]
    assert pulse["binance"]["buy_share_5m"] == 1.0 and pulse["binance"]["move_5m_pct"] > 1.0
    assert pulse["binance_liquidations"]["shorts_liquidated_5m_usd"] == 800_000


def test_market_pulse_tool_without_a_watcher(stack):
    from hyperbot import auto

    s, data, broker, ex = stack
    agent = auto.PortfolioAgent(s, ex, data, client=object(), runner=auto.PortfolioRunner(s, ex))
    assert "get_market_pulse" in {t["name"] for t in agent.tool_defs}
    assert "not running" in agent.tool_get_market_pulse({"coins": []})["note"]


def test_vol_target_can_cut_a_very_volatile_book_to_a_quarter():
    from hyperbot.overlay import vol_scale

    cov = pd.DataFrame([[(0.08 ** 2) / 6]], index=["X"], columns=["X"])  # 8% a day: ~150% a year
    assert vol_scale({"X": 1.0}, cov, 0.40, 2.0, None, 0.25)[0] == pytest.approx(0.40 / (0.08 * np.sqrt(365)), rel=1e-6)
    assert vol_scale({"X": 1.0}, cov, 0.40, 2.0, None)[0] == 0.5  # without a floor setting: halving at most


def test_watcher_spots_a_liquidity_hole_on_a_held_coin(tmp_path):
    w, journal = _watcher(tmp_path, {"BTC": Position("BTC", 50.0, 100.0, 100.0)})
    w._equity = 1000.0
    start = 1_000_000
    for i in range(600):  # ten normal minutes: $2M within 0.5%, 1 bp spread
        w.book.book_depth("BTC", (start + i) * 1000, 1_000_000, 1_000_000, 1.0)
        w.book.quote("hl", "BTC", (start + i) * 1000, 100.0)
    now = start + 600
    for k in range(15):  # depth collapses to 10%, spread 6x
        w.book.book_depth("BTC", (now + k) * 1000, 100_000, 100_000, 6.0)
        w.book.quote("hl", "BTC", (now + k) * 1000, 100.0)
    ev = [e for e in w.events(now + 14) if e["kind"] == "liquidity_hole"]
    assert ev and ev[0]["depth_vs_normal"] < 0.3 and ev[0]["spread_vs_normal"] > 3
    pulse = w.pulse(["BTC"], now + 14)["BTC"]
    assert pulse["hl_liquidity"]["depth_vs_normal"] < 0.3


def test_market_pulse_shows_spot_share_and_context(tmp_path):
    w, _ = _watcher(tmp_path, {})
    t = 2_000_000
    w.book.quote("bn", "ETH", t * 1000, 10.0)
    w.book.trade("bn", "ETH", t * 1000, "B", 300_000.0)  # perp taker buying
    w.book.trade("bs", "ETH", t * 1000, "A", 100_000.0)  # spot taker selling
    w.market = {"coinbase_premium_bp": {"BTC": -16.0}, "funding_by_venue_annual_pct": {"ETH": {"hl": 9.0, "binance": 1.0}}}
    row = w.pulse(["ETH"], t + 1)["ETH"]
    assert row["binance_spot"]["net_aggressive_flow_5m_usd"] == -100_000 and row["binance_spot"]["spot_share_of_volume_5m"] == 0.25
    assert row["funding_by_venue_annual_pct"] == {"hl": 9.0, "binance": 1.0}
    assert w.market_context() == {"coinbase_premium_bp": {"BTC": -16.0}}


def test_context_helpers():
    from datetime import datetime, timezone

    from hyperbot import context as cx

    assert cx.coinbase_premium_bp(99.9, 100.0) == pytest.approx(-10.0)
    assert cx.percentile_of_last([1.0] * 9 + [5.0]) == 100 and cx.percentile_of_last([1.0, 2.0]) is None
    assert cx.session(datetime(2026, 11, 23, 15, 0, tzinfo=timezone.utc))["session"] == "US cash hours"  # a Monday
    assert cx.session(datetime(2026, 11, 21, 15, 0, tzinfo=timezone.utc))["session"] == "weekend"
    assert cx.session(datetime(2026, 11, 23, 6, 30, tzinfo=timezone.utc))["minutes_to_binance_funding"] == 90


def test_audit3_the_manager_sees_banked_weights_and_rewriting_them_keeps_the_bank(stack, monkeypatch):
    from hyperbot import auto

    s, data, broker, ex = stack
    monkeypatch.setattr(auto, "load_history", lambda *a, **k: make_df(n=50))
    monkeypatch.setattr(auto, "get_strategy", lambda name, **p: Fixed(1.0))
    monkeypatch.setattr(auto, "tradable_strategies", lambda: ["tsmom"])
    monkeypatch.setattr(auto, "load_scorecard", lambda s_: None)
    runner = auto.PortfolioRunner(s, ex)
    agent = auto.PortfolioAgent(s, ex, data, client=object(), runner=runner)
    alloc = {"coin": "BTC", "interval": "4h", "strategy": "tsmom", "weight": 0.8, "stop_loss_pct": 5, "take_profit_pct": 0}
    agent.tool_set_playbook({"allocations": [alloc], "risk_scale": 1.0, "rationale": "r"})
    runner.state["bank_factor"] = {"BTC": 0.5}  # a partial bank happened
    shown = agent.tool_get_playbook({})["playbook"]["allocations"][0]["weight"]
    assert shown == pytest.approx(0.4)
    agent.tool_set_playbook({"allocations": [{**alloc, "weight": shown}], "risk_scale": 1.0, "rationale": "keep"})
    assert runner.targets(auto.load_playbook(s))["BTC"]["fraction"] == pytest.approx(0.4)  # still half


def test_audit3_k_coins_trade_and_close_under_any_spelling(stack):
    s, data, broker, ex = stack
    s.coins = ["BTC", "kPEPE"]
    data.prices["kPEPE"] = 0.01
    r = ex.set_target("KPEPE", 100.0, stop_loss_pct=5)
    assert r["status"] == "executed" and "kPEPE" in broker.account().positions
    assert ex.set_target("kpepe", 0.0)["status"] == "executed" and "kPEPE" not in broker.account().positions


def test_audit3_review_reference_survives_a_restart(stack):
    from hyperbot import auto

    s, data, broker, ex = stack
    p1 = auto.AutoPilot(s, ex, use_llm=False, log=lambda m: None)
    p1.runner.state.update(last_review=123.0, last_review_equity=9_900.0, last_review_profit=-100.0)
    auto._write(p1.runner.path, p1.runner.state)
    p2 = auto.AutoPilot(s, ex, use_llm=False, log=lambda m: None)
    assert (p2.last_review, p2.last_review_equity, p2.last_review_profit) == (123.0, 9_900.0, -100.0)


def test_audit3_watcher_does_not_repeat_an_event_every_second(tmp_path):
    w, journal = _watcher(tmp_path, {"BTC": Position("BTC", 50.0, 100.0, 100.0)}, watch_budget_usd=0.0)
    w._equity = 1000.0
    now = _feed(w, "hl", "BTC", [100.0] * 10)
    w.book.liquidation("BTC", now * 1000, "A", 3_000_000)  # worth a review, but the budget is spent
    for k in range(20):
        w.decide(now + k * 0.05)
    assert len(journal.tail(50, kind="watcher")) == 1  # once, not twenty times


def test_audit3_quiet_book_still_measures_a_move(tmp_path):
    w, _ = _watcher(tmp_path, {})
    t = 1_000_000
    for i in range(0, 120, 12):  # a quiet alt: a new best price only every 12 s
        w.book.quote("hl", "PONS", (t + i) * 1000, 1.0)
    for i in range(120, 145):  # the venue stays alive (other coins quote every second)
        w.book.quote("hl", "BTC", (t + i) * 1000, 100.0)
    w.book.quote("hl", "PONS", (t + 144) * 1000, 0.988)  # -1.2%
    assert w.book.move("hl", "PONS", 30, t + 144) == pytest.approx(-0.012)
    w.book.reconnected["hl"] = t + 130  # but across a reconnect an old reference is not trusted
    assert w.book.move("hl", "PONS", 30, t + 144) is None


def test_audit3_kill_switch_exclusions_match_the_coin():
    from hyperbot import auto

    now = time.time()
    iso = lambda x: auto.datetime.fromtimestamp(x, auto.timezone.utc).isoformat()
    trades = [{"coin": "BTC", "closed_ts": now, "pnl_usd": -1.0, "legs": ["a@4h"]}, {"coin": "ETH", "closed_ts": now, "pnl_usd": -1.0, "legs": ["a@4h"]}]
    journal = [{"time": iso(now), "source": "manager", "coin": "ETH", "requested_target_usd": 0.0}]
    kept = auto.strategy_exits(trades, journal)
    assert [t["coin"] for t in kept] == ["BTC"]  # only ETH's close was the manager's
    journal2 = [{"time": iso(now), "source": "autopilot", "coin": "BTC", "reason": "not in the playbook"}]
    assert auto.strategy_exits(trades, journal2)[0]["coin"] == "ETH"


def test_manager_chooses_its_risk_target_inside_the_owner_range(stack, monkeypatch):
    from hyperbot import auto

    s, data, broker, ex = stack
    monkeypatch.setattr(auto, "load_history", lambda *a, **k: make_df(n=50))
    monkeypatch.setattr(auto, "tradable_strategies", lambda: ["tsmom"])
    monkeypatch.setattr(auto, "load_scorecard", lambda s_: None)
    runner = auto.PortfolioRunner(s, ex)
    agent = auto.PortfolioAgent(s, ex, data, client=object(), runner=runner)
    assert runner.vol_target_pct() == 60.0  # the owner's default
    alloc = {"coin": "BTC", "interval": "4h", "strategy": "tsmom", "weight": 0.5, "stop_loss_pct": 5, "take_profit_pct": 0}
    agent.tool_set_playbook({"allocations": [alloc], "risk_scale": 1.0, "vol_target_pct": 75, "rationale": "strong setup"})
    assert runner.vol_target_pct() == 75.0
    agent.tool_set_playbook({"allocations": [alloc], "risk_scale": 1.0, "vol_target_pct": 300, "rationale": "yolo"})
    assert runner.vol_target_pct() == 80.0  # clamped to the owner's ceiling
    agent.tool_set_playbook({"allocations": [alloc], "risk_scale": 1.0, "vol_target_pct": 0, "rationale": "keep"})
    assert runner.vol_target_pct() == 80.0  # 0 keeps the current choice
    assert agent.tool_get_playbook({})["risk_target_range"] == {"min_pct": 40.0, "max_pct": 80.0, "current_pct": 80.0, "owner_default_pct": 60.0}
    s.vol_target_pct = 0.0
    assert runner.vol_target_pct() == 0.0  # the owner can still switch the control off


def test_sprint_presses_only_a_winning_trade_sized_by_its_stop(stack, monkeypatch):
    from hyperbot import auto

    s, data, broker, ex = stack
    s.core_coins, s.max_position_pct = ["BTC"], 1000.0
    monkeypatch.setattr(auto, "load_history", lambda *a, **k: make_df(n=50))
    monkeypatch.setattr(auto, "get_strategy", lambda name, **p: Fixed(1.0))
    runner = auto.PortfolioRunner(s, ex)
    pb = {"allocations": [
        {"coin": "BTC", "interval": "4h", "strategy": "x", "params": {}, "weight": 0.5, "stop_loss_pct": 5.0},
        {"coin": "BTC", "interval": "1h", "strategy": "y", "params": {}, "weight": 0.1, "stop_loss_pct": 0.5, "sprint": True},
    ]}
    flat = runner.targets(pb, positions={})
    assert flat["BTC"]["fraction"] == pytest.approx(0.5) and not flat["BTC"].get("sprint")  # no position yet: no press
    losing = {"BTC": Position("BTC", 50.0, 100.0, 99.5)}
    assert not runner.targets(pb, positions=losing)["BTC"].get("sprint")  # never on a losing trade
    winning = {"BTC": Position("BTC", 50.0, 100.0, 101.5)}  # +1.5%
    t = runner.targets(pb, positions=winning)["BTC"]
    assert t["sprint"] and t["fraction"] == pytest.approx(0.5 + 3.0 / 0.5)  # 3% of equity at a 0.5% stop = 6x on top
    assert t["stop_loss_pct"] == 5.0  # the base keeps its own stop: the sprint's stop trims only the sprint
    assert t["sprint_stop_px"] == pytest.approx(101.5 * 0.995) and t["sprint_backstop_px"] == pytest.approx(101.5 * 0.985)
    runner.state["sprints"]["BTC|1h|y"]["since"] -= 25 * 3600  # 25 hours later
    assert not runner.targets(pb, positions=winning)["BTC"].get("sprint")  # the press has ended


def test_sprints_together_risk_at_most_the_total(stack, monkeypatch):
    from hyperbot import auto

    s, data, broker, ex = stack
    s.core_coins, s.max_position_pct, s.coins = ["BTC", "ETH", "SOL", "DOGE"], 1000.0, ["BTC", "ETH", "SOL", "DOGE"]
    monkeypatch.setattr(auto, "load_history", lambda *a, **k: make_df(n=50))
    monkeypatch.setattr(auto, "get_strategy", lambda name, **p: Fixed(1.0))
    runner = auto.PortfolioRunner(s, ex)
    coins = ["BTC", "ETH", "SOL", "DOGE"]
    pb = {"allocations": [{"coin": c, "interval": "1h", "strategy": "y", "params": {}, "weight": 0.1, "stop_loss_pct": 1.0, "sprint": True} for c in coins]
          + [{"coin": c, "interval": "4h", "strategy": "x", "params": {}, "weight": 0.1, "stop_loss_pct": 5.0} for c in coins]}  # each has a base leg
    pos = {c: Position(c, 10.0, 100.0, 102.0) for c in coins}
    t = runner.targets(pb, positions=pos)
    risk = sum(abs(t[c]["fraction"] - 0.1) * 1.0 for c in coins)  # the sprint part x its stop% = % of equity at risk
    assert risk == pytest.approx(s.sprint_total_risk_pct)  # four sprints at 3% each scaled down to 9% in all


def test_bank_counts_from_the_start_of_each_day(stack):
    from hyperbot import auto

    s, data, broker, ex = stack
    s.profit_target_pct = 3.0
    pilot = auto.AutoPilot(s, ex, use_llm=False, log=lambda m: None)
    pilot.runner.state.update(bank_ref=300.0, bank_day="2000-01-01")  # an old reference from another day
    assert pilot._bank(10_000.0, 100.0) == ""  # the first look today only resets the reference
    assert pilot.runner.state["bank_ref"] == 100.0 and pilot.runner.state["bank_day"] == auto.utc_now().strftime("%Y-%m-%d")


def test_watcher_reports_a_winner_once_and_a_sprint_turning_against_us(tmp_path):
    w, journal = _watcher(tmp_path, {"BTC": Position("BTC", 20.0, 100.0, 100.0)})
    now = _feed(w, "hl", "BTC", [100.0] * 5 + [101.2])  # long +1.2%
    ev = w.decide(now)
    assert ev and ev["kind"] == "winner" and "sprint" in _watcher_event_text(w.pilot.runner)
    w.wake.clear()
    assert w.decide(now + 700) is None and not w.wake.is_set()  # the same position is reported once
    # a sprint is now running on it (no saved playbook, so its stop is the 3% maximum): price runs to 102, then
    # falls back 1.6%, more than half the stop
    w.pilot.runner.state["sprints"] = {"BTC|1h|x": {"on": True, "since": now, "start_px": 101.2}}
    _feed(w, "hl", "BTC", [102.0], start=int(now + 701))
    w.events(now + 701)
    later = _feed(w, "hl", "BTC", [100.4], start=int(now + 702))
    against = [e for e in w.events(later) if e["kind"] == "sprint_against"]
    assert against and against[0]["given_back_pct"] >= 1.5


def test_sprint_needs_a_target_far_above_fees(stack):
    from hyperbot import auto

    s, data, broker, ex = stack
    s.taker_fee, s.slippage_bps = 0.00045, 1.0  # 0.11% round trip
    base = {"coin": "BTC", "interval": "4h", "strategy": "tsmom", "weight": 0.1, "stop_loss_pct": 0.5, "sprint": True}
    pb, warnings = auto.make_playbook(s, None, [{**base, "take_profit_pct": 0.3}])
    assert not pb["allocations"] and "5x" in warnings[-1]  # 0.3% does not clear 5 x 0.11%
    pb, _ = auto.make_playbook(s, None, [{**base, "take_profit_pct": 1.0}])
    assert pb["allocations"][0]["sprint"] is True
    pb, _ = auto.make_playbook(s, None, [{**base, "take_profit_pct": 1.0, "stop_loss_pct": 0.1}])
    assert pb["allocations"][0]["stop_loss_pct"] == 0.3  # a stop tighter than ordinary noise is widened


def test_watcher_cuts_a_sprint_that_turns_hard_against_us(stack, monkeypatch):
    import threading
    import types

    from hyperbot import auto
    from hyperbot.watcher import MarketWatcher

    s, data, broker, ex = stack
    s.core_coins, s.max_position_pct = ["BTC"], 1000.0
    monkeypatch.setattr(auto, "load_history", lambda *a, **k: make_df(n=50))
    monkeypatch.setattr(auto, "get_strategy", lambda name, **p: Fixed(1.0))
    runner = auto.PortfolioRunner(s, ex)
    pb = {"allocations": [
        {"coin": "BTC", "interval": "4h", "strategy": "x", "params": {}, "weight": 0.5, "stop_loss_pct": 5.0},
        {"coin": "BTC", "interval": "1h", "strategy": "y", "params": {}, "weight": 0.1, "stop_loss_pct": 0.5, "sprint": True},
    ]}
    monkeypatch.setattr(auto, "load_playbook", lambda s_: pb)
    data.prices["BTC"] = 100.0
    ex.set_target("BTC", 5000.0, stop_loss_pct=5.0)
    data.prices["BTC"] = 101.5
    big = runner.targets(pb, positions=broker.account().positions)["BTC"]["fraction"]
    ex.set_target("BTC", big * broker.account().equity, stop_loss_pct=0.5)  # the sprint is on
    w = MarketWatcher(s, types.SimpleNamespace(lock=threading.Lock(), executor=ex, runner=runner), log=lambda m: None, binance=False)
    now = _feed(w, "hl", "BTC", [101.5] * 5 + [102.0])
    w.events(now)
    data.prices["BTC"] = 101.6
    later = _feed(w, "hl", "BTC", [101.6], start=int(now + 1))  # gave back 0.39% of a 0.5% stop (> 75%)
    w._positions_at = 0.0
    ev = w.decide(later)
    assert ev and ev["kind"] == "sprint_cut"
    left = broker.account().positions["BTC"].notional
    assert left < big * broker.account().equity * 0.5 and left > 0  # back to the base position, not closed
    assert "CUT the sprint on BTC" in _watcher_event_text(runner)


def _sprint_book(s, monkeypatch, auto, base_sig=1.0):
    s.core_coins, s.max_position_pct = ["BTC"], 1000.0
    signals = {"x": base_sig, "y": 1.0}
    monkeypatch.setattr(auto, "load_history", lambda *a, **k: make_df(n=50))
    monkeypatch.setattr(auto, "get_strategy", lambda name, **p: Fixed(signals[name]))
    pb = {"allocations": [
        {"coin": "BTC", "interval": "4h", "strategy": "x", "params": {}, "weight": 1.0, "stop_loss_pct": 5.0},
        {"coin": "BTC", "interval": "1h", "strategy": "y", "params": {}, "weight": 0.1, "stop_loss_pct": 0.5, "take_profit_pct": 2.0, "sprint": True},
    ]}
    return pb, signals


def test_audit4_sprint_does_not_flap_when_the_average_entry_moves(stack, monkeypatch):
    from hyperbot import auto

    s, data, broker, ex = stack
    pb, _ = _sprint_book(s, monkeypatch, auto)
    runner = auto.PortfolioRunner(s, ex)
    t1 = runner.targets(pb, positions={"BTC": Position("BTC", 10.0, 100.0, 101.2)})["BTC"]
    assert t1["sprint"]
    # the sprint filled: the position is bigger and its average entry is now 101.04, only +0.16%
    t2 = runner.targets(pb, positions={"BTC": Position("BTC", 70.0, 101.04, 101.2)})["BTC"]
    assert t2["sprint"] and t2["fraction"] == pytest.approx(t1["fraction"])  # still on: judged from its own start
    assert t2["sprint_stop_px"] == pytest.approx(101.2 * (1 - 0.005))  # stop from the start price, not the average


def test_audit4_sprint_never_adds_while_the_strategy_exits(stack, monkeypatch):
    from hyperbot import auto

    s, data, broker, ex = stack
    pb, signals = _sprint_book(s, monkeypatch, auto, base_sig=0.0)  # the base leg wants flat
    t = auto.PortfolioRunner(s, ex).targets(pb, positions={"BTC": Position("BTC", 10.0, 100.0, 101.5)})
    assert not t.get("BTC", {}).get("sprint")


def test_audit4_sprint_respects_the_bank_and_ends_at_its_take_profit(stack, monkeypatch):
    from hyperbot import auto

    s, data, broker, ex = stack
    pb, _ = _sprint_book(s, monkeypatch, auto)
    runner = auto.PortfolioRunner(s, ex)
    full = runner.targets(pb, positions={"BTC": Position("BTC", 10.0, 100.0, 101.2)})["BTC"]["fraction"]
    runner.state["bank_factor"] = {"BTC": 0.5}
    half = runner.targets(pb, positions={"BTC": Position("BTC", 10.0, 100.0, 101.2)})["BTC"]["fraction"]
    assert half == pytest.approx(full * 0.5)  # the sprint is banked down with the rest of the coin
    runner.state.pop("bank_factor")
    ended = runner.targets(pb, positions={"BTC": Position("BTC", 70.0, 101.04, 103.3)})["BTC"]  # +2.07% from its start
    assert not ended.get("sprint") and ended["sprint_ended"] == "take-profit reached"
    assert not runner.targets(pb, positions={"BTC": Position("BTC", 70.0, 101.04, 103.3)})["BTC"].get("sprint")  # stays off


def test_audit4_watcher_ignores_sprints_that_are_not_running(tmp_path):
    w, journal = _watcher(tmp_path, {"BTC": Position("BTC", 20.0, 100.0, 100.0)})
    w.pilot.runner.state["sprints"] = {"BTC|1h|x": {"on": False, "done": "time limit", "start_px": 101.0}}
    now = _feed(w, "hl", "BTC", [100.0] * 5 + [103.0])  # +3%: a winner, and no running sprint
    kinds = {e["kind"] for e in w.sprint_events(now)}
    assert kinds == {"winner"}


def _live_sprint(stack, monkeypatch):
    """Open a 1x base long at 100 with a 5% stop, then let a sprint start on it at 101.5."""
    from hyperbot import auto

    s, data, broker, ex = stack
    pb, signals = _sprint_book(s, monkeypatch, auto)
    runner = auto.PortfolioRunner(s, ex)
    data.prices["BTC"] = 100.0
    runner.step(pb)
    data.prices["BTC"] = 101.5
    return s, data, broker, ex, runner, pb


def test_audit5_a_running_sprint_dropped_from_the_plan_gives_back_the_base_stop(stack, monkeypatch):
    from hyperbot import auto

    s, data, broker, ex, runner, pb = _live_sprint(stack, monkeypatch)
    runner.step(pb)
    assert broker.get_protection("BTC")["stop_px"] == pytest.approx(101.5 * 0.985)  # the sprint's backstop is on
    agent = auto.PortfolioAgent(s, ex, data, client=object(), runner=runner)
    monkeypatch.setattr(auto, "load_scorecard", lambda s_: None)
    agent.tool_set_playbook({"allocations": [], "risk_scale": 1.0, "rationale": "drop it"})  # (validation refuses x/y)
    data.prices["BTC"] = 101.4
    runner.step({"allocations": pb["allocations"][:1]})  # the base leg only
    assert broker.get_protection("BTC")["stop_px"] < 99.0  # back to the base trade's own stop
    assert runner.state["sprints"]["BTC|1h|y"]["done"] == "no longer in the playbook"


def test_audit5_sprints_switched_off_mid_press_give_back_the_base_stop(stack, monkeypatch):
    s, data, broker, ex, runner, pb = _live_sprint(stack, monkeypatch)
    runner.step(pb)
    s.sprint = False
    data.prices["BTC"] = 101.4
    runner.step(pb)
    assert broker.get_protection("BTC")["stop_px"] < 99.0


def test_audit5_an_unfilled_sprint_does_not_tighten_the_stop(stack, monkeypatch):
    s, data, broker, ex, runner, pb = _live_sprint(stack, monkeypatch)
    s.max_trades_per_day = 0  # the add is refused
    runner.step(pb)
    assert broker.get_protection("BTC")["stop_px"] < 99.0
    assert "BTC|1h|y" not in runner.state.get("sprints", {})  # it may start later, when it can really fill


def test_audit5_a_watcher_cut_gives_back_the_base_stop(stack, monkeypatch):
    s, data, broker, ex, runner, pb = _live_sprint(stack, monkeypatch)
    runner.step(pb)
    runner.state["sprints"]["BTC|1h|y"]["cut"] = True
    data.prices["BTC"] = 101.4
    runner.step(pb)
    assert broker.get_protection("BTC")["stop_px"] < 99.0
    assert runner.state["sprints"]["BTC|1h|y"]["done"] == "cut by the watcher"
    runner.step(pb)
    assert broker.get_protection("BTC")["stop_px"] < 99.0  # and it stays off


def test_watcher_reports_a_small_winner_since_a_sprint_does_not_depend_on_its_size(tmp_path):
    # a $57 short 4% in profit ($2.3) on a $500 account: under the 0.5%-of-equity stake floor, still a winner to report
    w, journal = _watcher(tmp_path, {"PONS": Position("PONS", -600.0, 0.0924, 0.0924)})
    w._equity = 500.0
    now = _feed(w, "hl", "PONS", [0.0924] * 5 + [0.0887])
    ev = w.decide(now)
    assert ev and ev["kind"] == "winner" and ev["coin"] == "PONS"


def test_watcher_sees_a_winner_whose_quote_has_not_changed_for_minutes(tmp_path):
    # a thin coin: its best bid/ask last changed 5 minutes ago, but the connection is alive
    w, journal = _watcher(tmp_path, {"PONS": Position("PONS", -600.0, 0.0924, 0.0887)})
    w._equity = 500.0
    then = _feed(w, "hl", "PONS", [0.0924] * 5 + [0.0887])
    now = then + 300
    w.book.heard["hl"] = int(now)  # other coins keep the feed alive
    ev = w.decide(now)
    assert ev and ev["kind"] == "winner" and ev["coin"] == "PONS"


def test_a_bounce_through_the_sprint_stop_trims_only_the_sprint(stack, monkeypatch):
    s, data, broker, ex, runner, pb = _live_sprint(stack, monkeypatch)
    runner.step(pb)
    big = broker.account().positions["BTC"].size
    stop = broker.get_protection("BTC")["stop_px"]
    assert stop < 101.5 * 0.995  # the exchange stop is the backstop, below the sprint's own stop
    data.prices["BTC"] = 100.9  # through the sprint's 0.5% stop (100.99), nowhere near the backstop
    runner.step(pb)
    left = broker.account().positions["BTC"]
    assert 0 < left.size < big * 0.5  # back to the base position, not closed
    assert runner.state["sprints"]["BTC|1h|y"]["done"] == "sprint stop hit"
    assert broker.get_protection("BTC")["stop_px"] < 99.0  # and the base has its own wide stop back
    assert not runner.state.get("blocked", {}).get("BTC")  # not treated as a stop-out


def test_ai_cost_uses_off_peak_prices():
    from datetime import datetime, timezone

    from hyperbot.risk import AICostLedger

    led = AICostLedger(Settings(llm_price_input=1.0, llm_price_input_cached=0.0, llm_price_output=0.0, llm_offpeak_factor=0.5))
    tue_peak = datetime(2026, 11, 17, 2, 30, tzinfo=timezone.utc)
    tue_off = datetime(2026, 11, 17, 12, 0, tzinfo=timezone.utc)
    sat = datetime(2026, 11, 21, 2, 30, tzinfo=timezone.utc)
    assert led.price(1_000_000, 0, 0, tue_peak) == pytest.approx(1.0)
    assert led.price(1_000_000, 0, 0, tue_off) == pytest.approx(0.5)
    assert led.price(1_000_000, 0, 0, sat) == pytest.approx(0.5)  # weekends are off-peak all day


# ------------------------------------------------------------------ AI cost and net profit
def test_ai_cost_is_subtracted_from_profit(stack):
    from hyperbot.agent import TradingAgent
    from hyperbot.risk import AICostLedger
    from hyperbot.sim import SimTracker

    s, data, broker, ex = stack
    s.llm_price_input, s.llm_price_input_cached, s.llm_price_output = 1_000_000.0, 100_000.0, 2_000_000.0  # $1 / $0.10 / $2 per token
    s.llm_offpeak_factor = 1.0  # same price at any hour, so the result does not depend on when the test runs
    client = ScriptedClient(
        [
            {"calls": [("set_target_position", {"coin": "BTC", "target_usd": 5000, "stop_loss_pct": 5, "take_profit_pct": 0, "thesis": "t"})]},
            {"text": "done"},
        ]
    )
    summary = TradingAgent(s, ex, data, client=client).run_cycle()
    # Two model calls, each 10 prompt + 5 completion tokens, nothing cached: 2 * (10*$1 + 5*$2) = $40
    assert summary["cost_usd"] == pytest.approx(40.0)
    assert AICostLedger(s).load()["cycles"] == 1
    assert AICostLedger(s).price(10, 4, 0) == pytest.approx(6 * 1.0 + 4 * 0.1)  # cached tokens are cheaper

    data.prices["BTC"] = 102.0  # +2% on $5,000 = +$100 trading profit
    acct = ex.account()
    pnl = ex.risk.pnl(acct.equity)
    assert pnl["trading_pnl_usd"] == pytest.approx(100.0)
    assert pnl["ai_cost_usd"] == pytest.approx(40.0)
    assert pnl["net_pnl_usd"] == pytest.approx(60.0)

    tracker = SimTracker(s, broker)
    tracker.record(acct, data.mids())
    rep = tracker.report()
    assert rep["trading_pnl_usd"] == pytest.approx(100.0) and rep["net_pnl_usd"] == pytest.approx(60.0)
    assert rep["net_return_pct"] == pytest.approx(0.6)

    data.prices["BTC"] = 99.0  # a trading loss gets bigger once the AI bill is added
    assert ex.risk.pnl(ex.account().equity)["net_pnl_usd"] == pytest.approx(-50.0 - 40.0)


# ------------------------------------------------------------------ luck-adjusted statistics
def test_sharpe_statistics_separate_edge_from_luck():
    from hyperbot.stats import deflated_sharpe, expected_max_sharpe, half_kelly, probabilistic_sharpe

    rng = np.random.default_rng(0)
    edge = pd.Series(rng.normal(0.002, 0.01, 2000))  # real edge, long record
    noise = pd.Series(rng.normal(0.0, 0.01, 2000))
    short = edge.iloc[:60]
    assert probabilistic_sharpe(edge) > 0.99
    assert 0.05 < probabilistic_sharpe(noise) < 0.95
    assert probabilistic_sharpe(short) < probabilistic_sharpe(edge)  # same edge, less evidence
    # The more candidates you tried, the higher the bar and the lower the deflated figure.
    assert expected_max_sharpe(100, 0.001) > expected_max_sharpe(10, 0.001) > 0
    assert deflated_sharpe(short, 200, 0.02) < deflated_sharpe(short, 2, 0.02) <= probabilistic_sharpe(short)
    assert half_kelly(edge) == pytest.approx(0.5 * edge.mean() / edge.var(), rel=1e-9)
    assert half_kelly(-edge) < 0


def test_rule_weights_use_risk_parity_confidence_and_kelly(stack):
    from hyperbot.auto import finalize_rows, rule_based_allocations
    from hyperbot.stats import sharpe_stats

    s, *_ = stack
    rng = np.random.default_rng(1)
    base = {"oos_trades": 20, "oos_folds": 3, "oos_folds_positive": 3, "fitted_sharpe": 1.0, "atr_pct": 1.0, "live_params": {}, "interval": "4h"}
    calm = pd.Series(rng.normal(0.003, 0.01, 800))
    wild = pd.Series(rng.normal(0.006, 0.04, 800))
    dud = pd.Series(rng.normal(-0.0005, 0.01, 800))  # slightly losing: must be rejected
    rows = finalize_rows(
        [
            {**base, "coin": "BTC", "strategy": "tsmom", "oos_sharpe": 3.0, "oos_volatility_pct": 20.0, "_stats": sharpe_stats(calm)},
            {**base, "coin": "ETH", "strategy": "ema_cross", "oos_sharpe": 2.0, "oos_volatility_pct": 80.0, "_stats": sharpe_stats(wild)},
            {**base, "coin": "ETH", "strategy": "macd", "oos_sharpe": 0.6, "oos_volatility_pct": 20.0, "_stats": sharpe_stats(dud)},
        ]
    )
    assert all("_stats" not in r and 0 <= r["dsr"] <= r["psr"] <= 1 for r in rows)
    allocs = {a["strategy"]: a["weight"] for a in rule_based_allocations(s, {"rows": rows})}
    assert "macd" not in allocs  # no evidence it beats zero
    assert allocs["tsmom"] == pytest.approx(4 * allocs["ema_cross"], rel=0.01)  # a quarter of the volatility, four times the weight
    assert sum(allocs.values()) <= 1.0


def test_manager_can_take_profit_close_and_reenter(stack, monkeypatch):
    from hyperbot import auto

    s, data, broker, ex = stack
    monkeypatch.setattr(auto, "load_history", lambda *a, **k: make_df(n=50))
    monkeypatch.setattr(auto, "get_strategy", lambda name, **p: Fixed(1.0))
    monkeypatch.setattr(auto, "tradable_strategies", lambda: ["tsmom"])
    monkeypatch.setattr(auto, "load_scorecard", lambda s_: None)
    runner = auto.PortfolioRunner(s, ex)
    agent = auto.PortfolioAgent(s, ex, data, client=object(), runner=runner)
    alloc = {"coin": "BTC", "interval": "4h", "strategy": "tsmom", "weight": 0.5, "stop_loss_pct": 5, "take_profit_pct": 4}

    agent.tool_set_playbook({"allocations": [alloc], "risk_scale": 1.0, "rationale": "r"})
    runner.step(auto.load_playbook(s))
    assert broker.get_protection("BTC") == {"stop_px": pytest.approx(95.0), "tp_px": pytest.approx(104.0)}

    data.prices["BTC"] = 105.0  # take-profit hit: banked, and not re-bought on the next tick
    runner.step(auto.load_playbook(s))
    assert "BTC" not in broker.account().positions
    assert broker.account().equity == pytest.approx(10_250)
    assert runner.step(auto.load_playbook(s))[0]["status"] == "noop"

    agent.tool_set_playbook({"allocations": [alloc], "risk_scale": 1.0, "rationale": "re-enter"})  # a new decision re-opens
    assert runner.step(auto.load_playbook(s))[0]["status"] == "executed"

    out = agent.tool_close_position({"coin": "BTC", "reason": "bank it"})  # manual close holds the coin closed
    assert out["status"] == "executed" and "held_closed" in out
    assert "BTC" not in runner.state.get("trail", {})  # the next BTC trade must not inherit this one's stop
    assert runner.step(auto.load_playbook(s))[0]["status"] == "noop"
    assert not broker.account().positions


# ------------------------------------------------------------------ dynamic universe
class UniverseData(FakeData):
    def asset_contexts(self):
        def row(px, chg, vol, delisted=False):
            return {"mark_px": px, "change_24h_pct": chg, "volume_24h_usd": vol, "open_interest_usd": vol / 2,
                    "funding_annual_pct": 10.0, "funding_hourly": 0.00001, "max_leverage": 5, "delisted": delisted}

        return {
            "BTC": row(100, 1, 3e9), "ETH": row(10, 2, 1e9), "HYPE": row(30, 25, 4e8), "DOGE": row(1, -3, 2e8),
            "TINY": row(0.1, 80, 1e5), "DEAD": row(5, 50, 9e8, delisted=True), "PEPE": row(0.01, -18, 6e7),
        }


def test_universe_scan_and_shortlist():
    from hyperbot import universe

    rows = universe.scan(UniverseData(), 5e6)
    coins = [r["coin"] for r in rows]
    assert coins[0] == "BTC" and "TINY" not in coins and "DEAD" not in coins  # illiquid and delisted are out
    picks = universe.shortlist(rows, ["BTC", "ETH"], 2)
    assert picks[:2] == ["BTC", "ETH"] and "HYPE" in picks and len(picks) == 4  # biggest mover is included


def test_non_core_coins_get_a_tighter_cap_and_must_be_in_universe(stack):
    s, data, broker, ex = stack
    data.prices["HYPE"] = 30.0
    s.core_coins = ["BTC", "ETH"]
    s.max_position_pct, s.max_alt_position_pct, s.max_leverage = 300.0, 150.0, 5.0
    assert ex.set_target("HYPE", 5000, stop_loss_pct=5)["status"] == "rejected"  # not researched yet
    s.coins.append("HYPE")
    assert ex.set_target("HYPE", 50_000, stop_loss_pct=5)["approved_target_usd"] == pytest.approx(15_000)
    assert ex.set_target("BTC", 50_000, stop_loss_pct=5)["approved_target_usd"] == pytest.approx(30_000)


def test_manager_can_scan_and_research_a_new_coin(stack, monkeypatch):
    from hyperbot import auto

    s, data, broker, ex = stack
    s.universe_mode, s.core_coins, s.research_intervals = "auto", ["BTC", "ETH"], ["4h"]
    udata = UniverseData()
    monkeypatch.setattr(auto, "load_history", lambda *a, **k: make_df(n=900))
    monkeypatch.setattr(auto, "tradable_strategies", lambda: ["ema_cross"])
    agent = auto.PortfolioAgent(s, ex, udata, client=object(), runner=auto.PortfolioRunner(s, ex))
    names = {t["name"] for t in agent.tool_defs}
    assert {"scan_market", "research_coin", "search_news", "get_trending", "close_position", "set_playbook"} <= names
    scan = agent.tool_scan_market({})
    assert scan["researched_universe"] == ["BTC", "ETH"] and scan["markets"][0]["coin"] == "BTC"
    assert "error" in agent.tool_research_coin({"coin": "TINY"})  # too illiquid
    out = agent.tool_research_coin({"coin": "hype"})
    assert out["rows"] and out["rows"][0]["coin"] == "HYPE" and "psr" in out["rows"][0]
    assert "HYPE" in s.coins
    card = auto.load_scorecard(s)
    assert card["coins"] == s.coins and any(r["coin"] == "HYPE" for r in card["rows"])
    s2 = Settings(state_dir=s.state_dir, coins=["BTC", "ETH"], core_coins=["BTC", "ETH"], universe_mode="auto")
    auto.universe.restore(s2)
    assert "HYPE" in s2.coins  # survives a restart


def test_discretionary_and_hedged_playbook(stack, monkeypatch):
    from hyperbot import auto
    from hyperbot.strategies import REGISTRY, tradable_strategies

    assert "hold_long" in REGISTRY and "hold_long" not in tradable_strategies()  # usable, but never researched
    s, data, broker, ex = stack
    monkeypatch.setattr(auto, "load_history", lambda *a, **k: make_df(n=50))
    card = _card([{"coin": "ETH", "interval": "4h", "strategy": "tsmom", "oos_sharpe": 1.0, "atr_pct": 2.0}])
    pb, warnings = auto.make_playbook(
        s,
        card,
        [
            {"coin": "ETH", "interval": "4h", "strategy": "hold_long", "weight": 0.6, "stop_loss_pct": 0, "take_profit_pct": 9},
            {"coin": "BTC", "interval": "4h", "strategy": "hold_short", "weight": 0.4, "stop_loss_pct": 4, "take_profit_pct": 0},
        ],
        source="llm",
    )
    assert not warnings
    assert [(a["strategy"], a["stop_loss_pct"], a["take_profit_pct"]) for a in pb["allocations"]] == [("hold_long", 6.0, 9.0), ("hold_short", 4.0, 0.0)]
    auto.PortfolioRunner(s, ex).step(pb)
    pos = broker.account().positions
    assert pos["ETH"].notional == pytest.approx(6000) and pos["BTC"].notional == pytest.approx(-4000)  # long one, short the other
    assert broker.get_protection("ETH") == {"stop_px": pytest.approx(9.4), "tp_px": pytest.approx(10.9)}


def test_scorecard_rows_carry_coin_momentum(monkeypatch):
    from hyperbot import auto

    monkeypatch.setattr(auto, "tradable_strategies", lambda: ["ema_cross"])
    rows = auto.score_frame(make_df(n=1200), "X", "1h", BacktestConfig(), log=lambda m: None)
    assert rows and {"coin_return_7d_pct", "coin_return_30d_pct", "coin_daily_vol_pct"} <= set(rows[0])
    assert rows[0]["coin_daily_vol_pct"] > 0


def test_research_backtests_carry_the_live_stop_and_trail(monkeypatch, tmp_path):
    from hyperbot import auto

    s = Settings(state_dir=tmp_path, data_dir=tmp_path, reports_dir=tmp_path, default_trail_mult=2.0, max_stop_loss_pct=10)
    cfg = auto.live_exits(s, BacktestConfig(), atr_pct=1.5)
    assert cfg.stop_loss_pct == pytest.approx(4.5)  # 3 x ATR, as the playbook would set it
    assert cfg.trail_pct == pytest.approx(9.0) and cfg.breakeven_at_pct == pytest.approx(9.0)  # 2 x the stop
    assert auto.live_exits(None, BacktestConfig(), 1.5).stop_loss_pct is None  # no settings: as before
    s.default_trail_mult = 0.0
    assert auto.live_exits(s, BacktestConfig(), 1.5).trail_pct is None
    s.max_trail_pct = 3.0  # the owner's trailing cap applies in research too
    assert auto.live_exits(s, BacktestConfig(), 1.5).trail_pct == pytest.approx(3.0)

    seen = []
    real = auto.grid_search
    monkeypatch.setattr(auto, "tradable_strategies", lambda: ["ema_cross"])
    monkeypatch.setattr(auto, "grid_search", lambda df, name, cfg, **kw: seen.append(cfg) or real(df, name, cfg, **kw))
    rows = auto.score_frame(make_df(n=1200), "X", "1h", BacktestConfig(), log=lambda m: None, settings=s)
    assert rows and seen and seen[0].stop_loss_pct and seen[0].stop_loss_pct > 0


def test_deposits_do_not_distort_daily_loss_or_drawdown(tmp_path):
    s = Settings(state_dir=tmp_path, coins=["BTC"], max_daily_loss_pct=10, max_drawdown_pct=30)
    rm = RiskManager(s)
    rm.update(5.8, net_deposits=5.8)
    assert rm.daily_pnl_pct(5.8) == pytest.approx(0.0)
    rm.update(30.8, net_deposits=30.8)  # a $25 deposit is not a 431% gain
    assert rm.daily_pnl_pct(30.8) == pytest.approx(0.0)
    assert rm.state["high_water_mark"] == pytest.approx(30.8)
    rm.update(27.0, net_deposits=30.8)  # a real loss still registers against the topped-up balance
    assert rm.daily_pnl_pct(27.0) == pytest.approx(-12.34, abs=0.01)
    acct = AccountState(27.0, 27.0, 0.0, {})
    assert not rm.check("BTC", 20.0, acct).approved  # past the 10% daily loss limit
    rm.update(17.0, net_deposits=20.8)  # withdrawing $10 is not a drawdown
    assert not rm.state["halted"]
    assert rm.pnl(17.0, 20.8)["trading_pnl_usd"] == pytest.approx(-3.8)


def test_ai_can_set_its_own_limits_within_outer_bounds(stack, monkeypatch):
    from hyperbot import auto
    from hyperbot.risk import LIMIT_BOUNDS, set_limit_overrides

    s, data, broker, ex = stack
    assert "error" in set_limit_overrides(s, {"max_leverage": 10})  # off unless the owner allows it
    s.ai_sets_limits = True
    agent = auto.PortfolioAgent(s, ex, data, client=object(), runner=auto.PortfolioRunner(s, ex))
    out = agent.tool_set_risk_limits(
        {"max_leverage": 8, "max_position_pct": 500, "max_daily_loss_pct": 99, "max_drawdown_pct": 0,
         "max_trades_per_day": 0, "max_stop_loss_pct": 25, "require_stop": False, "rationale": "concentrated plan"}
    )
    assert out["applied"]["max_leverage"] == 8 and s.max_leverage == 8
    assert s.max_daily_loss_pct == LIMIT_BOUNDS["max_daily_loss_pct"][1]  # 99% clamped to the outer bound
    assert s.max_drawdown_pct == 20.0  # 0 = unchanged
    assert s.require_stop is False and out["limits_now"]["stop_loss_required"] is False

    # No-stop positions are now possible, and the bigger cap is live.
    r = ex.set_target("BTC", 60_000, stop_loss_pct=None)
    assert r["status"] == "executed" and r["approved_target_usd"] == pytest.approx(50_000) and r["stop_px"] is None
    assert broker.get_protection("BTC").get("stop_px") is None

    # The choice survives a restart.
    s2 = Settings(state_dir=s.state_dir, coins=["BTC", "ETH"], ai_sets_limits=True)
    RiskManager(s2)
    assert s2.max_leverage == 8 and s2.require_stop is False

    # A playbook can ask for no stop only while stops are optional.
    pb, _ = auto.make_playbook(s, None, [{"coin": "ETH", "interval": "4h", "strategy": "hold_long", "weight": 0.5, "stop_loss_pct": -1, "take_profit_pct": 0}])
    assert pb["allocations"][0]["stop_loss_pct"] == 0.0
    s.require_stop = True
    pb, warnings = auto.make_playbook(s, None, [{"coin": "ETH", "interval": "4h", "strategy": "hold_long", "weight": 0.5, "stop_loss_pct": -1, "take_profit_pct": 0}])
    assert pb["allocations"][0]["stop_loss_pct"] > 0 and warnings


def test_trailing_stop_ratchets_and_survives_playbook_rewrites(stack, monkeypatch):
    from hyperbot import auto

    s, data, broker, ex = stack
    monkeypatch.setattr(auto, "load_history", lambda *a, **k: make_df(n=50))
    monkeypatch.setattr(auto, "get_strategy", lambda name, **p: Fixed(1.0))
    runner = auto.PortfolioRunner(s, ex)
    alloc = {"coin": "BTC", "interval": "4h", "strategy": "hold_long", "weight": 0.5, "stop_loss_pct": 4, "take_profit_pct": 0, "trail_pct": 4, "breakeven_at_pct": 3}
    pb, _ = auto.make_playbook(s, None, [alloc])
    runner.step(pb)
    assert broker.get_protection("BTC")["stop_px"] == pytest.approx(96.0)  # entry 100, 4% stop

    data.prices["BTC"] = 102.0  # winning a little: the stop follows 4% behind the best price
    runner.step(pb)
    assert broker.get_protection("BTC")["stop_px"] == pytest.approx(97.92)

    data.prices["BTC"] = 103.5  # past the break-even trigger: worst case is now a scratch
    runner.step(pb)
    assert broker.get_protection("BTC")["stop_px"] == pytest.approx(100.1)

    data.prices["BTC"] = 110.0  # keeps ratcheting: 4% behind 110
    runner.step(pb)
    assert broker.get_protection("BTC")["stop_px"] == pytest.approx(105.6)

    data.prices["BTC"] = 108.0  # a pullback never moves the stop back
    runner.step(pb)
    assert broker.get_protection("BTC")["stop_px"] == pytest.approx(105.6)

    # The manager rewrites the plan with a wider stop and a bigger size: the ratchet holds.
    wider = {**alloc, "weight": 0.9, "stop_loss_pct": 8, "trail_pct": 8}
    pb2, _ = auto.make_playbook(s, None, [wider])
    assert runner.step(pb2)[0]["status"] == "executed"
    assert broker.get_protection("BTC")["stop_px"] == pytest.approx(105.6)

    data.prices["BTC"] = 105.0  # reversal: out with the profit, and not straight back in
    runner.step(pb2)
    assert "BTC" not in broker.account().positions
    assert broker.account().equity == pytest.approx(10_140, abs=1)  # +250 on the first 50 units, -110 on the add at 108
    assert runner.step(pb2)[0]["status"] == "noop"


def test_trailing_can_be_switched_off_and_works_for_shorts(stack, monkeypatch):
    from hyperbot import auto

    s, data, broker, ex = stack
    monkeypatch.setattr(auto, "load_history", lambda *a, **k: make_df(n=50))
    monkeypatch.setattr(auto, "get_strategy", lambda name, **p: Fixed(-1.0))
    s.rebalance_band = 0.10  # the scenario below relies on the resize after a 10% move
    runner = auto.PortfolioRunner(s, ex)
    off, _ = auto.make_playbook(s, None, [{"coin": "BTC", "interval": "4h", "strategy": "hold_short", "weight": 0.5, "stop_loss_pct": 5, "take_profit_pct": 0}])  # trailing is off unless asked for
    runner.step(off)
    data.prices["BTC"] = 90.0
    runner.step(off)
    # No trailing: the stop stays a fixed 5% from the entry. (Adding at 90 lowered the average entry
    # to 98.57, so the level is 103.5; without the fix a resize would have dragged it to 94.5.)
    assert broker.get_protection("BTC")["stop_px"] == pytest.approx(103.5, abs=0.01)

    on, _ = auto.make_playbook(s, None, [{"coin": "BTC", "interval": "4h", "strategy": "hold_short", "weight": 0.5, "stop_loss_pct": 5, "take_profit_pct": 0, "trail_pct": 3, "breakeven_at_pct": 2}])
    runner.step(on)
    assert broker.get_protection("BTC")["stop_px"] == pytest.approx(92.7)  # 3% above the best (lowest) price for a short
    data.prices["BTC"] = 80.0
    runner.step(on)
    assert broker.get_protection("BTC")["stop_px"] == pytest.approx(82.4)


def test_backtest_trailing_stop_locks_in_profit():
    # Up 30%, then all the way back down below the entry.
    up, down = np.linspace(100, 130, 40), np.linspace(130, 80, 60)
    close = np.concatenate([np.full(5, 100.0), up, down])
    idx = pd.date_range("2025-01-01", periods=len(close), freq="1h", tz="UTC")
    open_ = np.concatenate([[100.0], close[:-1]])
    df = pd.DataFrame({"open": open_, "high": np.maximum(open_, close), "low": np.minimum(open_, close), "close": close, "volume": 1.0, "funding": 0.0}, index=idx)
    fixed = run_backtest(df, Fixed(1.0), replace_cfg(FREE, stop_loss_pct=10.0))
    trailed = run_backtest(df, Fixed(1.0), replace_cfg(FREE, stop_loss_pct=10.0, trail_pct=10.0, breakeven_at_pct=10.0))
    assert fixed.trades.iloc[0]["reason"] == "stop_loss" and fixed.metrics["total_return_pct"] == pytest.approx(-10.0, abs=0.5)
    assert trailed.trades.iloc[0]["reason"] == "trailing_stop"
    assert trailed.metrics["total_return_pct"] == pytest.approx(17.0, abs=1.0)  # out 10% below the 130 peak
    # Break-even alone: the winner ends as a scratch instead of a loss.
    scratch = run_backtest(df, Fixed(1.0), replace_cfg(FREE, stop_loss_pct=10.0, breakeven_at_pct=10.0))
    assert scratch.metrics["total_return_pct"] == pytest.approx(0.1, abs=0.2)


# ------------------------------------------------------------------ overfitting probability, HRP, time limit
def test_pbo_tells_real_tuning_from_noise():
    from hyperbot.stats import pbo_cscv

    rng = np.random.default_rng(3)
    n = 1600
    noise = pd.DataFrame(rng.normal(0, 0.01, (n, 12)))  # twelve parameter sets, none with any edge
    real = noise.copy()
    real[0] += 0.002  # one parameter set that genuinely works, all the time
    assert pbo_cscv(real)["pbo"] < 0.1
    assert pbo_cscv(noise)["pbo"] > 0.3  # the in-sample winner is often below the median out-of-sample
    assert pbo_cscv(noise.iloc[:, :3]) is None  # too few parameter sets to say anything


def test_hrp_treats_correlated_bets_as_one():
    from hyperbot.stats import hrp_weights

    rng = np.random.default_rng(4)
    market = rng.normal(0, 0.02, 400)
    frame = pd.DataFrame(
        {
            "a": market + rng.normal(0, 0.002, 400),  # three near-copies of the same bet
            "b": market + rng.normal(0, 0.002, 400),
            "c": market + rng.normal(0, 0.002, 400),
            "d": rng.normal(0, 0.02, 400),  # one independent bet of similar volatility
        }
    )
    w = hrp_weights(frame)
    assert w.sum() == pytest.approx(1.0)
    assert w["d"] > 0.35  # plain inverse volatility would give it about 0.25
    assert w[["a", "b", "c"]].max() < w["d"]


def test_backtest_time_limit_exits_stale_trades():
    df = make_df(n=200, drift=0.0)
    df["funding"] = 0.0
    res = run_backtest(df, Fixed(1.0), replace_cfg(FREE, max_hold_bars=24))
    assert len(res.trades) == 1 and res.trades.iloc[0]["reason"] == "time_limit"
    held = (res.trades.iloc[0]["exit_time"] - res.trades.iloc[0]["entry_time"]) / pd.Timedelta(hours=1)
    assert held == 24


def test_walk_forward_embargo_shortens_training_only():
    df = make_df(n=1200)
    grid = {"fast": [10, 20], "slow": [50, 100]}
    a = walk_forward(df, "ema_cross", BacktestConfig(), grid=grid, n_splits=3, embargo=0)
    b = walk_forward(df, "ema_cross", BacktestConfig(), grid=grid, n_splits=3, embargo=40)
    assert [f["test_start"] for f in a["folds"]] == [f["test_start"] for f in b["folds"]]  # test slices are unchanged
    assert len(b["oos_equity"]) == len(a["oos_equity"])


def test_scorecard_has_pbo_and_rule_uses_hrp(stack, monkeypatch):
    from hyperbot import auto

    s, *_ = stack
    monkeypatch.setattr(auto, "tradable_strategies", lambda: ["ema_cross"])
    rows = auto.score_frame(make_df(n=1500), "BTC", "1h", BacktestConfig(), log=lambda m: None)
    assert "pbo" in rows[0] and rows[0]["configs_tried"] == 9 and "_oos_daily" in rows[0]
    returns: dict = {}
    auto.finalize_rows(rows, returns)
    assert "_oos_daily" not in rows[0] and "BTC|1h|ema_cross" in returns

    # Three near-identical legs and one independent leg: the rule gives the independent one more.
    rng = np.random.default_rng(5)
    days = [str(d.date()) for d in pd.date_range("2026-01-01", periods=120)]
    market = rng.normal(0.002, 0.02, 120)
    series = {
        "BTC|4h|tsmom": market + rng.normal(0, 0.002, 120),
        "ETH|4h|tsmom": market + rng.normal(0, 0.002, 120),
        "SOL|4h|tsmom": market + rng.normal(0, 0.002, 120),
        "HYPE|4h|ou_reversion": rng.normal(0.002, 0.02, 120),
    }
    rets = {k: dict(zip(days, map(float, v))) for k, v in series.items()}
    s.coins[:] = ["BTC", "ETH", "SOL", "HYPE"]
    base = {"oos_trades": 20, "oos_folds": 3, "oos_folds_positive": 3, "fitted_sharpe": 1.0, "atr_pct": 1.0, "live_params": {}, "interval": "4h", "oos_sharpe": 2.0, "oos_volatility_pct": 30.0}
    card = {"rows": [{**base, "coin": k.split("|")[0], "strategy": k.split("|")[2]} for k in series]}
    w = {a["coin"]: a["weight"] for a in auto.rule_based_allocations(s, card, returns=rets)}
    assert w["HYPE"] > max(w["BTC"], w["ETH"], w["SOL"]) and sum(w.values()) == pytest.approx(1.0)
    overfit = {"rows": [{**card["rows"][0], "pbo": 0.8}]}
    assert auto.rule_based_allocations(s, overfit, returns=rets) == []  # overfit tuning is rejected


def test_time_limit_closes_a_live_position(stack, monkeypatch):
    from hyperbot import auto

    s, data, broker, ex = stack
    monkeypatch.setattr(auto, "load_history", lambda *a, **k: make_df(n=50))
    monkeypatch.setattr(auto, "get_strategy", lambda name, **p: Fixed(1.0))
    runner = auto.PortfolioRunner(s, ex)
    pb, _ = auto.make_playbook(s, None, [{"coin": "BTC", "interval": "4h", "strategy": "hold_long", "weight": 0.5, "stop_loss_pct": 5, "take_profit_pct": 0, "max_hold_hours": 6}])
    assert pb["allocations"][0]["max_hold_hours"] == 6
    runner.step(pb)
    assert "BTC" in broker.account().positions
    runner.state["trail"]["BTC"]["opened"] -= 7 * 3600  # seven hours later
    runner.step(pb)
    assert "BTC" not in broker.account().positions
    assert runner.step(pb)[0]["status"] == "noop"  # and it stays out until the plan changes


def test_default_wide_trail_protects_a_big_winner(stack, monkeypatch):
    from hyperbot import auto

    s, data, broker, ex = stack
    s.default_trail_mult = 2.0
    monkeypatch.setattr(auto, "load_history", lambda *a, **k: make_df(n=50))
    monkeypatch.setattr(auto, "get_strategy", lambda name, **p: Fixed(-1.0))
    runner = auto.PortfolioRunner(s, ex)
    pb, _ = auto.make_playbook(s, None, [{"coin": "BTC", "interval": "4h", "strategy": "hold_short", "weight": 0.5, "stop_loss_pct": 4, "take_profit_pct": 0}])
    runner.step(pb)
    assert broker.get_protection("BTC")["stop_px"] == pytest.approx(104.0)  # short from 100 with a 4% stop
    data.prices["BTC"] = 95.0  # +5%: an 8% trail from here (102.6) is the first improvement on the stop
    runner.step(pb)
    assert broker.get_protection("BTC")["stop_px"] < 104.0
    data.prices["BTC"] = 80.0  # +20%: stop is now far below the entry, so most of the gain is locked
    runner.step(pb)
    stop = broker.get_protection("BTC")["stop_px"]
    assert stop == pytest.approx(86.4) and stop < broker.account().positions["BTC"].entry_px
    assert "2x the stop distance" in ex.risk.limits()["default_trailing"]
    # A trade can still opt out.
    off, _ = auto.make_playbook(s, None, [{"coin": "ETH", "interval": "4h", "strategy": "hold_short", "weight": 0.2, "stop_loss_pct": 4, "take_profit_pct": 0, "trail_pct": -1, "breakeven_at_pct": -1}])
    assert off["allocations"][0]["trail_pct"] == -1.0


def test_stop_out_triggers_an_immediate_review_with_cooldown(stack, monkeypatch):
    from hyperbot import auto

    s, data, broker, ex = stack
    card = _card([{"coin": "BTC", "interval": "4h", "strategy": "tsmom", "oos_sharpe": 1.5}])
    card["generated"] = auto.utc_now().isoformat()
    card["rows"][0]["pbo"] = 0.1
    monkeypatch.setattr(auto, "load_scorecard", lambda s_: card)
    monkeypatch.setattr(auto, "load_history", lambda *a, **k: make_df(n=50))
    monkeypatch.setattr(auto, "get_strategy", lambda name, **p: Fixed(1.0))
    s.max_daily_loss_pct, s.max_drawdown_pct = 50.0, 80.0  # keep the loss limits out of this test's way
    pilot = auto.AutoPilot(s, ex, use_llm=False, log=lambda m: None)
    reviews = []
    original = pilot.manage
    monkeypatch.setattr(pilot, "manage", lambda c, fresh, event="", **k: (reviews.append(event), original(c, fresh, event, **k))[1])

    pilot.tick()
    assert "BTC" in broker.account().positions and reviews == [""]  # the first, routine review
    pilot.tick()
    assert len(reviews) == 1  # nothing happened: no extra review

    data.prices["BTC"] = 90.0  # through the stop
    pilot.tick()
    assert "BTC" not in broker.account().positions
    assert len(reviews) == 2 and "BTC long was closed" in reviews[1]

    # A second stop-out straight afterwards waits for the cooldown.
    auto.make_playbook(s, card, [{"coin": "BTC", "interval": "4h", "strategy": "tsmom", "weight": 0.5, "stop_loss_pct": 3}])
    pilot.runner.state["blocked"].clear()
    pilot.runner.state["cooldown"].clear()  # re-entry cooldown is tested on its own; this test is about reviews
    pilot.tick()
    assert "BTC" in broker.account().positions
    data.prices["BTC"] = 80.0
    pilot.tick()
    assert "BTC" not in broker.account().positions and len(reviews) == 2


def test_sharp_equity_move_triggers_a_review_with_cooldown(stack, monkeypatch):
    from hyperbot import auto

    s, data, broker, ex = stack
    card = _card([{"coin": "BTC", "interval": "4h", "strategy": "tsmom", "oos_sharpe": 1.5}])
    card["generated"] = auto.utc_now().isoformat()
    card["rows"][0]["pbo"] = 0.1
    monkeypatch.setattr(auto, "load_scorecard", lambda s_: card)
    monkeypatch.setattr(auto, "load_history", lambda *a, **k: make_df(n=50))
    monkeypatch.setattr(auto, "get_strategy", lambda name, **p: Fixed(1.0))
    s.max_daily_loss_pct, s.max_drawdown_pct, s.review_move_pct = 50.0, 80.0, 3.0
    pilot = auto.AutoPilot(s, ex, use_llm=False, log=lambda m: None)
    reviews = []
    original = pilot.manage
    monkeypatch.setattr(pilot, "manage", lambda c, fresh, event="", **k: (reviews.append((event, k.get("ask", ""))), original(c, fresh, event, **k))[1])

    pilot.tick()
    weight = broker.account().positions["BTC"].notional / 10_000
    assert weight > 0.1 and len(reviews) == 1
    data.prices["BTC"] = 100 * (1 + 0.01 / weight)  # +1% of equity: ordinary noise
    pilot.tick()
    assert len(reviews) == 1
    data.prices["BTC"] = 100 * (1 + 0.04 / weight)  # +4% of equity since the last review
    pilot.tick()
    assert len(reviews) == 2 and "gained 4.0%" in reviews[1][0] and reviews[1][1] == pilot.MOVE_ASK
    pilot.tick()
    assert len(reviews) == 2  # measured from the review just held, so no repeat
    data.prices["BTC"] = 100 * (1 + 0.005 / weight)  # gives 3.5% back, but inside the half-hour cooldown
    pilot.tick()
    assert len(reviews) == 2
    pilot.last_event_review = 0.0
    pilot.tick()
    assert len(reviews) == 3 and "lost" in reviews[2][0]
    s.review_move_pct = 0.0  # off
    pilot.last_event_review = 0.0
    data.prices["BTC"] = 100 * (1 + 0.06 / weight)
    pilot.tick()
    assert len(reviews) == 3


def test_owner_trailing_cap_overrides_wider_or_off_settings(stack, monkeypatch):
    from hyperbot import auto

    s, data, broker, ex = stack
    s.max_trail_pct = 3.0
    monkeypatch.setattr(auto, "load_history", lambda *a, **k: make_df(n=50))
    monkeypatch.setattr(auto, "get_strategy", lambda name, **p: Fixed(-1.0))
    runner = auto.PortfolioRunner(s, ex)
    wide = {"interval": "4h", "strategy": "hold_short", "weight": 0.3, "stop_loss_pct": 5, "take_profit_pct": 0}
    pb, _ = auto.make_playbook(s, None, [{**wide, "coin": "BTC", "trail_pct": 8, "breakeven_at_pct": -1}, {**wide, "coin": "ETH", "trail_pct": -1, "breakeven_at_pct": -1}])
    runner.step(pb)
    data.prices["BTC"], data.prices["ETH"] = 96.0, 9.6  # shorts from 100 and 10, now +4%
    runner.step(pb)
    for coin, entry in (("BTC", 100.0), ("ETH", 10.0)):
        stop = broker.get_protection(coin)["stop_px"]
        assert stop == pytest.approx(entry * 0.96 * 1.03) and stop < entry  # 3% behind the best price: profit is locked
    tight, _ = auto.make_playbook(s, None, [{**wide, "coin": "BTC", "trail_pct": 1, "breakeven_at_pct": 1}])
    runner.step(tight)
    assert broker.get_protection("BTC")["stop_px"] == pytest.approx(96.0 * 1.01)  # tighter than the cap is allowed
    assert "at most 3%" in ex.risk.limits()["owner_trailing_cap"]


def test_profit_target_banks_everything_then_waits_for_a_new_playbook(stack, monkeypatch):
    from hyperbot import auto

    s, data, broker, ex = stack
    card = _card([{"coin": "BTC", "interval": "4h", "strategy": "tsmom", "oos_sharpe": 1.5}])
    card["generated"] = auto.utc_now().isoformat()
    card["rows"][0]["pbo"] = 0.1
    monkeypatch.setattr(auto, "load_scorecard", lambda s_: card)
    monkeypatch.setattr(auto, "load_history", lambda *a, **k: make_df(n=50))
    monkeypatch.setattr(auto, "get_strategy", lambda name, **p: Fixed(1.0))
    s.max_daily_loss_pct, s.max_drawdown_pct, s.review_move_pct, s.profit_target_pct = 50.0, 80.0, 0.0, 5.0
    s.bank_fraction = 1.0
    pilot = auto.AutoPilot(s, ex, use_llm=False, log=lambda m: None)
    reviews = []
    original = pilot.manage
    monkeypatch.setattr(pilot, "manage", lambda c, fresh, event="", **k: (reviews.append((event, k.get("ask", ""))), original(c, fresh, event, **k))[1])

    pilot.tick()
    weight = broker.account().positions["BTC"].notional / 10_000
    assert pilot.runner.state["bank_ref"] == pytest.approx(10_000) and len(reviews) == 1
    data.prices["BTC"] = 100 * (1 + 0.03 / weight)  # +3%: short of the 5% target
    pilot.tick()
    assert len(reviews) == 1 and broker.account().positions["BTC"].entry_px == pytest.approx(100.0)
    top = 100 * (1 + 0.06 / weight)
    data.prices["BTC"] = top  # +6% of the account
    pilot.tick()
    assert len(reviews) == 2 and "profit target" in reviews[1][0] and reviews[1][1] == pilot.BANK_ASK
    assert pilot.runner.state["bank_ref"] == pytest.approx(10_600)  # the next target is measured from here
    assert not pilot.runner.state["blocked"]  # our own close is not a stop-out
    assert not broker.account().positions and auto.load_playbook(s) is None  # closed, and the old playbook does not reopen it
    pilot.tick()
    assert not broker.account().positions  # still flat: only a new playbook from the manager may trade
    pilot._rules(card, "stands in for the manager's new playbook")
    pilot.runner.state.pop("bank_retired", None)  # what tool_set_playbook does
    pilot.tick()
    assert broker.account().positions["BTC"].entry_px == pytest.approx(top)  # rebuilt by the new decision
    assert len(reviews) == 2  # no repeat until another 5% is made
    # A jump far beyond the target in one tick looks like a deposit the ledger has not shown yet: wait.
    data.prices["BTC"] = top * (1 + 0.22 / weight)  # over four times the target, under the 25% that reads as a resize
    pilot.tick()
    assert len(reviews) == 2
    assert "5% of the account per day" in ex.risk.limits()["owner_profit_target"]


def test_deposit_seen_in_the_balance_before_the_ledger_is_not_a_drawdown(tmp_path):
    s = Settings(state_dir=tmp_path, coins=["BTC"], max_daily_loss_pct=10, max_drawdown_pct=30)
    rm = RiskManager(s)
    rm.update(33.0, net_deposits=30.8)
    rm.update(534.0, net_deposits=30.8)  # the $501 has arrived but the ledger has not reported it yet
    rm.update(534.0, net_deposits=531.8)  # now it has
    assert rm.state["high_water_mark"] == pytest.approx(534.0) and not rm.state["halted"]
    assert rm.daily_pnl_pct(534.0) == pytest.approx(0.0, abs=0.5)
    rm.update(500.0, net_deposits=531.8)  # a real 6% loss afterwards is still measured correctly
    assert not rm.state["halted"] and rm.daily_pnl_pct(500.0) == pytest.approx(-6.4, abs=0.2)
    rm.update(370.0, net_deposits=531.8)
    assert rm.state["halted"]  # and a real 30% drawdown still halts


def test_profit_target_banks_half_and_protects_the_rest(stack, monkeypatch):
    from hyperbot import auto

    s, data, broker, ex = stack
    monkeypatch.setattr(auto, "load_history", lambda *a, **k: make_df(n=50))
    monkeypatch.setattr(auto, "get_strategy", lambda name, **p: Fixed(1.0))
    card = _card([{"coin": "BTC", "interval": "4h", "strategy": "tsmom", "oos_sharpe": 1.5}])
    card["generated"] = auto.utc_now().isoformat()
    card["rows"][0]["pbo"] = 0.1
    monkeypatch.setattr(auto, "load_scorecard", lambda s_: card)
    s.max_daily_loss_pct, s.max_drawdown_pct, s.review_move_pct, s.profit_target_pct = 50.0, 80.0, 0.0, 5.0
    assert s.bank_fraction == 0.5
    pilot = auto.AutoPilot(s, ex, use_llm=False, log=lambda m: None)
    auto.make_playbook(s, card, [{"coin": "BTC", "interval": "4h", "strategy": "tsmom", "weight": 0.8, "stop_loss_pct": 5, "trail_pct": -1, "breakeven_at_pct": -1}])
    events = []
    original = pilot.manage
    monkeypatch.setattr(pilot, "manage", lambda c, fresh, event="", **k: (events.append(event), original(c, fresh, event, **k))[1])

    pilot.tick()
    assert broker.account().positions["BTC"].notional == pytest.approx(8000)
    data.prices["BTC"] = 107.5  # +7.5% on 0.8x = +6% of the account
    pilot.tick()
    pos = broker.account().positions["BTC"]
    assert pos.notional == pytest.approx(8600 * 0.5, rel=0.02)  # half of the position is banked
    assert auto.load_playbook(s)["allocations"][0]["weight"] == pytest.approx(0.8)  # the manager's weight is untouched
    assert pilot.runner.state["bank_factor"]["BTC"] == pytest.approx(0.5)  # the banked half is held off after sizing
    assert broker.get_protection("BTC")["stop_px"] == pytest.approx(100.1)  # the rest cannot become a loss
    assert "50% of every position closed" in events[-1]
    pilot.tick()
    assert broker.account().positions["BTC"].notional == pytest.approx(pos.notional, rel=0.02) and len(events) == 2


def test_bank_survives_the_volatility_target(stack, monkeypatch):
    """With the risk overlay active, a partial bank must stay banked: the vol target measures the playbook's
    own weights, so halving the position does not make it scale the book back up (audit finding, 2026-11-21)."""
    from hyperbot import auto

    s, data, broker, ex = stack
    rng = np.random.default_rng(3)
    idx = pd.date_range(end=pd.Timestamp.now(tz="UTC").floor("4h") - pd.Timedelta(hours=4), periods=600, freq="4h")
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(idx))))
    df = pd.DataFrame({"open": close, "high": close, "low": close, "close": close, "volume": 1.0, "funding": 0.0}, index=idx)
    monkeypatch.setattr(auto, "load_history", lambda *a, **k: df)
    monkeypatch.setattr(auto, "get_strategy", lambda name, **p: Fixed(1.0))
    s.vol_target_pct, s.net_beta_cap = 40.0, 0.0
    runner = auto.PortfolioRunner(s, ex)
    pb = {"risk_scale": 1.0, "allocations": [{"coin": "BTC", "interval": "4h", "strategy": "x", "params": {}, "weight": 0.8, "stop_loss_pct": 5.0}]}
    first = runner.targets(pb)["BTC"]["fraction"]
    assert runner.state["overlay"]["vol_scale"] != 1.0  # the overlay is really on in this test
    runner.state["bank_factor"] = {"BTC": 0.5}
    assert runner.targets(pb)["BTC"]["fraction"] == pytest.approx(first * 0.5)  # stays half: nothing bought back
    pb_half = {**pb, "risk_scale": 0.5}
    runner.state.pop("bank_factor")
    assert runner.targets(pb_half)["BTC"]["fraction"] == pytest.approx(first * 0.5)  # risk_scale is honoured too
    before = dict(runner.state["overlay"])
    runner.targets(pb, commit=False)  # a read-only look changes nothing stored
    assert runner.state["overlay"] == before


def test_day_sleeve_stops_for_the_day_at_its_target_and_at_its_loss_limit(stack, monkeypatch):
    from hyperbot import auto

    s, data, broker, ex = stack
    s.research_intervals, s.day_intervals, s.day_target_pct, s.day_stop_pct = ["15m", "4h"], ["15m"], 2.0, 1.0
    s.max_daily_loss_pct, s.max_drawdown_pct = 50.0, 80.0
    monkeypatch.setattr(auto, "load_history", lambda *a, **k: make_df(n=50))
    monkeypatch.setattr(auto, "get_strategy", lambda name, **p: Fixed(1.0))
    runner = auto.PortfolioRunner(s, ex)
    base = {"strategy": "hold_long", "stop_loss_pct": 10, "take_profit_pct": 0, "trail_pct": -1, "breakeven_at_pct": -1}
    pb, _ = auto.make_playbook(s, None, [{**base, "coin": "BTC", "interval": "15m", "weight": 0.5}, {**base, "coin": "BTC", "interval": "4h", "weight": 0.3}])
    runner.step(pb)
    assert broker.account().positions["BTC"].notional == pytest.approx(8000)  # both halves on
    data.prices["BTC"] = 102.0  # the day half (0.5x) has made 1%: not there yet
    runner.step(pb)
    assert not runner.state["day"]["done"] and runner.state["day"]["pnl_pct"] == pytest.approx(1.0, abs=0.05)
    data.prices["BTC"] = 104.5  # now 2.25%: target reached
    runner.step(pb)
    assert "daily target" in runner.state["day"]["done"]
    left = broker.account().positions["BTC"].notional
    assert left == pytest.approx(0.3 * broker.account().equity, rel=0.02)  # only the swing half remains
    data.prices["BTC"] = 120.0
    runner.step(pb)
    assert runner.state["day"]["pnl_pct"] == pytest.approx(2.25, abs=0.1)  # switched off: no longer earning or losing

    # A new day starts the sleeve again; this time it runs into its loss limit.
    runner.state["day"]["date"] = "2000-01-01"
    runner.step(pb)
    assert not runner.state["day"]["done"] and broker.account().positions["BTC"].notional > left
    data.prices["BTC"] = 120.0 * 0.975  # -2.5% on 0.5x = -1.25% of the account
    runner.step(pb)
    assert "loss limit" in runner.state["day"]["done"]
    assert "15m" in ex.risk.limits()["day_trading_sleeve"]


# ------------------------------------------------------------------ copy trading
def _lb_row(addr, acct, day, week, month, allt, month_pnl, month_vlm, all_vlm=None, day_pnl=0.0, day_vlm=0.0):
    w = lambda roi, pnl=0.0, vlm=0.0: {"roi": str(roi), "pnl": str(pnl), "vlm": str(vlm)}
    return {"ethAddress": addr, "accountValue": str(acct), "windowPerformances": [
        ["day", w(day, day_pnl, day_vlm)], ["week", w(week)], ["month", w(month, month_pnl, month_vlm)],
        ["allTime", w(allt, 0.0, 3 * month_vlm if all_vlm is None else all_vlm)]]}


def _addr(i):
    return "0x" + f"{i:040x}"


def test_copy_picks_consistent_winners_not_market_makers_or_one_day_wonders(tmp_path):
    from hyperbot.copytrade import pick_leaders

    s = Settings(state_dir=tmp_path, data_dir=tmp_path)
    a = _addr
    rows = [
        _lb_row(a(1), 200_000, 0.01, 0.05, 0.20, 1.0, 40_000, 2_000_000),  # steady winner
        _lb_row(a(2), 200_000, 0.30, -0.10, 0.05, 0.2, 10_000, 1_000_000),  # huge day, losing week
        _lb_row(a(3), 5_000_000, 0.001, 0.01, 0.02, 0.05, 100_000, 5_000_000_000),  # market maker: 1000x turnover
        _lb_row(a(4), 20_000, 0.02, 0.05, 0.3, 2.0, 6_000, 100_000),  # too small
        _lb_row(a(5), 500_000, 0.02, 0.10, 0.40, 3.0, 200_000, 5_000_000),  # the best steady winner
    ]
    assert [x["wallet"] for x in pick_leaders(rows, s)] == [a(5), a(1)]


def test_copy_skips_hot_streaks_new_wallets_and_wallets_that_do_not_trade(tmp_path):
    from hyperbot.copytrade import pick_leaders

    s = Settings(state_dir=tmp_path, data_dir=tmp_path)
    a = _addr
    rows = [
        _lb_row(a(1), 800_000, 3.9, 37.0, 181.0, 200.0, 5_000_000, 0),  # +18,000% with no volume: deposits, not trading
        _lb_row(a(2), 200_000, 0.01, 0.05, 0.2, 1.0, 40_000, 100_000),  # trades only 0.5x its account a month
        _lb_row(a(3), 200_000, 0.1, 2.3, 3.2, 4.0, 400_000, 2_000_000),  # +230% in a week: a streak
        _lb_row(a(4), 200_000, 0.05, 0.5, 0.5, 0.5, 100_000, 2_000_000, all_vlm=2_000_000),  # under a month old
        _lb_row(a(5), 200_000, 0.01, 0.05, 0.2, 1.0, 40_000, 2_000_000),  # a real trader
        _lb_row("0x" + "z" * 40, 200_000, 0.01, 0.05, 0.2, 1.0, 40_000, 2_000_000),  # not a hex address
    ]
    assert [x["wallet"] for x in pick_leaders(rows, s)] == [a(5)]


class _FakeHL:
    """Answers the copy scout's /info calls from a dict that tests change between polls."""

    def __init__(self):
        self.accounts, self.mids = {}, {"BTC": 100.0, "ETH": 10.0}

    def post(self, url, json=None, timeout=None):
        import types

        body = json
        if body["type"] == "allMids":
            data = {k: str(v) for k, v in self.mids.items()}
        else:
            acct, pos = self.accounts[body["user"]]
            data = {"marginSummary": {"accountValue": str(acct)},
                    "assetPositions": [{"position": {"coin": c, "szi": str(sz), "entryPx": "100"}} for c, sz in pos.items()]}
        return types.SimpleNamespace(json=lambda: data, raise_for_status=lambda: None)

    def get(self, url, timeout=None):
        raise ConnectionError("leaderboard down")


def _scout(tmp_path):
    from hyperbot.copytrade import CopyScout

    s = Settings(state_dir=tmp_path, data_dir=tmp_path, coins=["BTC", "ETH"], taker_fee=0.0005, slippage_bps=0.0)
    hl = _FakeHL()
    scout = CopyScout(s, log=lambda m: None, session=hl)
    w = "0x" + "a" * 40
    scout.leaders = [{"wallet": w, "account_usd": 100_000, "roi_day": 0.02, "roi_week": 0.05, "roi_month": 0.2, "roi_all": 1.0, "pnl_month_usd": 20_000, "score": 1}]
    return scout, hl, w


def test_copy_signal_needs_a_hot_wallet_opening_a_real_position(tmp_path):
    scout, hl, w = _scout(tmp_path)
    t = 1_000_000.0
    hl.accounts[w] = (100_000, {})
    assert scout.poll(t) == []  # first look: nothing is "new"
    hl.accounts[w] = (101_000, {"BTC": 50.0, "ETH": 100.0})  # +1% in the hour; BTC $5,000 = 5% of it, ETH $1,000
    assert scout.poll(t + 3600) == []  # both too small a share of the account (10% minimum)
    hl.accounts[w] = (101_500, {"BTC": 200.0, "ETH": 100.0})  # BTC now 4x the size, $20,000 = 20% of the account
    new = scout.poll(t + 3660)
    assert [(x["coin"], x["side"], x["action"]) for x in new] == [("BTC", "long", "added")]
    assert scout.size(w, "BTC", 1, now=t + 3700) == 200.0 and scout.size(w, "BTC", -1, now=t + 3700) == 0.0
    assert scout.size(w, "BTC", 1, now=t + 3660 + 1000) is None  # stale data: unknown, never "out"
    hl.mids["BTC"] = 101.0
    scout.poll(t + 3660 + 900)
    assert new[0]["scores"]["15m"] == pytest.approx(1.0 - 0.1)  # +1% minus a 0.1% round trip


def test_copy_signal_is_ignored_when_the_wallet_is_not_hot(tmp_path):
    scout, hl, w = _scout(tmp_path)
    t = 1_000_000.0
    hl.accounts[w] = (100_000, {})
    scout.poll(t)
    hl.accounts[w] = (99_000, {"BTC": 300.0})  # down 1% over the hour while opening: not a hot hand
    assert scout.poll(t + 3600) == []


def test_audit_copy_a_deposit_is_not_a_hot_hand(tmp_path):
    scout, hl, w = _scout(tmp_path)
    t = 1_000_000.0
    hl.accounts[w] = (100_000, {})
    scout.poll(t)
    hl.accounts[w] = (150_000, {"BTC": 400.0})  # $50k deposited, then a $40k long
    assert scout.poll(t + 3600) == []


def test_audit_copy_a_price_move_is_not_an_add_and_one_trade_gives_one_signal(tmp_path):
    scout, hl, w = _scout(tmp_path)
    t = 1_000_000.0
    hl.accounts[w] = (100_000, {"BTC": 150.0})
    scout.poll(t)
    hl.accounts[w], hl.mids["BTC"] = (101_000, {"BTC": 150.0}), 130.0  # same size, price up 30%
    assert scout.poll(t + 3600) == []
    hl.accounts[w] = (101_500, {"BTC": 300.0})
    assert len(scout.poll(t + 3660)) == 1  # a real add
    hl.accounts[w] = (102_000, {"BTC": 600.0})
    assert scout.poll(t + 3720) == []  # scaling into the same trade: still one signal
    hl.accounts[w] = (102_000, {})
    scout.poll(t + 3780)
    hl.accounts[w] = (102_600, {"BTC": 300.0})
    assert len(scout.poll(t + 3840)) == 1  # closed and re-opened: a new trade


def test_audit_copy_scout_keeps_polling_when_the_leaderboard_is_down(tmp_path, monkeypatch):
    scout, hl, w = _scout(tmp_path)
    hl.accounts[w] = (100_000, {"BTC": 200.0})
    calls = {"n": 0}
    real_poll = scout.poll

    def poll(*a, **k):
        calls["n"] += 1
        if calls["n"] == 2:
            scout.stop.set()
        return real_poll(*a, **k)

    logs = []
    scout.log = logs.append
    monkeypatch.setattr(scout, "poll", poll)
    scout.run()  # wallets first, then the leaderboard download raises, and the wallets are still read
    assert calls["n"] == 2 and scout.size(w, "BTC", 1) == 200.0
    assert any("refresh failed" in m for m in logs) and scout.leaders


def types_ns(**kw):
    import types

    return types.SimpleNamespace(**kw)


def test_copy_leg_follows_the_wallet_exits_on_a_cut_and_stays_out(stack):
    from hyperbot import auto

    s, data, broker, ex = stack
    runner = auto.PortfolioRunner(s, ex)
    leg = {"coin": "BTC", "interval": "1h", "strategy": "copy_long", "params": {"wallet": "0x" + "a" * 40}, "weight": 0.5, "stop_loss_pct": 5.0}
    size = {"v": None}
    runner.copy = types_ns(size=lambda wallet, coin, side: size["v"])
    assert runner._signal(leg) is None  # nothing known yet: the coin is held as it is
    size["v"] = 10.0
    assert runner._signal(leg) == 1.0
    size["v"] = 20.0
    assert runner._signal(leg) == 1.0
    size["v"] = 7.0  # still 35% of its largest size
    assert runner._signal(leg) == 1.0
    size["v"] = 0.001  # cut to dust: we are out
    assert runner._signal(leg) == 0.0
    size["v"] = 20.0  # the wallet re-opens later: we do not follow it back in by ourselves
    assert runner._signal(leg) == 0.0


def test_copy_leg_keeps_its_signal_through_a_short_outage_then_exits(stack, monkeypatch):
    from hyperbot import auto

    s, data, broker, ex = stack
    runner = auto.PortfolioRunner(s, ex)
    leg = {"coin": "BTC", "interval": "1h", "strategy": "copy_short", "params": {"wallet": "0x" + "a" * 40}, "weight": 0.5, "stop_loss_pct": 5.0}
    size = {"v": 10.0}
    runner.copy = types_ns(size=lambda wallet, coin, side: size["v"])
    clock = {"t": 1_000_000.0}
    monkeypatch.setattr(auto.time, "time", lambda: clock["t"])
    assert runner._signal(leg) == -1.0
    size["v"] = None
    clock["t"] += 600
    assert runner._signal(leg) == -1.0  # stale for 10 minutes: the last signal, so stops and trail keep running
    clock["t"] += 1300
    assert runner._signal(leg) == 0.0  # blind for over 30 minutes: out


def test_copy_leg_needs_a_hex_wallet(stack):
    from hyperbot import auto

    s, data, broker, ex = stack
    base = {"coin": "BTC", "interval": "1h", "strategy": "copy_short", "weight": 0.2, "stop_loss_pct": 3}
    pb, warnings = auto.make_playbook(s, None, [base])
    assert not pb["allocations"] and "copy_wallet" in warnings[-1]
    pb, _ = auto.make_playbook(s, None, [{**base, "copy_wallet": "0x" + "z" * 40}])
    assert not pb["allocations"]
    pb, _ = auto.make_playbook(s, None, [{**base, "copy_wallet": "0x" + "B" * 40}])
    assert pb["allocations"][0]["params"] == {"wallet": "0x" + "b" * 40}


def test_copy_legs_are_refused_without_the_scout(stack, monkeypatch):
    from hyperbot import auto

    s, data, broker, ex = stack
    monkeypatch.setattr(auto, "load_scorecard", lambda s_: None)
    runner = auto.PortfolioRunner(s, ex)
    agent = auto.PortfolioAgent(s, ex, data, client=object(), runner=runner)
    leg = {"coin": "BTC", "interval": "1h", "strategy": "copy_long", "weight": 0.2, "stop_loss_pct": 3, "copy_wallet": "0x" + "a" * 40}
    res = agent.tool_set_playbook({"allocations": [leg], "risk_scale": 1.0, "rationale": "copy"})
    assert not res["playbook"]["allocations"] and "scout is not running" in res["warnings"][-1]


def test_a_finished_copy_leg_is_not_re_armed_by_an_unrelated_rewrite(stack, monkeypatch):
    from hyperbot import auto

    s, data, broker, ex = stack
    monkeypatch.setattr(auto, "load_scorecard", lambda s_: None)
    runner = auto.PortfolioRunner(s, ex)
    runner.copy = types_ns(size=lambda wallet, coin, side: 0.0)
    agent = auto.PortfolioAgent(s, ex, data, client=object(), runner=runner)
    wallet = "0x" + "a" * 40
    leg = {"coin": "BTC", "interval": "1h", "strategy": "copy_long", "weight": 0.2, "stop_loss_pct": 3, "copy_wallet": wallet}
    runner.state["copy_legs"] = {f"{wallet}|BTC|1": {"done": "the wallet closed", "peak": 10.0}}
    agent.tool_set_playbook({"allocations": [leg], "risk_scale": 1.0, "rationale": "other change"})
    assert runner.state["copy_legs"][f"{wallet}|BTC|1"]["done"]  # still finished
    agent.tool_set_playbook({"allocations": [], "risk_scale": 1.0, "rationale": "drop it"})
    assert f"{wallet}|BTC|1" not in runner.state["copy_legs"]  # dropped: forgotten, may be written again


def test_copy_score_only_keeps_the_ledger_but_never_wakes_or_trades(tmp_path, stack):
    from hyperbot import auto
    from hyperbot.copytrade import ledger_line

    scout, hl, w = _scout(tmp_path)
    scout.s.copy_score_only = True
    t = 1_000_000.0
    hl.accounts[w] = (100_000, {})
    scout.poll(t)
    hl.accounts[w] = (101_500, {"BTC": 200.0})  # a hot wallet opens a real position: a signal
    new = scout.poll(t + 3660)
    assert len(new) == 1 and scout.signals and scout.take_pending() == []  # in the ledger, not handed to anyone
    hl.mids["BTC"] = 101.0
    scout.poll(t + 3660 + 900)
    assert "1 signal(s)" in ledger_line(scout.ledger()) and "15m: +0.900% avg net over 1, 100% won" in ledger_line(scout.ledger())

    s, data, broker, ex = stack
    s.copy_score_only = True
    leg = {"coin": "BTC", "interval": "1h", "strategy": "copy_long", "weight": 0.2, "stop_loss_pct": 3, "copy_wallet": "0x" + "b" * 40}
    pb, warnings = auto.make_playbook(s, None, [leg])
    assert not pb["allocations"] and "score-only" in warnings[-1]
    runner = auto.PortfolioRunner(s, ex)
    runner.copy = types_ns(size=lambda wallet, coin, side: 5.0)  # the wallet holds the side
    a = {"coin": "BTC", "interval": "1h", "strategy": "copy_long", "params": {"wallet": "0x" + "b" * 40}, "weight": 0.2, "stop_loss_pct": 3}
    assert runner._copy_signal(a) == 0.0  # an old playbook's copy leg never holds a position either

    wt, journal = _watcher(tmp_path, {}, copy_score_only=True, copy_roster_every_min=30)
    wt.pilot.runner.copy = types_ns(take_pending=lambda: [{"id": "x"}], roster=lambda limit=8: [])
    assert wt.copy_events(1_000_000.0) == []


def test_watcher_wakes_the_manager_on_a_copy_signal_within_a_daily_cap(tmp_path):
    w, journal = _watcher(tmp_path, {}, copy_max_reviews_per_day=1, copy_roster_every_min=0)
    sig = {"id": "x", "wallet": "0x" + "a" * 40, "coin": "BTC", "side": "long", "px": 100.0, "their_usd": 20000, "their_leverage": 2.0,
           "action": "opened", "burst_pct": {"60m": 1.2}, "other_leaders_on_this_side": 2,
           "track": {"account_usd": 100000, "roi_day": 0.02, "roi_week": 0.05, "roi_month": 0.2}}
    queue = [dict(sig), dict(sig, id="y", coin="ETH")]
    w.pilot.runner.copy = types_ns(take_pending=lambda: [queue.pop(0) for _ in range(len(queue))], roster=lambda limit=8: [])
    evs = w.copy_events(1_000_000.0)
    assert len(evs) == 1 and evs[0]["kind"] == "copy_signal" and "2 other watched winner(s)" in evs[0]["what"]
    queue.append(dict(sig, id="z"))
    assert w.copy_events(1_000_100.0) == []  # the daily cap is spent


def test_audit2_copy_leg_never_enters_when_the_wallet_is_flat_or_on_the_other_side(stack):
    from hyperbot import auto

    s, data, broker, ex = stack
    runner = auto.PortfolioRunner(s, ex)
    leg = {"coin": "BTC", "interval": "1h", "strategy": "copy_long", "params": {"wallet": "0x" + "a" * 40}, "weight": 0.5, "stop_loss_pct": 5.0}
    runner.copy = types_ns(size=lambda wallet, coin, side: 0.0)  # flat, or short (size() is 0 for the other side)
    assert runner._signal(leg) == 0.0
    assert runner._signal(leg) == 0.0
    sizes = iter([10.0, 0.0, 10.0])
    runner.copy = types_ns(size=lambda wallet, coin, side: next(sizes))
    assert runner._signal(leg) == 1.0  # the wallet opens: in
    assert runner._signal(leg) == 0.0  # it flips or closes: out
    assert runner._signal(leg) == 0.0  # and we stay out


def test_audit2_a_long_restart_does_not_end_a_copy_that_is_still_valid(stack, monkeypatch):
    from hyperbot import auto

    s, data, broker, ex = stack
    runner = auto.PortfolioRunner(s, ex)
    leg = {"coin": "BTC", "interval": "1h", "strategy": "copy_long", "params": {"wallet": "0x" + "a" * 40}, "weight": 0.5, "stop_loss_pct": 5.0}
    clock = {"t": 1_000_000.0}
    monkeypatch.setattr(auto.time, "time", lambda: clock["t"])
    runner.copy = types_ns(size=lambda wallet, coin, side: 10.0, started_at=clock["t"])
    assert runner._signal(leg) == 1.0
    clock["t"] += 3 * 3600  # down for 3 hours; the new scout has not read the wallet yet
    runner.copy = types_ns(size=lambda wallet, coin, side: None, started_at=clock["t"])
    assert runner._signal(leg) == 1.0  # holds on its last signal: blindness counts from the restart
    runner.copy = types_ns(size=lambda wallet, coin, side: 10.0, started_at=clock["t"])
    assert runner._signal(leg) == 1.0


def test_audit2_a_preview_does_not_change_copy_legs(stack):
    from hyperbot import auto

    s, data, broker, ex = stack
    runner = auto.PortfolioRunner(s, ex)
    leg = {"coin": "BTC", "interval": "1h", "strategy": "copy_long", "params": {"wallet": "0x" + "a" * 40}, "weight": 0.5, "stop_loss_pct": 5.0}
    runner.copy = types_ns(size=lambda wallet, coin, side: 10.0)
    runner.targets({"allocations": [leg]}, commit=False, positions={})
    assert not runner.state.get("copy_legs")
    runner.targets({"allocations": [leg]}, positions={})
    assert runner.state["copy_legs"]["0x" + "a" * 40 + "|BTC|1"]["peak"] == 10.0


def test_copy_also_watches_day_traders_winning_big_today(tmp_path):
    from hyperbot.copytrade import pick_leaders

    s = Settings(state_dir=tmp_path, data_dir=tmp_path)
    a = _addr
    rows = [
        _lb_row(a(1), 200_000, 0.08, -0.20, -0.10, -0.3, -20_000, 2_000_000, day_pnl=16_000, day_vlm=600_000),  # a big day, bad month
        _lb_row(a(2), 200_000, 0.08, -0.20, -0.10, -0.3, -20_000, 2_000_000, day_pnl=16_000, day_vlm=50_000),  # "won" without trading today
        _lb_row(a(3), 5_000_000, 0.03, 0.01, 0.02, 0.05, 100_000, 5_000_000_000, day_pnl=150_000, day_vlm=9e9),  # market maker
        _lb_row(a(4), 200_000, 0.005, 0.05, 0.2, 1.0, 40_000, 2_000_000, day_pnl=1_000, day_vlm=300_000),  # consistent
    ]
    got = {x["wallet"]: x["pool"] for x in pick_leaders(rows, s)}
    assert got == {a(1): "hot_today", a(4): "consistent"}


def test_copy_roster_shows_what_winners_hold_now(tmp_path):
    scout, hl, w = _scout(tmp_path)
    w2 = "0x" + "b" * 40
    scout.leaders.append({**scout.leaders[0], "wallet": w2, "pnl_day_usd": 50_000})
    hl.accounts[w] = (100_000, {"BTC": -300.0})
    hl.accounts[w2] = (100_000, {"BTC": -200.0, "ETH": 50.0})
    scout.poll(1_000_000.0)
    r = scout.roster()
    assert r[0]["coin"] == "BTC" and r[0]["side"] == "short" and r[0]["holders"] == 2 and r[0]["best_wallet_to_follow"] == w2
    assert all(g["coin"] != "ETH" for g in r)  # ETH is 0.5% of that account: a token position, not a view


def test_watcher_asks_for_a_copy_trade_when_none_is_on_and_backs_off(tmp_path, monkeypatch):
    from hyperbot import auto

    w, journal = _watcher(tmp_path, {})
    monkeypatch.setattr(auto, "load_playbook", lambda s_: {"allocations": []})
    roster = [{"coin": "BTC", "side": "short", "holders": 3, "their_total_usd": 900_000, "best_wallet_to_follow": "0x" + "b" * 40}]
    w.pilot.runner.copy = types_ns(take_pending=lambda: [], roster=lambda limit=8: roster)
    t = 1_000_000.0
    evs = w.copy_events(t)
    assert evs and evs[0]["kind"] == "copy_roster" and "No copy trade is on" in evs[0]["what"] and evs[0]["at_stake_usd"] < 1
    assert w.copy_events(t + 120) == []  # not again for 30 minutes
    assert w.copy_events(t + 1860)  # 31 minutes: asked again (the manager found nothing the first time)
    assert w.copy_events(t + 1860 + 1900) == []  # now it waits an hour
    assert w.copy_events(t + 1860 + 3700)
    # a copy leg that is written but flat does not count as live; one that is in does
    wallet = "0x" + "b" * 40
    leg = {"coin": "BTC", "interval": "1h", "strategy": "copy_short", "params": {"wallet": wallet}}
    monkeypatch.setattr(auto, "load_playbook", lambda s_: {"allocations": [leg]})
    w.pilot.runner.state["copy_legs"] = {f"{wallet}|BTC|-1": {"last": 0.0}}
    assert w.copy_events(t + 20_000)
    w.pilot.runner.state["copy_legs"] = {f"{wallet}|BTC|-1": {"last": -1.0}}
    assert w.copy_events(t + 40_000) == []
    assert w.copy_roster_wait == 30.0  # a copy is on: the back-off resets


def test_audit3_a_copy_leg_that_never_got_in_is_retired(stack, monkeypatch):
    from hyperbot import auto

    s, data, broker, ex = stack
    runner = auto.PortfolioRunner(s, ex)
    leg = {"coin": "BTC", "interval": "1h", "strategy": "copy_long", "params": {"wallet": "0x" + "a" * 40}, "weight": 0.5, "stop_loss_pct": 5.0}
    size = {"v": 0.0}
    runner.copy = types_ns(size=lambda wallet, coin, side: size["v"])
    clock = {"t": 1_000_000.0}
    monkeypatch.setattr(auto.time, "time", lambda: clock["t"])
    assert runner._signal(leg) == 0.0
    clock["t"] += 1900
    assert runner._signal(leg) == 0.0
    size["v"] = 10.0  # the wallet opens hours later: we do not go in unreviewed
    clock["t"] += 7200
    assert runner._signal(leg) == 0.0


def test_audit3_copy_skips_wallets_levered_past_the_limit(tmp_path):
    scout, hl, w = _scout(tmp_path)
    t = 1_000_000.0
    hl.accounts[w] = (100_000, {})
    scout.poll(t)
    hl.accounts[w] = (101_000, {"BTC": 12_000.0})  # $1.2M on a $101k account: 12x
    assert scout.poll(t + 3600) == []
    assert scout.roster() == []


def test_audit3_a_stop_out_is_not_lost_when_a_watcher_review_runs(stack, monkeypatch):
    from hyperbot import auto

    s, data, broker, ex = stack
    pilot = auto.AutoPilot(s, ex, use_llm=False, log=lambda m: None)
    seen = []
    monkeypatch.setattr(pilot, "manage", lambda card, fresh, event=None, ask=None: seen.append(event))
    monkeypatch.setattr(auto, "load_scorecard", lambda s_: {"generated": auto.utc_now().isoformat(), "rows": []})
    monkeypatch.setattr(pilot.runner, "step", lambda pb: (setattr(pilot.runner, "review_requested", "the BTC long was closed on the exchange by its stop-loss") or []))
    pilot.runner.watcher_event = "No copy trade is on"
    pilot.last_review = time.time()
    try:
        pilot.tick()
    except Exception:
        pass
    assert any(e and "stop-loss" in e and "No copy trade is on" in e for e in seen)


def test_claude_first_and_deepseek_when_claude_fails(stack, monkeypatch):
    from dataclasses import replace

    from hyperbot import agent as agent_mod
    from hyperbot.agent import AgentError, TradingAgent

    s, data, broker, ex = stack
    monkeypatch.setattr(agent_mod, "PROVIDER_DOWN", {})
    deepseek = ScriptedClient([{"text": "DeepSeek report."}])
    a = TradingAgent(s, ex, data, client=deepseek)
    a.providers = [("claude", "anthropic", object(), "claude-opus-5-5"), ("deepseek", "openai", deepseek, "deepseek-v4-pro")]

    def claude_ok(provider, intro, actions, usage):
        usage.update(prompt_tokens=1000, completion_tokens=500, calls=1)
        return "Claude report.", "stop"

    monkeypatch.setattr(a, "_loop_claude", claude_ok)
    out = a.run_cycle()
    assert out["provider"] == "claude" and out["report"] == "Claude report." and out["cost_usd"] == 0.0  # Claude is free to the owner
    assert agent_mod.LAST_PROVIDER["name"] == "claude" and not agent_mod.review_is_paid(replace(s, anthropic_api_key="x"))

    def claude_broke(provider, intro, actions, usage):
        raise AgentError("rate limited (or out of credit) at Claude: credit balance too low")

    monkeypatch.setattr(a, "_loop_claude", claude_broke)
    out = a.run_cycle()
    assert out["provider"] == "deepseek" and out["report"] == "DeepSeek report." and out["cost_usd"] > 0
    assert agent_mod.PROVIDER_DOWN["claude"] > time.time() + 5 * 3600  # out of credit: not retried for 6 hours
    calls = {"n": 0}

    def counting(provider, intro, actions, usage):
        calls["n"] += 1
        return "x", "stop"

    monkeypatch.setattr(a, "_loop_claude", counting)
    deepseek.turns.append({"text": "DeepSeek again."})
    assert a.run_cycle()["provider"] == "deepseek" and calls["n"] == 0  # skipped while it is down
    assert agent_mod.review_is_paid(replace(s, anthropic_api_key="x"))


def test_every_provider_failing_is_an_error(stack, monkeypatch):
    from hyperbot import agent as agent_mod
    from hyperbot.agent import AgentError, TradingAgent

    s, data, broker, ex = stack
    monkeypatch.setattr(agent_mod, "PROVIDER_DOWN", {})
    a = TradingAgent(s, ex, data, client=ScriptedClient([]))
    a.providers = [("claude", "anthropic", object(), "m")]
    monkeypatch.setattr(a, "_loop_claude", lambda *x: (_ for _ in ()).throw(AgentError("down")))
    with pytest.raises(AgentError):
        a.run_cycle()


def test_earned_risk_widens_limits_only_while_the_book_is_in_profit(stack, monkeypatch):
    from hyperbot import auto

    s, data, broker, ex = stack
    runner = auto.PortfolioRunner(s, ex)
    acct = lambda pnl, eq=10_000.0: AccountState(eq, eq, 0.0, {"BTC": Position("BTC", 1.0, 100.0, 100.0, unrealized_pnl=pnl)})
    monkeypatch.setattr(ex.risk, "status", lambda eq: {"drawdown_pct": 10.0})
    runner._update_risk_boost(acct(20.0))  # +0.2%: not yet
    assert not runner.state["risk_boost"]["on"]
    runner._update_risk_boost(acct(60.0))  # +0.6%: on
    assert runner.state["risk_boost"]["on"]
    runner._update_risk_boost(acct(10.0))  # +0.1%: stays on (no flapping)
    assert runner.state["risk_boost"]["on"]
    runner._update_risk_boost(acct(-5.0))  # the open book is losing: off
    assert not runner.state["risk_boost"]["on"]
    monkeypatch.setattr(ex.risk, "status", lambda eq: {"drawdown_pct": 25.0})
    runner._update_risk_boost(acct(500.0))  # deep in drawdown: never
    assert not runner.state["risk_boost"]["on"]


def test_earned_risk_uses_the_wider_limits_in_the_overlay(stack, monkeypatch):
    import numpy as np
    import pandas as pd

    from hyperbot import auto

    s, data, broker, ex = stack
    s.net_beta_cap, s.vol_target_pct, s.vol_target_min_pct, s.vol_target_max_pct, s.vol_scale_max = 1.0, 50.0, 50.0, 50.0, 5.0
    s.vol_scale_min = 0.0001  # let the scale follow the target freely in this test
    runner = auto.PortfolioRunner(s, ex)
    cov = pd.DataFrame([[1.0]], index=["BTC"], columns=["BTC"])  # 100% annual vol
    monkeypatch.setattr(runner, "_risk_inputs", lambda coins: (cov, pd.Series({"BTC": 1.0})))
    out = lambda: {"BTC": {"fraction": 3.0, "parts": []}}
    normal = runner._overlay(out(), commit=False)["BTC"]["fraction"]
    runner.state["risk_boost"] = {"on": True}
    boosted = runner._overlay(out(), commit=False)["BTC"]["fraction"]
    assert normal <= 1.0 + 1e-9  # inside the normal 1.0 beta cap
    assert boosted == pytest.approx(min(3 * normal, 2.0), rel=0.02)  # 150% vs 50% target: 3x, up to the 2.0 cap
    assert boosted > 2 * normal


def test_a_trim_that_rounds_below_the_exchange_minimum_is_rounded_up_not_rejected():
    """ZEC's size step is 0.01 (about $8): an $11.70 trim used to round to $8, fail the $10 minimum and retry every minute."""
    import types

    from hyperbot.exchange import HyperliquidBroker

    b = HyperliquidBroker.__new__(HyperliquidBroker)
    b.s = types.SimpleNamespace(live_slippage=0.01, taker_fee=0.00045)
    b._sz_decimals = {"ZEC": 2}
    b.mids = lambda: {"ZEC": 800.0}
    b.account = lambda: types.SimpleNamespace(positions={"ZEC": types.SimpleNamespace(size=-0.05)})
    sent = []
    ok = {"status": "ok", "response": {"data": {"statuses": [{"filled": {"totalSz": "0.02", "avgPx": "800"}}]}}}
    b.exchange = types.SimpleNamespace(market_close=lambda coin, sz=None, slippage=0: (sent.append(sz), ok)[1],
                                       market_open=lambda coin, is_buy, sz, px, slip: (sent.append(sz), ok)[1])
    b.market("ZEC", 0.0146, reduce_only=True)  # $11.70 of a $40 short
    assert sent[-1] == 0.02  # rounded up to the step that clears $10, not down to 0.01
    b.account = lambda: types.SimpleNamespace(positions={"ZEC": types.SimpleNamespace(size=-0.012)})
    b.market("ZEC", 0.0115, reduce_only=True)
    assert sent[-1] == 0.01  # never past the whole position


def test_bank_and_stop_closes_everything_once_and_parks_until_the_owner_resumes(stack, monkeypatch):
    from hyperbot import auto

    s, data, broker, ex = stack
    monkeypatch.setattr(auto, "load_history", lambda *a, **k: make_df(n=50))
    monkeypatch.setattr(auto, "get_strategy", lambda name, **p: Fixed(-1.0))
    pilot = auto.AutoPilot(s, ex, use_llm=False, log=lambda m: None)
    ex.set_target("BTC", -2000.0, stop_loss_pct=5.0, source="test")
    pnl = {"v": 50.0}
    monkeypatch.setattr(ex, "pnl_report", lambda equity: {"trading_pnl_usd": pnl["v"]})

    s.bank_and_stop_at_pnl_usd = 0.0  # off
    assert pilot._bank_and_stop() is False
    s.bank_and_stop_at_pnl_usd = 140.0
    assert pilot._bank_and_stop() is False and "BTC" in broker.account().positions  # not there yet
    pnl["v"] = 140.5
    assert pilot.tick() == []  # target hit: flat, halted, nothing else runs
    assert not broker.account().positions
    assert ex.risk.state["halted"] and ex.risk.state["halt_reason"].startswith("owner profit target")
    assert pilot.tick() == [] and not broker.account().positions  # stays parked

    ex.risk.resume(broker.account().equity)  # the owner comes back
    assert pilot._bank_and_stop() is False  # the same target does not fire again


def test_sprints_on_smaller_coins_risk_less_and_need_a_bigger_head_start(stack):
    from hyperbot.config import sprint_max_risk, sprint_min_profit

    s, *_ = stack
    assert sprint_max_risk(s, "BTC") == s.sprint_risk_pct == 3.0
    assert sprint_max_risk(s, "SEI") == 1.5
    assert sprint_min_profit(s, "ETH") == 1.0
    assert sprint_min_profit(s, "SEI") == 2.0
    s.sprint_risk_pct = 1.0  # the alt cap never raises a lower owner limit
    assert sprint_max_risk(s, "SEI") == 1.0


def test_a_full_bank_retires_the_playbook_and_the_account_stays_flat(stack, monkeypatch):
    """After a full bank the old playbook is history: the runner must not reopen it, and no fallback writes one."""
    from hyperbot import auto

    s, data, broker, ex = stack
    s.profit_target_pct = 5.0
    s.bank_fraction = 1.0
    monkeypatch.setattr(auto, "load_history", lambda *a, **k: make_df(n=50))
    monkeypatch.setattr(auto, "get_strategy", lambda name, **p: Fixed(1.0))
    pilot = auto.AutoPilot(s, ex, use_llm=False, log=lambda m: None)
    pb = {"allocations": [{"coin": "BTC", "strategy": "x", "interval": "4h", "weight": 0.5}], "risk_scale": 1.0}
    auto._write(Path(s.state_dir) / "playbook.json", pb)
    ex.set_target("BTC", 2000.0, stop_loss_pct=5.0, source="test")
    pilot.runner.state["bank_ref"], pilot.runner.state["bank_day"] = 0.0, auto.utc_now().strftime("%Y-%m-%d")
    assert pilot._bank(10_000.0, 600.0)  # a 6% gain on a 5% target
    assert not broker.account().positions
    assert auto.load_playbook(s) is None  # not active any more
    prev = auto._read(Path(s.state_dir) / "previous_playbook.json")
    assert prev["allocations"] == pb["allocations"] and prev["retired_by"] == "profit-target bank"
    pilot.runner.step(auto.load_playbook(s))
    assert not broker.account().positions  # the engine does not bring the old book back
    pilot.manage({}, True)  # no LLM: the rules fallback must not write a playbook either
    assert auto.load_playbook(s) is None
    # the manager sees the history, labelled as such
    agent = auto.PortfolioAgent(s, ex, data, client=object(), runner=pilot.runner)
    got = agent.tool_get_playbook({})
    assert got["playbook"] is None and got["previous_playbook"]["allocations"] == pb["allocations"]
    # a new playbook lifts the retirement
    agent.tool_set_playbook({"allocations": [], "rationale": "stay flat"})
    assert "bank_retired" not in pilot.runner.state


def test_a_failed_new_playbook_after_a_bank_keeps_the_account_flat(stack, monkeypatch):
    """If writing the replacement playbook fails, the retirement stays: no fallback may bring a book back."""
    from hyperbot import auto

    s, data, broker, ex = stack
    s.profit_target_pct = 5.0
    s.bank_fraction = 1.0
    monkeypatch.setattr(auto, "load_history", lambda *a, **k: make_df(n=50))
    monkeypatch.setattr(auto, "get_strategy", lambda name, **p: Fixed(1.0))
    pilot = auto.AutoPilot(s, ex, use_llm=False, log=lambda m: None)
    auto._write(Path(s.state_dir) / "playbook.json", {"allocations": [{"coin": "BTC", "strategy": "x", "interval": "4h", "weight": 0.5}], "risk_scale": 1.0})
    ex.set_target("BTC", 2000.0, stop_loss_pct=5.0, source="test")
    pilot.runner.state["bank_ref"], pilot.runner.state["bank_day"] = 0.0, auto.utc_now().strftime("%Y-%m-%d")
    assert pilot._bank(10_000.0, 600.0)
    agent = auto.PortfolioAgent(s, ex, data, client=object(), runner=pilot.runner)

    def boom(*a, **k):
        raise RuntimeError("could not write the playbook")

    monkeypatch.setattr(auto, "make_playbook", boom)
    with pytest.raises(RuntimeError):
        agent.tool_set_playbook({"allocations": [], "rationale": "x"})
    assert pilot.runner.state.get("bank_retired") is True
    assert auto._read(pilot.runner.path).get("bank_retired") is True  # and it is what is persisted
    assert auto.load_playbook(s) is None
    pilot.manage({}, True)  # the fallback must not write one
    pilot.runner.step(auto.load_playbook(s))
    assert auto.load_playbook(s) is None and not broker.account().positions


def test_after_a_bank_a_failed_tool_call_is_an_error_and_a_later_review_can_install_a_playbook(stack, monkeypatch):
    from hyperbot import auto

    s, data, broker, ex = stack
    card = _card([{"coin": "BTC", "interval": "4h", "strategy": "tsmom", "oos_sharpe": 1.5}])
    card["generated"] = auto.utc_now().isoformat()
    card["rows"][0]["pbo"] = 0.1
    monkeypatch.setattr(auto, "load_scorecard", lambda s_: card)
    monkeypatch.setattr(auto, "load_history", lambda *a, **k: make_df(n=50))
    monkeypatch.setattr(auto, "get_strategy", lambda name, **p: Fixed(1.0))
    s.max_daily_loss_pct, s.max_drawdown_pct, s.review_move_pct, s.profit_target_pct = 50.0, 80.0, 0.0, 5.0
    s.bank_fraction = 1.0
    pilot = auto.AutoPilot(s, ex, use_llm=False, log=lambda m: None, review_seconds=3600)
    pilot.tick()  # opens the first book
    pilot.runner.state["bank_ref"], pilot.runner.state["bank_day"] = 0.0, auto.utc_now().strftime("%Y-%m-%d")
    assert pilot._bank(10_000.0, 600.0)
    agent = auto.PortfolioAgent(s, ex, data, client=object(), runner=pilot.runner)

    real = auto.make_playbook
    monkeypatch.setattr(auto, "make_playbook", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("disk full")))
    out, is_error = agent.dispatch("set_playbook", {"allocations": [], "rationale": "x"})
    assert is_error and "disk full" in out  # the loop reports a failed tool, not a saved playbook
    assert pilot.runner.state.get("bank_retired") and auto.load_playbook(s) is None
    monkeypatch.setattr(auto, "make_playbook", real)

    reviews = []
    monkeypatch.setattr(pilot, "manage", lambda c, fresh, event="", **k: reviews.append(event))
    pilot.last_review = time.time()
    pilot.tick()
    assert not reviews and not broker.account().positions  # no review storm while retired, and still flat
    pilot.last_review = time.time() - 2 * 3600  # the scheduled review comes due
    pilot.tick()
    assert reviews  # it runs again
    out, is_error = agent.dispatch("set_playbook", {"allocations": [{"coin": "BTC", "strategy": "tsmom", "interval": "4h", "weight": 0.5}], "rationale": "fresh"})
    assert not is_error and auto.load_playbook(s) is not None and not pilot.runner.state.get("bank_retired")
    res = pilot.runner.step(auto.load_playbook(s))
    assert "BTC" in broker.account().positions, (res, auto.load_playbook(s), pilot.runner.state)  # only now does it trade


def test_retry_note_separates_live_actions_from_failed_calls():
    from hyperbot.agent import retry_note

    acts = [{"tool": "close_position", "input": {"coin": "BTC"}, "result": {"status": "executed"}},
            {"tool": "set_playbook", "input": {"allocations": []}, "result": {"error": "RuntimeError: disk full"}}]
    note = retry_note("deepseek: timeout", acts)
    assert "now live: close_position" in note and "set_playbook" not in note.split("FAILED")[0]
    assert "FAILED and changed nothing: set_playbook" in note and "disk full" in note
    assert "now live: nothing" in retry_note("x", [acts[1]])



def test_watcher_queues_typed_timestamped_events_without_losing_risk_events(tmp_path):
    w, _ = _watcher(tmp_path, {})
    w._post_event("No copy trade is on", event_type="copy_roster")
    w._post_event("the sprint was cut", event_type="sprint_cut")
    queued = w.pilot.runner.watcher_event
    assert [e["type"] for e in queued] == ["copy_roster", "sprint_cut"]
    assert all(e["created_at"] > 0 for e in queued)
    assert [e["message"] for e in queued] == ["No copy trade is on", "the sprint was cut"]


def test_copy_roster_revalidation_requires_playbook_signal_and_live_exchange_position(stack, monkeypatch):
    from hyperbot import auto

    s, data, broker, ex = stack
    pilot = auto.AutoPilot(s, ex, use_llm=False, log=lambda m: None)
    wallet = "0x" + "a" * 40
    allocation = {"coin": "BTC", "strategy": "copy_short", "params": {"wallet": wallet}}
    monkeypatch.setattr(auto, "load_playbook", lambda settings: {"allocations": [allocation]})
    pilot.runner.state["copy_legs"] = {f"{wallet}|BTC|-1": {"last": -1.0}}
    monkeypatch.setattr(pilot.executor, "account", lambda: AccountState(
        1000.0, 1000.0, 0.0, {"BTC": Position("BTC", -0.01, 100000.0, 100000.0)}
    ))
    live, reason = pilot._copy_roster_position_live()
    assert live and "copy_short" in reason

    monkeypatch.setattr(pilot.executor, "account", lambda: AccountState(
        1000.0, 1000.0, 0.0, {"BTC": Position("BTC", 0.01, 100000.0, 100000.0)}
    ))
    live, _ = pilot._copy_roster_position_live()
    assert not live


def test_tick_discards_only_stale_copy_roster_and_still_reviews_risk_event(stack, monkeypatch):
    from hyperbot import auto

    s, data, broker, ex = stack
    pilot = auto.AutoPilot(s, ex, use_llm=False, log=lambda m: None)
    seen, logs = [], []
    pilot.log = logs.append
    monkeypatch.setattr(pilot, "manage", lambda card, fresh, event=None, ask=None: seen.append(event))
    monkeypatch.setattr(pilot, "_copy_roster_position_live", lambda: (True, "BTC copy_short is live"))
    monkeypatch.setattr(auto, "load_scorecard", lambda settings: {"generated": auto.utc_now().isoformat(), "rows": []})
    monkeypatch.setattr(auto, "load_playbook", lambda settings: {"allocations": []})
    monkeypatch.setattr(pilot.runner, "step", lambda playbook: [])
    pilot.last_review = time.time()
    pilot.runner.watcher_event = [
        {"type": "copy_roster", "created_at": time.time() - 5, "message": "No copy trade is on"},
        {"type": "sprint_cut", "created_at": time.time() - 4, "message": "the BTC sprint was cut"},
    ]
    pilot.tick()
    assert len(seen) == 1
    assert "the BTC sprint was cut" in seen[0]
    assert "No copy trade is on" not in seen[0]
    assert any("outcome=discarded_stale" in line for line in logs)
    assert any("outcome=reviewed" in line for line in logs)


def test_tick_skips_second_review_when_only_copy_roster_event_is_stale(stack, monkeypatch):
    from hyperbot import auto

    s, data, broker, ex = stack
    pilot = auto.AutoPilot(s, ex, use_llm=False, log=lambda m: None)
    seen, logs = [], []
    pilot.log = logs.append
    monkeypatch.setattr(pilot, "manage", lambda card, fresh, event=None, ask=None: seen.append(event))
    monkeypatch.setattr(pilot, "_copy_roster_position_live", lambda: (True, "BTC copy_short is live"))
    monkeypatch.setattr(auto, "load_scorecard", lambda settings: {"generated": auto.utc_now().isoformat(), "rows": []})
    monkeypatch.setattr(auto, "load_playbook", lambda settings: {"allocations": []})
    monkeypatch.setattr(pilot.runner, "step", lambda playbook: [])
    pilot.last_review = time.time()
    pilot.runner.watcher_event = [
        {"type": "copy_roster", "created_at": time.time() - 5, "message": "No copy trade is on"}
    ]
    pilot.tick()
    assert seen == []
    assert any("outcome=discarded_stale" in line for line in logs)


def test_tick_log_shows_trading_pnl_and_ai_cost_only_when_there_is_one():
    from hyperbot.cli import pnl_line

    no_ai = {"trading_pnl_usd": 3.04, "ai_cost_usd": 0.0, "net_pnl_usd": 3.04}
    assert pnl_line(82.09, no_ai) == "equity $82.09, trading PnL $+3.04"
    with_ai = {"trading_pnl_usd": 5.0, "ai_cost_usd": 1.96, "net_pnl_usd": 3.04}
    assert pnl_line(82.09, with_ai) == "equity $82.09, trading PnL $+5.00, AI cost $1.96, net $+3.04"
