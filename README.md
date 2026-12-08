# hyperbot

A command-line trading bot for Hyperliquid perpetuals:

- **Backtesting** with fees, slippage, funding, leverage, stops and liquidation, plus parameter search and walk-forward testing.
- **Twenty-two strategies** (trend, momentum, breakout, mean reversion, funding carry, regime switching, ensemble, volatility-targeted forecast blends, a half-life-gated reversion rule, a self-checking trend rule, and eight rules taken from published research write-ups). Seventeen are researched and traded by the autopilot; five lost in testing and are kept for manual backtests only.
- **An LLM agent** (DeepSeek by default) that reads quant signals, recent strategy performance and market sentiment, then manages positions.
- **A risk engine in plain code** that every order passes through. The agent cannot exceed it.
- **Three modes**: `paper` (simulated fills at real prices, the default), `testnet`, `mainnet`.

Nothing here is a proven money-maker. The built-in strategies are standard textbook rules, and on recent data most of them lose after costs. Treat the bot as a framework for testing your own ideas, and expect to lose money you put behind an untested one.

## Install

Linux, macOS or Git Bash on Windows, Python 3.10+:

```bash
python -m venv .venv
source .venv/bin/activate        # Git Bash on Windows: source .venv/Scripts/activate
pip install -e ".[dev]"
cp .env.example .env
hyperbot doctor
```

## Research commands (no keys needed)

```bash
hyperbot strategies                                   # list strategies and parameters
hyperbot compare BTC -i 1h -d 180                     # rank every strategy on the same data
hyperbot backtest ETH -s donchian_breakout -i 4h -d 365 --stop-loss 5
hyperbot backtest BTC -s ema_cross -p fast=10 -p slow=50 --leverage 2
hyperbot optimize BTC -s ema_cross -i 1h              # grid search (fitted to the past)
hyperbot walkforward BTC -s ema_cross -i 1h           # honest out-of-sample check
hyperbot signals SOL -i 4h                            # indicators + every strategy's current call
hyperbot sentiment                                    # Fear & Greed, headlines, funding, open interest
```

`backtest` writes an HTML report and a trades CSV to `reports/`.

Hyperliquid only serves about 5000 candles per interval (about 7 months of 1h bars). For longer tests use `--interval 4h`, `--source binance`, or `--csv yourfile.csv` (columns: time, open, high, low, close; volume and funding optional). Downloaded candles are cached in `data/` and extended on each run.

## Which keys you need

| What you want | Needed in `.env` |
|---|---|
| Backtests, research, paper trading | Nothing |
| The AI choosing strategies | `DEEPSEEK_API_KEY` |
| Trading on Hyperliquid testnet | `HL_MODE=testnet`, `HL_PRIVATE_KEY`, `HL_ACCOUNT_ADDRESS` |
| Trading real money | `HL_MODE=mainnet`, `HL_PRIVATE_KEY`, `HL_ACCOUNT_ADDRESS`, `HL_CONFIRM_MAINNET=yes` |

Hyperliquid has no API key or secret like a centralised exchange. Orders are signed with a wallet private key. Create an API wallet at app.hyperliquid.xyz (More → API) and use its key: it can trade for your account but cannot withdraw. `HL_ACCOUNT_ADDRESS` is your main wallet's public address (0x...), which is where the funds are.

Everything else in `.env.example` (risk limits, costs, coins) has a working default.

## Trading

Paper mode works out of the box:

```bash
hyperbot trade BTC 2000 --stop-loss 2.5 --take-profit 5   # long $2000 (negative = short, 0 = flat)
hyperbot status
hyperbot run BTC -s donchian_breakout -i 4h               # rule-based strategy loop, no LLM
hyperbot close --all
hyperbot kill          # emergency stop: flatten and block new positions
hyperbot resume
hyperbot journal       # recent decisions and trades
hyperbot paper-reset
```

### Autopilot (fully automatic)

```bash
hyperbot setup      # asks for your keys once and writes .env
hyperbot auto       # research, pick strategies, trade, repeat
```

`auto` runs three jobs on a loop:

1. **Research** (every 24h): backtests and walk-forward tests every strategy on every coin and timeframe, and saves a scorecard. `hyperbot research` shows it.
2. **Choose** (every 4h, and after each research run): the LLM reads the scorecard, the market and sentiment, and writes the playbook: which strategies run, on which coins, at what weight. `hyperbot playbook` shows it. With `--no-llm`, or if the LLM is unreachable and no playbook exists yet, a fixed rule picks the strategies that held up best out-of-sample.
3. **Trade** (every 5 minutes): recomputes the playbook's signals and moves positions to match, through the risk engine. A stopped-out position is not re-entered until the strategies change side.

Options: `--tick 5m`, `--review-every 4h`, `--research-every 24h`, `--no-llm`, `--once`, `--dry-run`.

### Simulation

See how the automation would do with a given amount before risking any:

```bash
hyperbot simulate --amount 5000          # autopilot on pretend money, live prices, runs until stopped
hyperbot simulate --report               # how it has done so far, with a cost breakdown
hyperbot simulate --amount 50000 --name big   # a second simulation alongside the first
hyperbot replay --amount 10000 --days 150     # replay the rule-based autopilot over past months
```

`simulate` prices each fill in three layers, so your own trading affects your results:

1. **The real order book** is walked for the order's size, so you pay the spread and eat into depth.
2. **Market reaction**: a square-root impact estimate (daily volatility × √(order size ÷ daily volume)) is added for liquidity that moves away from an order.
3. **Your own pressure**: each trade leaves an impact that decays (30-minute half-life by default), making follow-up orders in the same direction more expensive.

Funding is charged at the live rate. `HL_SIM_IMPACT` scales the impact estimate (0 off, 2 pessimistic).

What a simulation cannot do is change the real price path: other traders never see these orders, so longer-term reactions such as copying, fading or stop-hunting are not modelled. For a few thousand dollars in BTC, ETH or SOL the modelled impact is a fraction of a basis point; it becomes material with large size or thin coins.

`replay` re-chooses strategies every 14 days using only earlier data, then trades them until the next re-pick. The LLM is left out of replays because a language model may already know what happened in the period.

### The discretionary agent

A second way to use the LLM: instead of choosing strategies, it sets positions directly each cycle.


Set `DEEPSEEK_API_KEY` in `.env`, then:

```bash
hyperbot agent --once --dry-run     # one cycle, decides but places no orders
hyperbot agent --once               # one cycle on the paper account
hyperbot agent --every 1h           # keep running
```

Each cycle the model calls tools to read the account, market overview, quant signals on several timeframes, a ranking of which strategies have recently worked, and sentiment. It then sets target positions with stops and writes a report to `state/journal.jsonl`, which is its memory for the next cycle.

Any OpenAI-compatible API works: change `HL_LLM_BASE_URL`, `HL_AGENT_MODEL` and `HL_LLM_API_KEY`.

### Going live

1. On app.hyperliquid.xyz create an **API wallet** (More → API). Its key can trade but cannot withdraw. Do not use your main wallet's key.
2. In `.env` set `HL_PRIVATE_KEY` to the API wallet key and `HL_ACCOUNT_ADDRESS` to your main account address.
3. Set `HL_MODE=testnet` first and run for a while. The live order path has only been checked read-only here, so testnet is where you confirm fills, stops and leverage behave as expected.
4. For real money set `HL_MODE=mainnet` and pass `--live` (or `HL_CONFIRM_MAINNET=yes` for Docker).

Unified accounts (USDC held on the spot side and used directly as perp collateral) are detected automatically. Testnet and mainnet keep their risk state and journal in `state/testnet` and `state/mainnet`, apart from the paper account.

Hyperliquid's minimum order is $10. On a very small account, trade one coin (`HL_COINS=BTC`) and raise `HL_MAX_LEVERAGE`, `HL_MAX_POSITION_PCT` and `HL_EXPOSURE_MULTIPLIER` so a position can reach that size; otherwise orders are skipped as too small.

The private key is read by the bot process only. The LLM never sees it: the model can only call the tools in `hyperbot/agent.py`.

## Use it from Claude Code (MCP) or over HTTP

```bash
claude mcp add hyperbot -- /absolute/path/to/.venv/bin/hyperbot mcp   # Windows: .venv\Scripts\hyperbot.exe
```

Run that from the project folder so the server finds `.env` and `state/`. Then prompt Claude Code in plain language, for example "check my hyperbot account and the BTC signals on 4h and 1d, and open a small long if they agree". It gets tools for the account, market, signals, backtests, research, sentiment, trading, the playbook and the kill switch. Trades still pass through the risk limits, and on mainnet they are dry runs unless `HL_CONFIRM_MAINNET=yes`.

```bash
hyperbot api                      # http://127.0.0.1:8787, docs at /docs
curl localhost:8787/v1/account
curl -X POST localhost:8787/v1/set_target -H 'content-type: application/json'      -d '{"coin":"BTC","target_usd":500,"stop_loss_pct":3}'
```

Set `HL_API_TOKEN` to require `Authorization: Bearer <token>`; the API refuses to listen on a public address without it. `llms.txt` describes the tools and rules for AI agents.

## Trading the whole exchange

With `HL_UNIVERSE=auto` the bot is not limited to `HL_COINS`. Those become the core list, and on each research run it also scans every Hyperliquid perp, keeps the ones with at least `HL_MIN_VOLUME_USD` of 24h volume, and researches the biggest movers and most traded among them (`HL_UNIVERSE_SIZE` extra coins). The AI manager can go further:

- `scan_market` shows every liquid perp with its 24h move, volume, open interest and funding.
- `research_coin` runs the walk-forward research on any other liquid perp and makes it tradable.
- `search_news` searches recent web news for any query, and `get_trending` shows what retail is chasing.
- Each allocation can have a take-profit, and the manager can close a coin and re-enter later.

Coins outside the core list get a tighter per-coin cap (`HL_MAX_ALT_POSITION_PCT`), because smaller perps gap more and have thinner books. A position in a coin that drops out of the universe is closed.

The manager's instructions set an explicit goal: maximise long-run account growth aggressively, through well-reasoned concentrated bets, without bets that could end the account. How aggressive it can be is bounded by the limits in `.env`.

## Profit taking, trailing and automatic reviews

These are owner settings; the AI works inside them.

| Setting | What it does |
|---|---|
| `HL_PROFIT_TARGET_PCT` | Each time the account has gained this many percent since the last bank, the bot takes profit and calls the AI to redeploy. The AI is told this is the daily goal. 0 = off |
| `HL_BANK_FRACTION` | Share of every position closed at the target (default 0.5). The stop on what is left moves to break-even if the position is in profit. 1 = close everything |
| `HL_DEFAULT_TRAIL_MULT` | Trailing stop used when a trade does not set its own, as a multiple of its stop distance. 0 = none |
| `HL_MAX_TRAIL_PCT` | Cap on the trailing and break-even distance. Trades may be tighter, never wider or off. 0 = no cap |
| `HL_REVIEW_MOVE_PCT` | Extra AI review when profit or loss has moved this many percent of equity since the last review (default 3) |
| `HL_REVIEW_EVERY` | Scheduled AI review interval for `hyperbot serve` |
| `HL_STOP_COOLDOWN_HOURS` | After a stop-out at a loss, that side of the coin stays shut this long, even if the AI writes a new playbook (default 4, 0 = off). Exits in profit do not count |

The AI is also called at once when a stop, take-profit, trailing stop or time limit closes a position, at most once per half hour. A stop on an open position only ever tightens.

Before each playbook the AI reads `get_track_record`: every closed trade rebuilt from the exchange's own fills, after fees, tagged with the strategy that was on that coin when it opened and totalled per strategy. The scorecard says what worked in a backtest; this says what worked live.

The runner computes each live signal on the same history research used (`HL_RESEARCH_DAYS`), so the rule that trades is the rule that was scored. A test checks every researched strategy for this.

## Day-trading sleeve

Set `HL_DAY_INTERVALS=15m` to split the book in two. Allocations on that candle size are the day-trading sleeve; everything else is the swing sleeve. The bot keeps a separate running result for the day sleeve and switches it off until the next UTC day once it has made `HL_DAY_TARGET_PCT` percent of the account or lost `HL_DAY_STOP_PCT` percent. Because the exchange nets every strategy on a coin into one position, the sleeve's result is tracked on paper from its exposure and price changes, with fees charged on each change.

On the sleeve's candles only seven strategies are researched (`funding_carry`, `carry_trend`, `rsi_reversion`, `tsmom`, `vol_breakout`, `nday_high`, `trend_carry`). In a walk-forward test on eight coins the others lost on almost every coin after costs, because they trade too often for their edge.

## Strategies from published research

Eight rules were added from Quantpedia, Quant Memo, the awesome-systematic-trading collection and QuantifiedTrader, then walk-forward tested on eight coins at 15m, 1h and 4h with costs (November 2026):

| Strategy | Idea | Result |
|---|---|---|
| `vol_breakout` | Close beyond the N-day range by a fraction of a day's range; trailing exit | Best on all three timeframes, but from about six trades per coin in a falling market |
| `nday_high` | Long after a close at an N-day high, short after an N-day low | Mildly positive at 1h |
| `rsi2_pullback` | Buy a very oversold 2-period RSI in an uptrend, and the mirror image | Mildly positive at 4h |
| `session_window`, `opening_range`, `mtf_macd`, `atr_bands`, `ibs_reversion` | Time-of-day, opening-range, multi-timeframe MACD and two mean-reversion rules | Lost on nearly every coin at every timeframe; not researched or traded by the autopilot |

## Order-book watcher

`hyperbot serve` runs a watcher next to the autopilot. It streams Hyperliquid's best bid and ask and, when the server can reach it, Binance futures quotes and liquidations for the coins in play, and checks every open position once a second.

- **A move of `HL_WATCH_ACT_MOVE_PCT` (default 0.7%) against a trend trade within `HL_WATCH_WINDOW_S` (30 s), seen on every streaming venue:** the watcher closes the position itself, keeps that side shut for `HL_WATCH_ACT_HOURS` (4), and wakes the AI to say what it did. At most `HL_WATCH_ACT_MAX_PER_COIN` (2) such closes per coin and `HL_WATCH_ACT_MAX_PER_DAY` (12) in all per UTC day. It never opens or adds.
- **The same move against a position that is not a trend trade, or a Binance liquidation burst against a position:** the AI is woken if the money at stake (size x move x a 50% chance it acts) is at least `HL_WATCH_VALUE_RATIO` (5) times the expected cost of a review, priced at DeepSeek's peak or off-peak rate.
- **Only tight-stop positions are cut.** A position whose own stop is more than `HL_WATCH_ACT_MAX_STOP_PCT` (2%) from the price rides on that stop; the move is still reported. Set 0 for the original rule.
- **Smaller moves** (from `HL_WATCH_MIN_MOVE_PCT`, 0.3%) are only journalled as `watcher` entries for the next review.
- `HL_WATCH_BUDGET_USD` (3) caps what the watcher may spend on reviews per UTC day, as a guard against a bad feed. `HL_WATCH=no` turns the watcher off; `HL_WATCH_ACT=no` keeps it from closing anything.

Why these rules: 60 days of Binance 1-minute data on 8 coins, fees and slippage included (11 bp a round trip). Cutting after a 0.3-0.5% move and getting back in lost about 12 bp per event. After a 0.7% move against a position on the side of its 24-hour trend, cutting and staying out saved about 31 bp over the next hour and 61 bp over four, on all 8 coins and in both halves of the period; for positions not aligned with the trend it was worth nothing. Waiting three minutes before acting cost about 0.1 bp. Given the same events with coin and date hidden, DeepSeek (deepseek-flash) mostly held and scored about zero, while the fixed rule scored +22 bp per event, so the code acts and the AI is informed. The period was mostly a falling market.

The `review_now` operation (API and MCP) asks the AI for a review at the next tick, at most once every 10 minutes.

### Order-book recorder

`hyperbot record` saves the same feeds for research: Hyperliquid best bid/ask (every block, about 70 ms), 20-level depth (snapshot plus diffs about every 0.5 s) and trades; Binance USDT-M futures best bid/ask (sampled every 100 ms), top 5 levels, trades, liquidations and mark/index/funding once a second. It needs no key and places no orders. Wallet addresses in the trade feed are dropped.

- Output: one gzip JSON-lines file per UTC hour, `data/book/<YYYYMMDD>/<HH>.jsonl.gz`, about 0.6 GB a day for 8 coins. The record formats are documented at the top of `hyperbot/recorder.py`. A `gap` record marks every reconnect.
- `--coins` picks the coins (default BTC, ETH, SOL, HYPE, XRP, DOGE, SUI, ZEC), `--no-binance` skips Binance (it blocks US IP addresses).
- `hyperbot export-book --dst data/book_parquet` converts the finished hours to Parquet, partitioned as `<channel>/coin=<coin>/date=<YYYYMMDD>/data.parquet` (needs `pip install pyarrow`). Best bid/ask comes out as `b_px, b_sz, a_px, a_sz` columns; depth levels are kept as JSON text.
- Run it on an always-on, cheap CPU machine. It uses about 5 MB of memory and a few percent of one core. A file cut short by a crash is read up to the damage.
- Historical Binance order-book data (for example from Tardis.dev) is a paid service and is not used.

## Strategies from the best Hyperliquid wallets

Forty leaderboard accounts chosen for consistency (up weeks, Sharpe, drawdown), not size, were studied from their public fills in November 2026. Their recurring behaviour was turned into three rules and walk-forward tested with costs and funding on 8 coins at 15m, 1h and 4h, and on 1,000 daily candles across 17 coins:

| Strategy | Copied from | Result |
|---|---|---|
| `trend_carry` | Books that stay short falling coins while longs pay them funding, adding into rallies | Strong at 15m (7 of 8 coins), flat to negative at 1h and 4h, middling over 1,000 days with a low overfitting score. Researched; the scorecard decides where it is used |
| `fade_extreme` | Swing traders fading 24h moves of 3% or more and adding to winners | Positive at 4h in the last half-year only; lost over 1,000 days (5 of 17 coins up). Not researched |
| `session_breakout` | Day traders entering US-session breaks of the 24h range | Break-even at 15m, lost at 1h. Not researched |

The most profitable day traders hold for seconds to minutes. That edge needs sub-second execution and maker fees, and cannot be copied by a bot that decides every five minutes.

`HL_MAX_UNIVERSE` sets how many coins are researched at once (default 12). Research runs in a background thread, so open positions keep being managed while it runs.

## How strategies are judged and sized

The research step and the AI's instructions apply standard results from the systematic-trading literature:

- **Luck adjustment.** Each scorecard row gets `psr` (the chance its true Sharpe ratio is above zero, given how short and lumpy the record is) and `dsr` (the same after allowing for how many candidates were tested). With a few months of data `dsr` is low for almost everything, which is the honest state of the evidence.
- **Overfitting probability.** Each row also gets `pbo`: the parameter search is repeated on every half of the history and the winner is checked on the other half. `pbo` is how often that winner lands in the bottom half on unseen data. At 0.5 or more, picking the best backtest was no better than chance, and the fallback rule rejects the row.
- **Embargo.** Walk-forward tests leave a gap between the data parameters are chosen on and the data they are tested on.
- **Three exits per trade.** Stop, take-profit and a time limit (`max_hold_hours`, or `max_hold_bars` in backtests).
- **Correlation-aware weights.** Picks are weighted by hierarchical risk parity on their out-of-sample returns, so several look-alike bets share one bet's worth of risk.
- **Risk-based weights.** The fallback rule requires `psr` of at least 0.75, weights picks inversely to their volatility, shrinks total exposure by average confidence, and caps each weight at half its Kelly leverage.
- **Forecast strategies.** `forecast_trend` and `carry_trend` blend several signals into one conviction score and size the position to a volatility target. `ou_reversion` only fades moves when the estimated half-life of deviations is short. `meta_trend` only bets while the trend rule itself has recently been making money.
- **Context for AI clients.** The same principles are in the autopilot manager's prompt and in `.claude/skills/quant-principles/SKILL.md`, which Claude Code loads when working in this folder.

These are ideas implemented from scratch; no book text is included.

## Net profit after AI cost

Every LLM call's tokens are priced and added to a running bill, and profit is reported after subtracting it:

- `hyperbot status` shows trading PnL, AI cost and net PnL since the bot first saw the account.
- `hyperbot simulate --report` shows the same for a simulation, plus trading costs.
- The `account` tool (MCP, API and the agent itself) includes the same `pnl` block.

Trading PnL already includes fees, slippage and funding. Prices default to `deepseek-v4-pro` peak rates ($1.32 input, $0.044 cached input, $3.96 output per million tokens; off-peak is half). Change `HL_LLM_PRICE_*` in `.env` if you use another model. Runs with `--no-llm` cost nothing. Tokens Claude Code spends when it trades through the MCP server are not counted, since the bot cannot see them.

## Risk limits

Set in `.env`, enforced in `hyperbot/risk.py` for the agent, the strategy runner and manual trades alike:

| Setting | Default | Meaning |
|---|---|---|
| `HL_COINS` | BTC,ETH,SOL | Only these can be opened |
| `HL_MAX_LEVERAGE` | 3 | Total position value / equity |
| `HL_MAX_POSITION_PCT` | 100 | One coin's position as % of equity |
| `HL_MAX_DAILY_LOSS_PCT` | 5 | Past this, only reductions are allowed until the next UTC day |
| `HL_MAX_DRAWDOWN_PCT` | 20 | Past this, trading halts until `hyperbot resume` |
| `HL_MAX_TRADES_PER_DAY` | 20 | Cap on position-increasing trades |
| `HL_DEFAULT_STOP_LOSS_PCT` / `HL_MAX_STOP_LOSS_PCT` | 3 / 10 | Every position gets a stop |
| `HL_MAX_RISK_PER_TRADE_PCT` | 0 (off) | Most one coin's position may lose at its stop, fees included, as % of equity. Sizes shrink to fit; the AI cannot change it |
| `HL_AI_SETS_LIMITS` | no | If yes, the AI manager may change these limits inside fixed outer bounds (leverage up to 20x) |

Orders that reduce risk are always allowed. Requests above a cap are shrunk to fit.

## Docker

```bash
cp .env.example .env      # fill in keys
docker compose up -d --build
docker compose logs -f bot
docker compose run --rm bot compare BTC -i 4h -d 365    # any CLI command
docker compose down
```

State, cached data and reports are kept in `./state`, `./data` and `./reports` on the host. On a cloud VM, copy the folder, install Docker and run the same commands.

## Railway (or any host that builds a Dockerfile)

The image's default command is `hyperbot serve`: the autopilot and the HTTP API in one process, sharing one account, listening on `$PORT`.

```bash
railway init --name hyperliquidagent
railway add --service hyperbot --variables "HL_MODE=paper" --variables "HL_API_TOKEN=<long random string>"
railway volume add --mount-path /app/state      # Git Bash: prefix with MSYS_NO_PATHCONV=1
railway up --detach
railway domain
```

Add `DEEPSEEK_API_KEY` (and, for live trading, `HL_PRIVATE_KEY`, `HL_ACCOUNT_ADDRESS`, `HL_MODE`, `HL_CONFIRM_MAINNET`) with `railway variables --set "NAME=value"`; the service restarts with them. The volume keeps the account, journal and playbook across deploys. `serve` refuses to start on a public address without `HL_API_TOKEN`.

## Known limits

- Backtests fill at the next bar's open with fixed slippage. They ignore order-book depth, partial fills and latency.
- Paper mode checks stops only when the bot polls.
- News sentiment is a keyword count plus the model's reading of headlines. Headlines are untrusted text; the risk limits are the real protection against a manipulated feed.
- The risk engine sees only this bot's account. If you trade the same account by hand, its counters will still apply.

## Layout

```
hyperbot/
  data.py        market data and caching        strategies.py  the strategies
  indicators.py  indicators                     backtest.py    simulator, grid search, walk-forward
  signals.py     current quant snapshot         sentiment.py   Fear & Greed, news, positioning
  exchange.py    paper and live brokers         risk.py        limits, executor, journal
  agent.py       LLM agent and its tools        runner.py      loops and the strategy runner
  auto.py        autopilot: research, playbook, portfolio execution
  stats.py       probabilistic and deflated Sharpe, Kelly
  report.py      HTML reports                   cli.py         commands
  sim.py         simulation tracker and replay  service.py     operations behind the API and MCP server
  api.py         HTTP API                       mcp_server.py  MCP server
tests/           pytest suite (python -m pytest)
```
