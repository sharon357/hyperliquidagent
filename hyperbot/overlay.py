"""Portfolio-level risk controls applied to the book after the playbook's strategies have spoken.

A 5-year backtest (Binance 4h data, 25 coins, Jan 2020 - Nov 2026, fees and funding included) of the
bot's trend book showed that sizing it at about 2x gross, mostly in one direction, nearly wiped it out
(max drawdown -98%, three losing years), while two simple controls kept the edge and removed the
blow-ups. Both are applied here, in code, outside the AI manager's discretion:

1. Volatility target (`vol_target_pct`, default 40% a year): the whole book is scaled so its forecast
   annual volatility (EWMA covariance of the coins' 4h returns, 45-day span) matches the target. The
   scale is limited to [1 / vol_scale_max, vol_scale_max] of what the playbook asked for, and only
   changes when it moves by more than 20%, to avoid churn. Backtest: Sharpe 0.85 -> ~1.3, max drawdown
   -98% -> about -45% to -60%.
2. Beta-adjusted net cap (`net_beta_cap`, default 1.0x equity): net exposure measured in BTC terms
   (each coin's notional x its 60-day beta to BTC) may not exceed the cap. When it does, the side that
   dominates is shrunk. Backtest: the best single control (Sharpe 1.36, Calmar 1.86, no losing year).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

BARS_PER_YEAR = 6 * 365  # 4h bars


def returns_frame(closes: dict[str, pd.Series]) -> pd.DataFrame:
    """Aligned 4h returns for the coins given (columns), dropping bars where any is missing."""
    df = pd.DataFrame(closes).sort_index()
    return df.pct_change().dropna(how="any")


def ewma_cov(rets: pd.DataFrame, span_days: float = 45.0) -> pd.DataFrame:
    span = max(int(span_days * 6), 10)
    cov = rets.ewm(span=span, min_periods=min(span, len(rets))).cov()
    last = cov.index.get_level_values(0)[-1]
    return cov.loc[last]


def betas(rets: pd.DataFrame, bench: str = "BTC", days: float = 60.0) -> dict[str, float]:
    window = rets.tail(int(days * 6))
    if bench not in window:
        return {c: 1.0 for c in rets.columns}
    var = float(window[bench].var())
    out = {}
    for c in window.columns:
        out[c] = 1.0 if c == bench or var <= 0 else float(window[c].cov(window[bench]) / var)
    return out


def portfolio_vol(weights: dict[str, float], cov: pd.DataFrame) -> float:
    """Forecast annualised volatility of a book given as fractions of equity."""
    coins = [c for c in weights if c in cov.index]
    if not coins:
        return 0.0
    w = np.array([weights[c] for c in coins])
    c = cov.loc[coins, coins].to_numpy()
    return float(np.sqrt(max(w @ c @ w, 0.0) * BARS_PER_YEAR))


def cap_net_beta(weights: dict[str, float], beta: dict[str, float], cap: float) -> tuple[dict[str, float], float, float]:
    """Shrink the dominant side so |sum(w * beta)| <= cap. Returns (weights, net before, net after)."""
    net = sum(w * beta.get(c, 1.0) for c, w in weights.items())
    if cap <= 0 or abs(net) <= cap:
        return dict(weights), net, net
    sign = 1.0 if net > 0 else -1.0
    dom = sum(w * beta.get(c, 1.0) for c, w in weights.items() if np.sign(w * beta.get(c, 1.0)) == sign)
    other = net - dom
    k = max((sign * cap - other) / dom, 0.0) if dom else 1.0
    out = {c: (w * k if np.sign(w * beta.get(c, 1.0)) == sign else w) for c, w in weights.items()}
    return out, net, sum(w * beta.get(c, 1.0) for c, w in out.items())


def vol_scale(weights: dict[str, float], cov: pd.DataFrame, target: float, max_scale: float, previous: float | None,
              min_scale: float | None = None) -> tuple[float, float]:
    """The scale that brings the book to `target` annual vol, within [min_scale, max_scale] (default min = 1/max)
    and with a 20% band. Returns (scale, forecast vol)."""
    vol = portfolio_vol(weights, cov)
    if vol <= 0:
        return (previous or 1.0), vol
    raw = min(max(target / vol, min_scale if min_scale else 1.0 / max_scale), max_scale)
    if previous and abs(raw / previous - 1) < 0.2:
        return previous, vol
    return raw, vol
