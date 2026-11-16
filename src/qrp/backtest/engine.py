"""Daily backtester with explicit execution lag, weight drift, trading costs and
short-borrow fees.

Timeline for a signal computed at the close of day t:
  * trade at the close of day t + exec_lag (default 1)  -> pays costs that day
  * first P&L from the new book accrues on day t + exec_lag + 1
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..config import Config
from ..data.store import MarketData


@dataclass
class BacktestResult:
    name: str
    net: pd.Series            # daily net return on capital (gross long = 1x capital)
    gross: pd.Series          # before costs
    turnover: pd.Series       # one-way traded notional / capital, on trade days
    exposure: pd.DataFrame    # long, short, net, n_positions
    weights: pd.DataFrame     # target weights by signal date

    @property
    def annual_turnover(self) -> float:
        years = len(self.net) / 252
        return float(self.turnover.sum() / years) if years > 0 else np.nan


def run_backtest(name: str, targets: pd.DataFrame, md: MarketData, cfg: Config) -> BacktestResult:
    dates = md.dates
    R = md.returns.reindex(columns=targets.columns).fillna(0.0).values
    pos = {d: i for i, d in enumerate(dates)}
    lag = cfg.portfolio.exec_lag_days
    trade_at = {}
    for d in targets.index:
        j = pos[d] + lag
        if j < len(dates):
            trade_at[j] = targets.loc[d].values
    if not trade_at:
        raise ValueError("no trades")
    start = min(trade_at)
    cost_rate = cfg.costs.cost_bps / 1e4
    borrow_d = cfg.costs.borrow_bps_annual / 1e4 / 252

    n = len(dates)
    w = np.zeros(R.shape[1])
    gross, net, to = np.zeros(n), np.zeros(n), np.zeros(n)
    longs, shorts, npos = np.zeros(n), np.zeros(n), np.zeros(n)
    for i in range(start, n):
        # P&L on day i from the book held since yesterday's close
        g = float(w @ R[i])
        borrow = borrow_d * -w[w < 0].sum()
        # drift weights with prices (capital base grows with P&L)
        w = w * (1 + R[i]) / (1 + g)
        cost = 0.0
        if i in trade_at:                      # trade at today's close
            tgt = trade_at[i]
            traded = np.abs(tgt - w).sum()
            to[i] = traded / 2                 # one-way turnover
            cost = traded * cost_rate
            w = tgt.copy()
        gross[i], net[i] = g, g - cost - borrow
        longs[i], shorts[i], npos[i] = w[w > 0].sum(), w[w < 0].sum(), (w != 0).sum()
    idx = dates[start:]
    s = slice(start, n)
    return BacktestResult(
        name=name,
        net=pd.Series(net[s], index=idx, name=name),
        gross=pd.Series(gross[s], index=idx, name=name),
        turnover=pd.Series(to[s], index=idx),
        exposure=pd.DataFrame({"long": longs[s], "short": shorts[s], "net": longs[s] + shorts[s],
                               "n_positions": npos[s]}, index=idx),
        weights=targets,
    )
