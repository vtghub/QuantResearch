"""Stress tests for a strategy that passed selection. None of these are used to
choose anything; they ask whether a result is fragile."""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd

from ..backtest.engine import run_backtest
from ..config import Config
from ..data.store import MarketData
from ..portfolio.construct import build_signal_weighted
from .evaluate import split_of
from .stats import factor_regression, perf_stats


def _oos(r: pd.Series, cfg: Config) -> pd.Series:
    return r[split_of(r.index, cfg).isin(["validation", "holdout"]).values]


def _row(r: pd.Series, md: MarketData) -> dict:
    st, fr = perf_stats(r), factor_regression(r, md.factors)
    return {"sharpe": st["sharpe"], "ann_return": st["ann_return"], "alpha_ann": fr["alpha_ann"], "alpha_t": fr["alpha_t"]}


def cost_sensitivity(weights: pd.DataFrame, md: MarketData, cfg: Config, costs=(0, 5, 10, 20, 30, 50)) -> pd.DataFrame:
    """Out-of-sample performance of a fixed set of target weights at different one-way costs."""
    out = {}
    for c in costs:
        k = copy.deepcopy(cfg)
        k.costs.cost_bps = float(c)
        out[f"{c} bp"] = _row(_oos(run_backtest("x", weights, md, k).net, cfg), md)
    return pd.DataFrame(out).T


def lag_sensitivity(weights: pd.DataFrame, md: MarketData, cfg: Config, lags=(1, 2, 3, 5, 10)) -> pd.DataFrame:
    """Does the edge survive slower execution? A real signal decays smoothly; a
    microstructure artefact (stale prices, bid-ask bounce) vanishes after a day or two."""
    out = {}
    for lag in lags:
        k = copy.deepcopy(cfg)
        k.portfolio.exec_lag_days = lag
        out[f"lag {lag}d"] = _row(_oos(run_backtest("x", weights, md, k).net, cfg), md)
    return pd.DataFrame(out).T


def by_decade(net: pd.Series, md: MarketData) -> pd.DataFrame:
    out = {}
    for dec, r in net.groupby((net.index.year // 10) * 10):
        if len(r) > 250:
            out[f"{dec}s"] = _row(r, md)
    return pd.DataFrame(out).T


def placebo_test(z: pd.DataFrame, md: MarketData, cfg: Config, n: int = 200, seed: int = 0) -> dict:
    """Permutation test. The signal's columns are randomly reassigned to other assets in
    the same group (a fixed relabelling per draw, so each fake signal keeps the real one's
    time-series properties and turnover). Reports where the real out-of-sample Sharpe of
    the unoptimised signal-weighted book falls in that null distribution."""
    rng = np.random.default_rng(seed)
    w = build_signal_weighted(z, cfg)
    real = perf_stats(_oos(run_backtest("real", w, md, cfg).net, cfg))["sharpe"]
    groups = md.sectors.reindex(z.columns)
    cols = np.array(z.columns)
    null = np.empty(n)
    for i in range(n):
        perm = cols.copy()
        for _, idx in groups.groupby(groups).indices.items():
            perm[idx] = rng.permutation(cols[idx])
        fake = pd.DataFrame(z[perm].values, index=z.index, columns=cols)
        null[i] = perf_stats(_oos(run_backtest("p", build_signal_weighted(fake, cfg), md, cfg).net, cfg))["sharpe"]
    return {"real_sharpe": float(real), "null_mean": float(null.mean()), "null_p95": float(np.percentile(null, 95)),
            "p_value": float((1 + (null >= real).sum()) / (n + 1)), "n": n}
