"""Portfolio construction: statistical risk model + constrained optimiser, plus
two naive constructions used as baselines.

Optimised book (per rebalance, using only data up to the signal date):

    maximise   alpha'w  -  kappa * ||w - w_prev||_1
    subject to sum(w) = 0                      (dollar neutral)
               |beta'w| <= beta_bound          (market neutral)
               |sector net| <= sector_bound    (sector neutral)
               |w_i| <= max_weight             (diversification)
               ||w||_1 <= gross_leverage
               sqrt(w' Sigma w) <= target_vol  (risk budget)

alpha_i = IC * sigma_i * z_i  (Grinold's fundamental law), expressed over the
signal horizon so it is commensurable with the one-off trading cost kappa.
Sigma = B F B' + D from a PCA factor model on trailing daily returns.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import cvxpy as cp
import numpy as np
import pandas as pd

from ..config import Config
from ..data.store import MarketData
from ..signals.library import beta_and_residuals

log = logging.getLogger(__name__)


@dataclass
class RiskModel:
    names: list[str]
    loadings: np.ndarray      # (N, K), scaled so factor covariance is identity (daily units)
    specific: np.ndarray      # (N,) daily specific variance
    vol: np.ndarray           # (N,) daily total vol

    def portfolio_vol(self, w: np.ndarray) -> float:
        return float(np.sqrt(np.sum((self.loadings.T @ w) ** 2) + np.sum(self.specific * w**2)))


def fit_risk_model(returns: pd.DataFrame, k: int) -> RiskModel:
    """PCA factor model. `returns` is a trailing window (T x N) for the names to hold."""
    x = returns.sub(returns.mean()).fillna(0.0).values
    T, N = x.shape
    k = min(k, N - 1, T - 1)
    _, s, vt = np.linalg.svd(x, full_matrices=False)
    load = (vt[:k].T * s[:k]) / np.sqrt(T - 1)
    total = x.var(axis=0, ddof=1)
    spec = np.maximum(total - (load**2).sum(axis=1), 0.10 * total)
    spec = np.maximum(spec, 1e-8)
    # Shrink specific variance toward the cross-sectional median (noisy estimates).
    spec = 0.8 * spec + 0.2 * np.median(spec)
    return RiskModel(list(returns.columns), load, spec, np.sqrt((load**2).sum(axis=1) + spec))


def optimise(alpha: np.ndarray, rm: RiskModel, beta: np.ndarray, sector_ids: np.ndarray,
             w_prev: np.ndarray, cfg: Config) -> np.ndarray | None:
    pc = cfg.portfolio
    n = len(alpha)
    w = cp.Variable(n)
    kappa = pc.turnover_penalty_bps / 1e4
    sigma_d = pc.target_vol / np.sqrt(252)
    cons = [
        cp.sum(w) == 0,
        cp.abs(beta @ w) <= pc.beta_bound,
        cp.abs(w) <= pc.max_weight,
        cp.norm1(w) <= pc.gross_leverage,
        cp.norm(cp.hstack([rm.loadings.T @ w, cp.multiply(np.sqrt(rm.specific), w)]), 2) <= sigma_d,
    ]
    for s in np.unique(sector_ids):
        m = (sector_ids == s).astype(float)
        if 0 < m.sum() < n:
            cons.append(cp.abs(m @ w) <= pc.sector_bound)
    prob = cp.Problem(cp.Maximize(alpha @ w - kappa * cp.norm1(w - w_prev)), cons)
    try:
        prob.solve(solver=cp.CLARABEL)
    except cp.SolverError:
        return None
    if w.value is None or prob.status not in ("optimal", "optimal_inaccurate"):
        return None
    out = np.where(np.abs(w.value) < 1e-6, 0.0, w.value)
    return out


def rebalance_dates(md: MarketData, cfg: Config) -> pd.DatetimeIndex:
    d = md.dates[md.dates >= pd.Timestamp(cfg.split.research_start)]
    last = pd.Series(d, index=d).resample(cfg.portfolio.rebalance).last().dropna()
    return pd.DatetimeIndex(last.values)


def build_optimised(z: pd.DataFrame, md: MarketData, cfg: Config, w_init: pd.Series | None = None) -> pd.DataFrame:
    """Target weights on each rebalance date (rows of z). `w_init` is the book held
    before the first date (default: flat), which matters through the turnover penalty."""
    pc = cfg.portfolio
    beta_all, _ = beta_and_residuals(md)
    pos = {d: i for i, d in enumerate(md.dates)}
    sector_code = pd.Series(pd.factorize(md.sectors)[0], index=md.sectors.index)
    horizon = cfg.research.horizon_days
    weights = {}
    w_prev = pd.Series(dtype=float) if w_init is None else w_init[w_init != 0].astype(float)
    fails = 0
    for d in z.index:
        zi = z.loc[d].dropna()
        if len(zi) < cfg.research.min_names:
            continue
        i = pos[d]
        win = md.returns.iloc[max(0, i - pc.risk_lookback_days + 1) : i + 1][zi.index]
        ok = win.notna().mean() >= 0.5
        names = zi.index[ok.values]
        zi, win = zi[names], win[names]
        rm = fit_risk_model(win, pc.n_stat_factors)
        alpha = pc.assumed_ic * rm.vol * np.sqrt(horizon) * zi.values
        beta = beta_all.loc[d, names].fillna(1.0).values
        wp = w_prev.reindex(names).fillna(0.0).values
        w = optimise(alpha, rm, beta, sector_code[names].values, wp, cfg)
        if w is None:
            fails += 1
            w = wp          # hold previous book if the solver fails
        w_prev = pd.Series(w, index=names)
        weights[d] = w_prev
    if fails:
        log.warning("optimiser failed on %d of %d rebalances (previous book held)", fails, len(z))
    return pd.DataFrame(weights).T.reindex(columns=md.tickers).fillna(0.0)


def build_quantile(z: pd.DataFrame, cfg: Config, gross: float | None = None) -> pd.DataFrame:
    """Naive baseline: equal-weight long top quantile, short bottom quantile."""
    g = (gross or cfg.portfolio.gross_leverage) / 2
    pct = z.rank(axis=1, pct=True)
    q = 1.0 / cfg.research.n_quantiles
    long, short = pct > 1 - q, pct <= q
    w = long.div(long.sum(axis=1), axis=0) * g - short.div(short.sum(axis=1), axis=0) * g
    return w.fillna(0.0)


def build_signal_weighted(z: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Naive baseline: weights proportional to the z-score, dollar neutral."""
    x = z.sub(z.mean(axis=1), axis=0)
    return x.div(x.abs().sum(axis=1), axis=0).mul(cfg.portfolio.gross_leverage).fillna(0.0)
