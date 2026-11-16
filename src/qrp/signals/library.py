"""Signal library. Each signal is a function MarketData -> DataFrame (dates x tickers)
whose value on row t uses only information available at the close of day t.

Every signal is oriented by its *published* prior (higher = expected to outperform),
so research never gets to pick the sign after seeing the data. All candidates are
registered up front; the count is the multiple-testing denominator.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from ..data.store import MarketData

REGISTRY: dict[str, tuple[Callable[[MarketData], pd.DataFrame], str]] = {}


def signal(name: str, doc: str):
    def deco(fn):
        REGISTRY[name] = (fn, doc)
        return fn
    return deco


# ------------------------------------------------------------------ helpers
def _logret(md: MarketData) -> pd.DataFrame:
    return np.log1p(md.returns)


def _cumret(md: MarketData, far: int, near: int) -> pd.DataFrame:
    """Return from t-far to t-near (trading days), requiring most of the window."""
    lr = _logret(md)
    w = far - near
    return np.expm1(lr.rolling(w, min_periods=int(w * 0.8)).sum().shift(near))


def _market(md: MarketData) -> pd.Series:
    """Equal-weight return of point-in-time index members (no look-ahead)."""
    return md.returns.where(md.member).mean(axis=1)


_BETA_CACHE: dict[int, tuple[pd.DataFrame, pd.DataFrame]] = {}


def beta_and_residuals(md: MarketData, window: int = 252) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rolling market beta (known at t) and the residual return of day t using
    the beta estimated through t-1."""
    key = (id(md), window)
    if key not in _BETA_CACHE:
        r, m = md.returns, _market(md)
        mp = int(window * 0.6)
        cov = r.rolling(window, min_periods=mp).cov(m)
        var = m.rolling(window, min_periods=mp).var()
        beta = cov.div(var, axis=0)
        resid = r - beta.shift(1).mul(m, axis=0)
        _BETA_CACHE.clear()
        _BETA_CACHE[key] = (beta, resid)
    return _BETA_CACHE[key]


# ------------------------------------------------------------------ momentum
@signal("mom_12_1", "12-month return skipping the last month (Jegadeesh-Titman 1993)")
def mom_12_1(md):
    return _cumret(md, 252, 21)


@signal("mom_6_1", "6-month return skipping the last month")
def mom_6_1(md):
    return _cumret(md, 126, 21)


@signal("resid_mom_12_1", "Market-residual 12-1 momentum scaled by residual vol (Blitz-Huij-Martens 2011)")
def resid_mom(md):
    _, resid = beta_and_residuals(md)
    s = resid.rolling(231, min_periods=180).sum().shift(21)
    v = resid.rolling(231, min_periods=180).std().shift(21)
    return s / (v * np.sqrt(231))


@signal("high_52w", "Nearness to 52-week high (George-Hwang 2004)")
def high_52w(md):
    return md.prices / md.prices.rolling(252, min_periods=200).max()


@signal("mom_smooth", "Momentum earned in many small steps: 12-1 sign x (%up - %down days) (Da-Gurun-Warachka 2014)")
def mom_smooth(md):
    r = md.returns
    up = (r > 0).where(r.notna()).rolling(231, min_periods=180).mean().shift(21)
    dn = (r < 0).where(r.notna()).rolling(231, min_periods=180).mean().shift(21)
    return np.sign(_cumret(md, 252, 21)) * (up - dn)


@signal("mom_1_0", "1-month continuation (industry momentum, Moskowitz-Grinblatt 1999); mirror of st_reversal")
def mom_1_0(md):
    return _cumret(md, 21, 0)


# ------------------------------------------------------------------ reversal
@signal("st_reversal", "Negative 1-month return (Jegadeesh 1990)")
def st_reversal(md):
    return -_cumret(md, 21, 0)


@signal("resid_reversal", "Negative 1-month market-residual return (Blitz et al. 2013)")
def resid_reversal(md):
    _, resid = beta_and_residuals(md)
    return -resid.rolling(21, min_periods=17).sum()


@signal("wk_reversal", "Negative 1-week return (Lehmann 1990)")
def wk_reversal(md):
    return -_cumret(md, 5, 0)


@signal("lt_reversal", "Negative 5-year return skipping the last year (De Bondt-Thaler 1985)")
def lt_reversal(md):
    return -_cumret(md, 1260, 252)


# ---------------------------------------------------------------- risk-based
@signal("low_vol", "Negative 1-year total volatility (Blitz-van Vliet 2007)")
def low_vol(md):
    return -md.returns.rolling(252, min_periods=200).std()


@signal("low_ivol", "Negative 3-month idiosyncratic volatility (Ang et al. 2006)")
def low_ivol(md):
    _, resid = beta_and_residuals(md)
    return -resid.rolling(63, min_periods=50).std()


@signal("low_beta", "Negative 1-year market beta (Frazzini-Pedersen 2014)")
def low_beta(md):
    beta, _ = beta_and_residuals(md)
    return -beta


@signal("low_max", "Negative mean of 5 largest daily returns in the month - lottery demand (Bali et al. 2011)")
def low_max(md):
    r = md.returns
    def top5(a):
        return np.sort(a)[-5:].mean()
    return -r.rolling(21, min_periods=17).apply(top5, raw=True)


@signal("low_skew", "Negative 3-month realised skewness (Amaya et al. 2015)")
def low_skew(md):
    return -md.returns.rolling(63, min_periods=50).skew()


# ------------------------------------------------------- liquidity / seasonal
@signal("illiq", "Amihud (2002) illiquidity: mean |ret| / dollar volume over 3 months")
def illiq(md):
    dv = (md.close * md.volume).where(lambda x: x > 0)
    return np.log((md.returns.abs() / dv).rolling(63, min_periods=50).mean())


@signal("vol_trend", "Negative abnormal volume: 1-month vs 12-month dollar volume (low attention)")
def vol_trend(md):
    dv = (md.close * md.volume).where(lambda x: x > 0)
    return -np.log(dv.rolling(21, min_periods=17).mean() / dv.rolling(252, min_periods=200).mean())


@signal("seasonality", "Mean return in the same calendar month over prior 5 years (Heston-Sadka 2008)")
def seasonality(md):
    lr = _logret(md)
    fwd = lr.rolling(21, min_periods=17).sum().shift(-21)   # return over next 21d as seen from each day
    # value known at t: the "next 21 days" window that started k years ago ended long before t
    parts = [fwd.shift(252 * k) for k in range(1, 6)]
    stack = np.stack([p.values for p in parts])
    cnt = np.isfinite(stack).sum(axis=0)
    mean = np.nansum(stack, axis=0) / np.where(cnt >= 3, cnt, np.nan)
    return pd.DataFrame(mean, index=lr.index, columns=lr.columns)


def compute_all(md: MarketData, names: list[str] | None = None) -> dict[str, pd.DataFrame]:
    return {n: REGISTRY[n][0](md) for n in (names or list(REGISTRY))}


from . import fundamental  # noqa: E402,F401  (registers the fundamental signals)
