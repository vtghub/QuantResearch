"""Single-signal evaluation and disciplined signal selection.

Protocol
  1. Every registered signal is scored on non-overlapping forward returns.
  2. Selection uses the DISCOVERY window only: one-sided test that mean rank-IC > 0
     (sign fixed by the published prior), Benjamini-Hochberg across all candidates,
     then greedy removal of redundant signals.
  3. VALIDATION and HOLDOUT are reported, never used to choose anything.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats as ss

from ..config import Config
from ..data.store import MarketData
from ..signals.transform import condition, eligible, sector_demean
from .stats import bh_reject, nw_tstat


def split_of(dates: pd.DatetimeIndex, cfg: Config) -> pd.Series:
    s = pd.Series("holdout", index=dates)
    s[dates <= pd.Timestamp(cfg.split.validation_end)] = "validation"
    s[dates <= pd.Timestamp(cfg.split.discovery_end)] = "discovery"
    s[dates < pd.Timestamp(cfg.split.research_start)] = "warmup"
    return s


def eval_dates(md: MarketData, cfg: Config, step: int | None = None) -> pd.DatetimeIndex:
    d = md.dates[md.dates >= pd.Timestamp(cfg.split.research_start)]
    return d[:: step or cfg.research.horizon_days]


def forward_returns(md: MarketData, horizon: int, lag: int = 1) -> pd.DataFrame:
    """Return from close t+lag to close t+lag+horizon. A name that stops trading
    inside the window keeps the return earned until then (no dropping of losers)."""
    lr = np.log1p(md.returns).fillna(0.0)
    fwd = lr.rolling(horizon).sum().shift(-(horizon + lag))
    return np.expm1(fwd)


def _rank_ic(sig: pd.DataFrame, fwd: pd.DataFrame) -> pd.Series:
    return sig.rank(axis=1).corrwith(fwd.where(sig.notna()).rank(axis=1), axis=1)


def _quantile_spread(sig: pd.DataFrame, fwd: pd.DataFrame, q: int) -> pd.DataFrame:
    pct = sig.rank(axis=1, pct=True)
    bucket = np.ceil(pct * q).clip(1, q)
    return pd.DataFrame({k: fwd.where(bucket == k).mean(axis=1) for k in range(1, q + 1)})


@dataclass
class SignalResult:
    name: str
    z: pd.DataFrame              # conditioned signal on evaluation dates
    ic: pd.Series
    quantiles: pd.DataFrame      # forward return by quantile bucket
    summary: pd.DataFrame        # rows = split, columns = metrics


def evaluate_signal(name: str, raw: pd.DataFrame, md: MarketData, cfg: Config,
                    univ: pd.DataFrame, fwd: pd.DataFrame, dates: pd.DatetimeIndex) -> SignalResult:
    z = condition(raw, univ, md, cfg, dates)
    z = z.where(z.notna().sum(axis=1) >= cfg.research.min_names)
    f = fwd.loc[dates].where(univ.loc[dates])
    if cfg.research.sector_neutral:
        f = sector_demean(f, md.sectors)
    ic = _rank_ic(z, f).dropna()
    qs = _quantile_spread(z, f, cfg.research.n_quantiles).loc[ic.index]
    ls = qs[cfg.research.n_quantiles] - qs[1]
    ppy = 252 / cfg.research.horizon_days
    auto = z.rank(axis=1).corrwith(z.shift(1).rank(axis=1), axis=1)

    rows = {}
    sp = split_of(ic.index, cfg)
    for part in ["discovery", "validation", "holdout", "full"]:
        m = (sp != "warmup") if part == "full" else (sp == part)
        i, l = ic[m], ls[m]
        if len(i) < 6:
            continue
        t = nw_tstat(i, lags=2)
        rows[part] = {
            "n": len(i),
            "ic_mean": i.mean(),
            "ic_t": t,
            "ic_p_one_sided": float(1 - ss.t.cdf(t, df=len(i) - 1)),
            "icir_ann": i.mean() / i.std() * np.sqrt(ppy),
            "ic_hit": (i > 0).mean(),
            "ls_ann": l.mean() * ppy,
            "ls_sharpe": l.mean() / l.std() * np.sqrt(ppy),
            "rank_autocorr": auto.reindex(i.index).mean(),
        }
    return SignalResult(name, z, ic, qs, pd.DataFrame(rows).T)


def evaluate_all(raws: dict[str, pd.DataFrame], md: MarketData, cfg: Config) -> dict[str, SignalResult]:
    univ = eligible(md, cfg)
    fwd = forward_returns(md, cfg.research.horizon_days, cfg.portfolio.exec_lag_days)
    dates = eval_dates(md, cfg)
    dates = dates[dates <= md.dates[-(cfg.research.horizon_days + cfg.portfolio.exec_lag_days + 1)]]
    return {n: evaluate_signal(n, r, md, cfg, univ, fwd, dates) for n, r in raws.items()}


def ic_decay(raw: pd.DataFrame, md: MarketData, cfg: Config, horizons=(1, 5, 10, 21, 42, 63)) -> pd.Series:
    """Mean rank-IC vs forward horizon, over the discovery window only."""
    univ = eligible(md, cfg)
    dates = eval_dates(md, cfg)
    dates = dates[dates <= pd.Timestamp(cfg.split.discovery_end)]
    z = condition(raw, univ, md, cfg, dates)
    out = {}
    for h in horizons:
        f = forward_returns(md, h, cfg.portfolio.exec_lag_days).loc[dates].where(univ.loc[dates])
        out[h] = _rank_ic(z, sector_demean(f, md.sectors)).mean()
    return pd.Series(out, name="ic")


def summary_table(results: dict[str, SignalResult], part: str) -> pd.DataFrame:
    return pd.DataFrame({n: r.summary.loc[part] for n, r in results.items() if part in r.summary.index}).T


def signal_correlation(results: dict[str, SignalResult], cfg: Config) -> pd.DataFrame:
    """Average cross-sectional correlation between conditioned signals (discovery)."""
    names = list(results)
    end = pd.Timestamp(cfg.split.discovery_end)
    c = pd.DataFrame(1.0, index=names, columns=names)
    for i, a in enumerate(names):
        za = results[a].z.loc[:end]
        for b in names[i + 1 :]:
            c.loc[a, b] = c.loc[b, a] = za.corrwith(results[b].z.loc[:end], axis=1).mean()
    return c


def select_signals(results: dict[str, SignalResult], cfg: Config) -> tuple[list[str], pd.DataFrame]:
    """FDR-controlled, de-correlated selection on the discovery window."""
    disc = summary_table(results, "discovery")
    passed = bh_reject(disc["ic_p_one_sided"], cfg.research.select_alpha)
    corr = signal_correlation(results, cfg)
    chosen: list[str] = []
    for n in disc[passed].sort_values("ic_t", ascending=False).index:
        if all(abs(corr.loc[n, c]) < cfg.research.max_pairwise_corr for c in chosen):
            chosen.append(n)
    log = disc[["ic_mean", "ic_t", "ic_p_one_sided"]].assign(
        passes_fdr=passed, selected=[n in chosen for n in disc.index])
    return chosen, log.sort_values("ic_t", ascending=False)


def composite(raws: dict[str, pd.DataFrame], names: list[str], md: MarketData, cfg: Config,
              dates: pd.DatetimeIndex | None = None) -> pd.DataFrame:
    """Equal-weight blend of conditioned signals. Equal weights are deliberate:
    fitted weights are the cheapest way to overfit a small set of signals."""
    univ = eligible(md, cfg)
    zs = [condition(raws[n], univ, md, cfg, dates) for n in names]
    stack = np.stack([z.values for z in zs])
    cnt = np.isfinite(stack).sum(axis=0)
    mean = np.nansum(stack, axis=0) / np.where(cnt >= max(1, len(names) // 2 + (len(names) % 2 == 0) * 0), cnt, np.nan)
    blend = pd.DataFrame(mean, index=zs[0].index, columns=zs[0].columns)
    from ..signals.transform import zscore
    return zscore(blend.where(univ.loc[blend.index]), cfg.research.winsor_z)
