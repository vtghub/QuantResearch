"""Statistical tools: HAC inference, performance metrics, multiple-testing control."""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats as ss

ANN = 252


def nw_tstat(x: pd.Series, lags: int = 6) -> float:
    """t-stat of the mean with Newey-West (HAC) standard errors."""
    x = pd.Series(x).dropna()
    if len(x) < 10 or x.std() == 0:
        return np.nan
    res = sm.OLS(x.values, np.ones(len(x))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return float(res.tvalues[0])


def bh_reject(pvals: pd.Series, alpha: float) -> pd.Series:
    """Benjamini-Hochberg: which hypotheses survive at FDR level alpha."""
    p = pvals.dropna().sort_values()
    m = len(pvals)
    thresh = alpha * np.arange(1, len(p) + 1) / m
    passed = p.values <= thresh
    k = np.max(np.nonzero(passed)[0]) + 1 if passed.any() else 0
    out = pd.Series(False, index=pvals.index)
    out[p.index[:k]] = True
    return out


def max_drawdown(r: pd.Series) -> float:
    eq = (1 + r.fillna(0)).cumprod()
    return float((eq / eq.cummax() - 1).min())


def perf_stats(r: pd.Series, periods: int = ANN) -> dict:
    r = r.dropna()
    if len(r) < 20:
        return {}
    mu, sd = r.mean() * periods, r.std() * np.sqrt(periods)
    return {
        "ann_return": mu,
        "ann_vol": sd,
        "sharpe": mu / sd if sd > 0 else np.nan,
        "max_drawdown": max_drawdown(r),
        "skew": float(ss.skew(r)),
        "kurtosis": float(ss.kurtosis(r, fisher=False)),
        "hit_rate": float((r > 0).mean()),
        "n_obs": len(r),
    }


def factor_regression(r: pd.Series, factors: pd.DataFrame, lags: int = 10) -> dict:
    """Regress daily strategy returns on FF5 + UMD. A market-neutral strategy is
    self-financing so its return is already an excess return."""
    cols = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "UMD"]
    df = pd.concat([r.rename("r"), factors[cols]], axis=1).dropna()
    if len(df) < 60:
        return {}
    res = sm.OLS(df["r"], sm.add_constant(df[cols])).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    out = {"alpha_ann": res.params["const"] * ANN, "alpha_t": res.tvalues["const"], "r2": res.rsquared}
    for c in cols:
        out[f"b_{c}"] = res.params[c]
        out[f"t_{c}"] = res.tvalues[c]
    resid_vol = res.resid.std() * np.sqrt(ANN)
    out["info_ratio"] = out["alpha_ann"] / resid_vol if resid_vol > 0 else np.nan
    return out


def deflated_sharpe(r: pd.Series, n_trials: int, trial_sharpe_std: float | None = None) -> dict:
    """Bailey & Lopez de Prado (2014). Probability that the true Sharpe is > 0
    after accounting for selection among `n_trials` strategies, non-normality
    and sample length. Sharpe is handled per-period (daily) internally."""
    r = r.dropna()
    T = len(r)
    sr = r.mean() / r.std()
    g3, g4 = ss.skew(r), ss.kurtosis(r, fisher=False)
    if trial_sharpe_std is None:
        trial_sharpe_std = np.sqrt(1.0 / T)      # null: trials are noise with SR=0
    em = 0.5772156649
    n = max(n_trials, 2)
    sr0 = trial_sharpe_std * ((1 - em) * ss.norm.ppf(1 - 1 / n) + em * ss.norm.ppf(1 - 1 / (n * np.e)))
    denom = np.sqrt(max(1 - g3 * sr + (g4 - 1) / 4 * sr**2, 1e-12))
    return {
        "psr": float(ss.norm.cdf(sr * np.sqrt(T - 1) / denom)),
        "dsr": float(ss.norm.cdf((sr - sr0) * np.sqrt(T - 1) / denom)),
        "sr0_ann": float(sr0 * np.sqrt(ANN)),
    }


def bootstrap_sharpe_ci(r: pd.Series, block: int = 21, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    """Stationary block bootstrap 95% CI for the annualised Sharpe ratio."""
    x = r.dropna().values
    T = len(x)
    rng = np.random.default_rng(seed)
    out = np.empty(n)
    for i in range(n):
        starts = rng.integers(0, T, size=T // block + 1)
        idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:T] % T
        s = x[idx]
        out[i] = s.mean() / s.std() * np.sqrt(ANN)
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))
