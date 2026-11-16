"""Cross-sectional conditioning: universe mask, winsorised z-scores, sector neutralisation."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import Config
from ..data.store import MarketData


def eligible(md: MarketData, cfg: Config) -> pd.DataFrame:
    """Tradable universe on each date: point-in-time index member with a live
    price and enough history. Uses only information available on that date."""
    hist = md.prices.notna().rolling(cfg.research.min_history_days, min_periods=1).sum()
    return md.member & md.prices.notna() & (hist >= cfg.research.min_history_days * 0.9)


def zscore(x: pd.DataFrame, clip: float = 3.0) -> pd.DataFrame:
    """Row-wise z-score, winsorised at +-clip and re-standardised."""
    def _z(d):
        return d.sub(d.mean(axis=1), axis=0).div(d.std(axis=1).replace(0, np.nan), axis=0)
    return _z(_z(x).clip(-clip, clip))


def sector_demean(x: pd.DataFrame, sectors: pd.Series) -> pd.DataFrame:
    out = x.copy()
    for _, cols in sectors.reindex(x.columns).groupby(sectors.reindex(x.columns)).groups.items():
        cols = list(cols)
        out[cols] = x[cols].sub(x[cols].mean(axis=1), axis=0)
    return out


def condition(raw: pd.DataFrame, univ: pd.DataFrame, md: MarketData, cfg: Config,
              dates: pd.DatetimeIndex | None = None) -> pd.DataFrame:
    """raw signal -> universe-masked, winsorised, (sector-neutral) z-score."""
    if dates is not None:
        raw, univ = raw.loc[dates], univ.loc[dates]
    x = raw.replace([np.inf, -np.inf], np.nan).where(univ)
    z = zscore(x, cfg.research.winsor_z)
    if cfg.research.sector_neutral:
        z = zscore(sector_demean(z, md.sectors), cfg.research.winsor_z)
    return z
