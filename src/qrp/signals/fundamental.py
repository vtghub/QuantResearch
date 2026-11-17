"""Fundamental signals from point-in-time SEC filings. Same contract as the price
signals: row t uses only what was public at the close of day t; sign fixed by the
published prior. They return all-NaN when the universe has no fundamentals."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..data.store import MarketData
from .library import signal


def _f(md: MarketData, item: str) -> pd.DataFrame:
    if md.fundamentals is None or item not in md.fundamentals:
        return pd.DataFrame(np.nan, index=md.dates, columns=md.tickers)
    return md.fundamentals[item]


def market_cap(md: MarketData) -> pd.DataFrame:
    """Reported shares (restated to today's split units) x split-adjusted close.
    Implausibly small values (multi-class share counts, unit errors) are dropped."""
    mc = _f(md, "shares") * md.close
    return mc.where(mc > 5e8)


def _pos(x: pd.DataFrame) -> pd.DataFrame:
    return x.where(x > 0)


@signal("book_to_market", "Book equity / market cap (Fama-French 1992)")
def book_to_market(md):
    return _pos(_f(md, "equity")) / market_cap(md)


@signal("earnings_yield", "Fiscal-year net income / market cap (Basu 1977)")
def earnings_yield(md):
    return _f(md, "net_income") / market_cap(md)


@signal("cfo_yield", "Fiscal-year operating cash flow / market cap (Desai et al. 2004)")
def cfo_yield(md):
    return _f(md, "cfo") / market_cap(md)


@signal("gross_profit", "Gross profit / total assets (Novy-Marx 2013)")
def gross_profit(md):
    gp = _f(md, "gross_profit").fillna(_f(md, "revenue") - _f(md, "cost_rev"))
    return gp / _pos(_f(md, "assets"))


@signal("roa", "Fiscal-year net income / total assets (Haugen-Baker 1996)")
def roa(md):
    return _f(md, "net_income") / _pos(_f(md, "assets"))


@signal("low_accruals", "Negative (net income - operating cash flow) / assets (Sloan 1996)")
def low_accruals(md):
    return -(_f(md, "net_income") - _f(md, "cfo")) / _pos(_f(md, "assets"))


@signal("low_asset_growth", "Negative year-on-year total asset growth (Cooper-Gulen-Schill 2008)")
def low_asset_growth(md):
    return -(_pos(_f(md, "assets")) / _pos(_f(md, "assets_lag")) - 1)


@signal("low_issuance", "Negative year-on-year growth in split-adjusted shares (Pontiff-Woodgate 2008)")
def low_issuance(md):
    g = np.log(_pos(_f(md, "shares")) / _pos(_f(md, "shares_lag")))
    return -g.where(g.abs() < 1.0)          # |log change| >= 1 is a share-class or split artefact


@signal("small_size", "Negative log market cap (Banz 1981)")
def small_size(md):
    return -np.log(market_cap(md))


@signal("sue", "Standardised seasonal change in quarterly net income, for 75 days after the filing (Bernard-Thomas 1989)")
def sue(md):
    return _f(md, "sue_ni")


@signal("rev_surprise", "Standardised seasonal change in quarterly revenue, for 75 days after the filing (Jegadeesh-Livnat 2006)")
def rev_surprise(md):
    return _f(md, "sue_rev")
