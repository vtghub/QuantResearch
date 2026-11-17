"""Point-in-time fundamentals from SEC EDGAR XBRL "company facts" (free, 2009+).

Every fact carries the date it was *filed*. A value becomes usable the trading day
after its first filing; later restatements are ignored. That is what makes these
fundamentals point-in-time, unlike the restated snapshots most free sources serve.
"""
from __future__ import annotations

import io
import logging
import os
import time

import numpy as np
import pandas as pd
import requests

from ..config import Config

log = logging.getLogger(__name__)

# item -> (taxonomy, tag) in priority order
CONCEPTS: dict[str, list[tuple[str, str]]] = {
    "assets": [("us-gaap", "Assets")],
    "equity": [("us-gaap", "StockholdersEquity"),
               ("us-gaap", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest")],
    "shares": [("dei", "EntityCommonStockSharesOutstanding"), ("us-gaap", "CommonStockSharesOutstanding")],
    "net_income": [("us-gaap", "NetIncomeLoss"), ("us-gaap", "ProfitLoss")],
    "cfo": [("us-gaap", "NetCashProvidedByUsedInOperatingActivities"),
            ("us-gaap", "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations")],
    "revenue": [("us-gaap", "RevenueFromContractWithCustomerExcludingAssessedTax"), ("us-gaap", "Revenues"),
                ("us-gaap", "SalesRevenueNet"), ("us-gaap", "RevenueFromContractWithCustomerIncludingAssessedTax")],
    "gross_profit": [("us-gaap", "GrossProfit")],
    "cost_rev": [("us-gaap", "CostOfRevenue"), ("us-gaap", "CostOfGoodsAndServicesSold"),
                 ("us-gaap", "CostOfGoodsSold")],
}
INSTANT = {"assets", "equity", "shares"}
FORMS = {"10-K", "10-Q"}


def _headers(cfg: Config) -> dict:
    ua = os.environ.get("QRP_SEC_USER_AGENT") or cfg.data.sec_user_agent
    return {"User-Agent": ua, "Accept-Encoding": "gzip, deflate"}


def fetch_cik_map(cfg: Config) -> pd.Series:
    """ticker -> CIK. Prefers the SEC's full ticker file (needs a User-Agent with contact
    details, set QRP_SEC_USER_AGENT); falls back to the CIKs Wikipedia lists for current
    S&P 500 members."""
    from .store import _get, to_yahoo
    try:
        r = requests.get("https://www.sec.gov/files/company_tickers.json", headers=_headers(cfg), timeout=60)
        r.raise_for_status()
        j = pd.DataFrame(r.json()).T
        return pd.Series(j["cik_str"].astype(int).values, index=[to_yahoo(t) for t in j["ticker"]]).groupby(level=0).first()
    except Exception as e:  # noqa: BLE001
        log.warning("SEC ticker file unavailable (%s); using Wikipedia CIKs for current members only", e)
    t = pd.read_html(io.StringIO(_get(cfg.data.sectors_url).text))[0]
    return pd.Series(t["CIK"].astype(int).values, index=[to_yahoo(s) for s in t["Symbol"]])


def _parse(ticker: str, facts: dict) -> list[tuple]:
    rows = []
    for item, tags in CONCEPTS.items():
        for prio, (tax, tag) in enumerate(tags):
            units = facts.get(tax, {}).get(tag, {}).get("units", {})
            for unit in ("USD", "shares"):
                for f in units.get(unit, []):
                    if f.get("form") in FORMS and f.get("val") is not None:
                        rows.append((ticker, item, prio, f.get("start"), f["end"], float(f["val"]), f["filed"]))
    return rows


def fetch_facts(ciks: pd.Series, cfg: Config) -> pd.DataFrame:
    rows, miss = [], 0
    s = requests.Session()
    for i, (ticker, cik) in enumerate(ciks.items()):
        if i % 50 == 0:
            log.info("edgar: %d of %d companies", i, len(ciks))
        t0 = time.time()
        try:
            r = s.get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{int(cik):010d}.json",
                      headers=_headers(cfg), timeout=60)
            if r.status_code == 200:
                rows += _parse(ticker, r.json().get("facts", {}))
            else:
                miss += 1
        except requests.RequestException:
            miss += 1
        time.sleep(max(0.0, 0.2 - (time.time() - t0)))      # stay well under SEC's 10 req/s limit
    log.info("edgar: %d companies fetched, %d unavailable", len(ciks) - miss, miss)
    df = pd.DataFrame(rows, columns=["ticker", "item", "prio", "start", "end", "val", "filed"])
    for c in ("start", "end", "filed"):
        df[c] = pd.to_datetime(df[c])
    return df


def point_in_time_events(facts: pd.DataFrame) -> pd.DataFrame:
    """Collapse raw facts into events: on `filed`, the latest-period value of `item`
    for `ticker` became known (plus the value one year earlier, for growth rates)."""
    f = facts.copy()
    dur = (f["end"] - f["start"]).dt.days
    instant = f["item"].isin(INSTANT)
    f = f[instant | dur.between(350, 380)]                  # flows: fiscal-year totals only
    # first time each (ticker, item, period end) was reported; preferred tag wins ties
    f = f.sort_values(["filed", "prio"]).drop_duplicates(["ticker", "item", "end"], keep="first")
    f = f.sort_values(["ticker", "item", "filed", "end"])
    # value for the same item one year before `end` (first-reported, and already filed)
    prev = f[["ticker", "item", "end", "val", "filed"]].rename(
        columns={"end": "lag_end", "val": "lag_val", "filed": "lag_filed"}).sort_values("lag_end")
    f["target"] = f["end"] - pd.Timedelta(days=365)
    f = pd.merge_asof(f.sort_values("target"), prev, left_on="target", right_on="lag_end",
                      by=["ticker", "item"], direction="nearest", tolerance=pd.Timedelta(days=20))
    f.loc[f["lag_filed"] > f["filed"], "lag_val"] = np.nan
    # keep only filings that advance the latest known period
    f = f.sort_values(["ticker", "item", "filed", "end"])
    f = f[f["end"] >= f.groupby(["ticker", "item"])["end"].cummax()]
    f = f.drop_duplicates(["ticker", "item", "filed"], keep="last")
    return f[["ticker", "item", "end", "filed", "val", "lag_val"]].reset_index(drop=True)


def split_factor_after(splits: pd.DataFrame, ticker: str, dates: pd.Series) -> np.ndarray:
    """Product of split ratios that take effect after each date (to express an old
    share count in today's split-adjusted units, matching Yahoo's adjusted Close)."""
    if ticker not in splits.columns:
        return np.ones(len(dates))
    s = splits[ticker]
    s = s[s > 0]
    if s.empty:
        return np.ones(len(dates))
    return np.array([s[s.index > d].prod() for d in dates])


def build_panels(events: pd.DataFrame, splits: pd.DataFrame, calendar: pd.DatetimeIndex,
                 tickers: pd.Index) -> dict[str, pd.DataFrame]:
    """Daily (dates x tickers) panels, forward-filled from one trading day after filing."""
    ev = events.copy()
    sh = ev["item"] == "shares"
    for t, g in ev[sh].groupby("ticker"):
        k = split_factor_after(splits, t, g["end"])
        ev.loc[g.index, "val"] = g["val"].values * k
        ev.loc[g.index, "lag_val"] = g["lag_val"].values * split_factor_after(
            splits, t, g["end"] - pd.Timedelta(days=365))
    out = {}
    ev["lag_val"] = ev["lag_val"].fillna(np.inf)           # sentinel: a new filing with no lag must not inherit an old one
    for item, g in ev.groupby("item"):
        limit = 300 if item in INSTANT else 420           # rows before a value is considered stale
        for col, name in (("val", item), ("lag_val", item + "_lag")):
            p = g.pivot(index="filed", columns="ticker", values=col)
            p = p.reindex(calendar.union(p.index)).ffill(limit=limit).replace(np.inf, np.nan)
            out[name] = p.reindex(calendar).shift(1).reindex(columns=tickers)
    return out


SURPRISE_ITEMS = {"net_income": "sue_ni", "revenue": "sue_rev"}
SURPRISE_LIFE = 75          # trading days a surprise stays usable after its filing


def quarterly_values(facts: pd.DataFrame, item: str) -> pd.DataFrame:
    """First-reported single-quarter values of a flow item, per XBRL tag (`prio`).
    Q1-Q3 come from ~3-month facts; Q4 = fiscal year - nine-month total, known once both
    are filed. Columns: ticker, prio, end, filed, val."""
    f = facts[facts["item"] == item].dropna(subset=["start"])
    f = f.sort_values("filed").drop_duplicates(["ticker", "prio", "start", "end"], keep="first")
    dur = (f["end"] - f["start"]).dt.days
    cols = ["ticker", "prio", "end", "filed", "val"]
    q = f.loc[dur.between(80, 100), cols]
    fy, ytd = f[dur.between(350, 380)], f[dur.between(260, 285)]
    m = fy.merge(ytd, on=["ticker", "prio", "start"], suffixes=("", "_9m"))
    m = m[(m["end"] - m["end_9m"]).dt.days.between(80, 100)]
    q4 = pd.DataFrame({"ticker": m["ticker"], "prio": m["prio"], "end": m["end"],
                       "filed": m[["filed", "filed_9m"]].max(axis=1), "val": m["val"] - m["val_9m"]})
    out = pd.concat([q, q4]).sort_values("filed")
    return out.drop_duplicates(["ticker", "prio", "end"], keep="first").reset_index(drop=True)


def surprise_events(facts: pd.DataFrame, item: str, window: int = 8, min_obs: int = 4) -> pd.DataFrame:
    """Standardised seasonal surprise per (ticker, quarter): the change versus the same
    quarter a year earlier, divided by the standard deviation of the previous `window`
    such changes. Every input must have been filed by the event's own filing date.
    Columns: ticker, end, filed, surprise."""
    q = quarterly_values(facts, item)
    prev = q.rename(columns={"end": "lag_end", "val": "lag_val", "filed": "lag_filed"}).sort_values("lag_end")
    q["target"] = q["end"] - pd.Timedelta(days=365)
    q = pd.merge_asof(q.sort_values("target"), prev, left_on="target", right_on="lag_end",
                      by=["ticker", "prio"], direction="nearest", tolerance=pd.Timedelta(days=20))
    q["diff"] = q["val"] - q["lag_val"]
    q = q[q["diff"].notna() & (q["lag_filed"] <= q["filed"])]
    # one series per company: for each quarter the earliest filing, preferred tag on ties
    q = q.sort_values(["filed", "prio"]).drop_duplicates(["ticker", "end"], keep="first")
    rows = []
    for t, g in q.sort_values("end").groupby("ticker"):
        d, filed, end = g["diff"].values, g["filed"].values, g["end"].values
        for i in range(min_obs, len(g)):
            lo = max(0, i - window)
            if (filed[lo:i] > filed[i]).any():
                continue
            sd = d[lo:i].std(ddof=1)
            if sd > 0 and np.isfinite(sd):
                rows.append((t, end[i], filed[i], d[i] / sd))
    ev = pd.DataFrame(rows, columns=["ticker", "end", "filed", "surprise"])
    ev["end"], ev["filed"] = pd.to_datetime(ev["end"]), pd.to_datetime(ev["filed"])
    # keep only filings that advance the latest known quarter
    ev = ev.sort_values(["ticker", "filed", "end"])
    ev = ev[ev["end"] >= ev.groupby("ticker")["end"].cummax()]
    return ev.drop_duplicates(["ticker", "filed"], keep="last").reset_index(drop=True)


def surprise_panels(facts: pd.DataFrame, calendar: pd.DatetimeIndex, tickers: pd.Index) -> dict[str, pd.DataFrame]:
    """Daily panels of the latest surprise, usable from the trading day after filing and
    for SURPRISE_LIFE trading days."""
    out = {}
    for item, name in SURPRISE_ITEMS.items():
        ev = surprise_events(facts, item)
        p = ev.pivot(index="filed", columns="ticker", values="surprise")
        # a filing on a non-trading day counts as filed on the next trading day
        pos = calendar.searchsorted(p.index)
        p = p[pos < len(calendar)]
        p.index = calendar[pos[pos < len(calendar)]]
        p = p.groupby(level=0).last()
        out[name] = p.reindex(calendar).ffill(limit=SURPRISE_LIFE - 1).shift(1).reindex(columns=tickers)
    return out
