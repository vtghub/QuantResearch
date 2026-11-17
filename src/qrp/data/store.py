"""Ingestion of free market data into a local parquet cache, and a typed bundle
(`MarketData`) that the rest of the platform consumes.

Sources (all free, no API key):
  * Yahoo Finance (via yfinance)       - daily OHLCV, split/dividend adjusted
  * fja05680/sp500 (GitHub, MIT)       - point-in-time S&P 500 membership
  * Wikipedia                          - current GICS sectors
  * Ken French Data Library            - daily FF5 + momentum factors, risk-free rate
"""
from __future__ import annotations

import io
import logging
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from ..config import Config

log = logging.getLogger(__name__)
_HEADERS = {"User-Agent": "Mozilla/5.0 (qrp-research-client)"}


def _get(url: str) -> requests.Response:
    r = requests.get(url, headers=_HEADERS, timeout=120)
    r.raise_for_status()
    return r


def to_yahoo(ticker: str) -> str:
    return ticker.replace(".", "-")


# ----------------------------------------------------------------- membership
def fetch_membership(cfg: Config) -> pd.DataFrame:
    """Long table of (date, tickers) snapshots of S&P 500 membership."""
    df = pd.read_csv(io.StringIO(_get(cfg.data.membership_url).text))
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date").reset_index(drop=True)


def membership_matrix(snap: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """Boolean (dates x tickers): was the name an index member on that date?
    Snapshots are forward-filled, so membership on day t uses only info <= t."""
    rows = {
        d: {to_yahoo(t): True for t in ts.split(",") if t}
        for d, ts in zip(snap["date"], snap["tickers"])
    }
    m = pd.DataFrame.from_dict(rows, orient="index").sort_index().fillna(False).astype(bool)
    idx = calendar.union(m.index)
    return m.reindex(idx).ffill().reindex(calendar).fillna(False).astype(bool)


# -------------------------------------------------------------------- sectors
def fetch_sectors(cfg: Config) -> pd.Series:
    t = pd.read_html(io.StringIO(_get(cfg.data.sectors_url).text))[0]
    return pd.Series(t["GICS Sector"].values, index=[to_yahoo(s) for s in t["Symbol"]], name="sector")


# --------------------------------------------------------------------- prices
def fetch_prices(tickers: list[str], cfg: Config) -> dict[str, pd.DataFrame]:
    import yfinance as yf

    logging.getLogger("yfinance").setLevel(logging.CRITICAL)
    fields = ["Adj Close", "Close", "Volume"]
    parts: dict[str, list[pd.DataFrame]] = {f: [] for f in fields}
    bs = cfg.data.batch_size
    for i in range(0, len(tickers), bs):
        batch = tickers[i : i + bs]
        log.info("prices: batch %d-%d of %d", i, i + len(batch), len(tickers))
        raw = yf.download(batch, start=cfg.data.start, auto_adjust=False, progress=False, threads=True)
        if raw.empty:
            continue
        for f in fields:
            x = raw[f] if isinstance(raw.columns, pd.MultiIndex) else raw[[f]].set_axis(batch, axis=1)
            parts[f].append(x.dropna(axis=1, how="all"))
    out = {}
    for f in fields:
        df = pd.concat(parts[f], axis=1).sort_index()
        df.index = pd.to_datetime(df.index).tz_localize(None)
        out[f] = df.loc[:, ~df.columns.duplicated()].astype("float64")
    return out


# -------------------------------------------------------------- french factors
def _french_csv(url: str) -> pd.DataFrame:
    z = zipfile.ZipFile(io.BytesIO(_get(url).content))
    text = z.read(z.namelist()[0]).decode("latin-1")
    lines = text.splitlines()
    start = next(i for i, l in enumerate(lines) if l.strip().startswith(","))
    rows = [lines[start]]
    for l in lines[start + 1 :]:
        head = l.split(",")[0].strip()
        if not (head.isdigit() and len(head) == 8):
            break
        rows.append(l)
    df = pd.read_csv(io.StringIO("\n".join(rows)), index_col=0)
    df.index = pd.to_datetime(df.index.astype(str), format="%Y%m%d")
    df.columns = [c.strip() for c in df.columns]
    return df.astype(float) / 100.0


def fetch_french(cfg: Config) -> pd.DataFrame:
    ff = _french_csv(cfg.data.french_base + "F-F_Research_Data_5_Factors_2x3_daily_CSV.zip")
    mom = _french_csv(cfg.data.french_base + "F-F_Momentum_Factor_daily_CSV.zip")
    mom.columns = ["UMD"]
    return ff.join(mom, how="inner")


# --------------------------------------------------------------------- bundle
@dataclass
class MarketData:
    prices: pd.DataFrame        # adjusted close (total-return index)
    close: pd.DataFrame         # split-adjusted close (for dollar volume)
    volume: pd.DataFrame
    returns: pd.DataFrame       # daily simple total returns
    member: pd.DataFrame        # bool, point-in-time index membership
    sectors: pd.Series          # ticker -> GICS sector ("Unknown" for delisted names)
    factors: pd.DataFrame       # Mkt-RF, SMB, HML, RMW, CMA, RF, UMD (daily, decimal)
    membership_asof: pd.Timestamp
    fundamentals: dict | None = None   # item -> (dates x tickers) point-in-time panel

    @property
    def dates(self) -> pd.DatetimeIndex:
        return self.prices.index

    @property
    def tickers(self) -> pd.Index:
        return self.prices.columns

    def coverage(self) -> pd.Series:
        """Share of true index members that have a price on each date.
        < 1 means delisted names Yahoo no longer serves => residual survivorship bias."""
        have = (self.member & self.prices.notna()).sum(axis=1)
        return (have / self._n_members).rename("coverage")


def ingest(cfg: Config, refresh: bool = False) -> None:
    cache = cfg.path(cfg.data.cache_dir)
    cache.mkdir(parents=True, exist_ok=True)

    def need(name: str) -> bool:
        return refresh or not (cache / name).exists()

    if need("industries.parquet"):
        ind = _french_csv(cfg.data.french_base + "49_Industry_Portfolios_daily_CSV.zip")
        ind.where(ind > -0.99).to_parquet(cache / "industries.parquet")
    if need("french_sorts.parquet"):
        fams = {"BM": "25_Portfolios_5x5_Daily_CSV.zip", "OP": "25_Portfolios_ME_OP_5x5_daily_CSV.zip",
                "INV": "25_Portfolios_ME_INV_5x5_daily_CSV.zip"}
        parts = []
        for fam, fn in fams.items():
            d = _french_csv(cfg.data.french_base + fn)
            d.columns = [f"{fam}|{c}" for c in d.columns]
            parts.append(d.where(d > -0.99))
        pd.concat(parts, axis=1, join="inner").to_parquet(cache / "french_sorts.parquet")
    if need("benchmarks.parquet"):
        fetch_prices(["SPY", "RSP"], cfg)["Adj Close"].to_parquet(cache / "benchmarks.parquet")

    if need("membership.parquet"):
        fetch_membership(cfg).to_parquet(cache / "membership.parquet")
    if need("sectors.parquet"):
        fetch_sectors(cfg).to_frame().to_parquet(cache / "sectors.parquet")
    if need("french.parquet"):
        fetch_french(cfg).to_parquet(cache / "french.parquet")
    if need("adj_close.parquet"):
        snap = pd.read_parquet(cache / "membership.parquet")
        snap = snap[snap["date"] >= pd.Timestamp(cfg.data.start) - pd.Timedelta(days=30)]
        tickers = sorted({to_yahoo(t) for ts in snap["tickers"] for t in ts.split(",") if t})
        px = fetch_prices(tickers, cfg)
        px["Adj Close"].to_parquet(cache / "adj_close.parquet")
        px["Close"].to_parquet(cache / "close.parquet")
        px["Volume"].to_parquet(cache / "volume.parquet")
        missing = sorted(set(tickers) - set(px["Adj Close"].columns))
        pd.Series(missing, name="ticker").to_frame().to_parquet(cache / "missing_tickers.parquet")
        log.info("prices: %d requested, %d returned, %d missing", len(tickers), px["Adj Close"].shape[1], len(missing))
    if cfg.data.fundamentals and need("splits.parquet"):
        import yfinance as yf
        have = list(pd.read_parquet(cache / "adj_close.parquet").columns)
        parts = []
        for i in range(0, len(have), cfg.data.batch_size):
            log.info("splits: batch %d of %d", i, len(have))
            raw = yf.download(have[i : i + cfg.data.batch_size], start=cfg.data.start, auto_adjust=False,
                              actions=True, progress=False, threads=True)
            parts.append(raw["Stock Splits"])
        sp = pd.concat(parts, axis=1).fillna(0.0)
        sp.index = pd.to_datetime(sp.index).tz_localize(None)
        sp.loc[(sp != 0).any(axis=1)].to_parquet(cache / "splits.parquet")
    if cfg.data.fundamentals and need("edgar_facts.parquet"):
        from . import edgar
        have = pd.read_parquet(cache / "adj_close.parquet").columns
        ciks = edgar.fetch_cik_map(cfg)
        ciks = ciks[ciks.index.isin(have)]
        log.info("edgar: CIK known for %d of %d priced tickers", len(ciks), len(have))
        edgar.fetch_facts(ciks, cfg).to_parquet(cache / "edgar_facts.parquet")


def load_industries(cfg: Config) -> MarketData:
    """Survivorship-free universe: Ken French 49 value-weighted industry portfolios
    (built from CRSP, which includes every delisted stock)."""
    cache: Path = cfg.path(cfg.data.cache_dir)
    if not (cache / "industries.parquet").exists():
        ingest(cfg)
    rets = pd.read_parquet(cache / "industries.parquet")
    factors = pd.read_parquet(cache / "french.parquet")
    family = pd.Series("All", index=rets.columns, name="sector")
    if cfg.universe == "french_portfolios":
        # + 75 slow-moving characteristic sorts (size x value / profitability / investment),
        # rebalanced once a year so internal turnover is low. "Sector" = sort family.
        if not (cache / "french_sorts.parquet").exists():
            ingest(cfg)
        sorts = pd.read_parquet(cache / "french_sorts.parquet")
        rets.columns = [f"IND|{c}" for c in rets.columns]
        rets = rets.join(sorts, how="inner")
        family = pd.Series([c.split("|")[0] for c in rets.columns], index=rets.columns, name="sector")
    rets = rets.loc[rets.index >= pd.Timestamp(cfg.data.start)]
    rets = rets.loc[: factors.index.max()]
    prices = (1 + rets.fillna(0)).cumprod().where(rets.notna())
    nan = pd.DataFrame(np.nan, index=rets.index, columns=rets.columns)
    md = MarketData(prices=prices, close=nan, volume=nan, returns=rets, member=rets.notna(),
                    sectors=family,
                    factors=factors.reindex(rets.index), membership_asof=rets.index.max())
    md._n_members = md.member.sum(axis=1)
    return md


def load_benchmarks(cfg: Config) -> pd.DataFrame:
    return pd.read_parquet(cfg.path(cfg.data.cache_dir) / "benchmarks.parquet").pct_change(fill_method=None)


def load_etfs(cfg: Config, live: bool = False, before=None) -> MarketData:
    """Tradable sector / industry / style ETFs (Yahoo). "Sector" = ETF group.

    live=True (paper trading) always downloads fresh prices into a separate cache, keeps
    dates beyond the factor file, and drops any bar dated on or after `before` (today),
    because Yahoo serves a partial bar while the market is open."""
    cache: Path = cfg.path(cfg.data.cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    tickers = [t for ts in cfg.data.etf_groups.values() for t in ts]
    stem = "etf_live" if live else "etf_universe"
    if live or not (cache / f"{stem}_adj_close.parquet").exists():
        px = fetch_prices(tickers, cfg)
        for f, n in (("Adj Close", "adj_close"), ("Close", "close"), ("Volume", "volume")):
            px[f].to_parquet(cache / f"{stem}_{n}.parquet")
    if not (cache / "french.parquet").exists():
        ingest(cfg)
    prices = pd.read_parquet(cache / f"{stem}_adj_close.parquet").reindex(columns=tickers).dropna(axis=1, how="all")
    close = pd.read_parquet(cache / f"{stem}_close.parquet").reindex_like(prices)
    volume = pd.read_parquet(cache / f"{stem}_volume.parquet").reindex_like(prices)
    factors = pd.read_parquet(cache / "french.parquet")
    prices = prices.loc[prices.index >= pd.Timestamp(cfg.data.start)]
    if live:
        prices = prices.loc[prices.notna().sum(axis=1) >= 5]
        if before is not None:
            prices = prices.loc[prices.index < pd.Timestamp(before)]
    else:
        prices = prices.loc[prices.index.isin(factors.index)]
    close, volume = close.loc[prices.index], volume.loc[prices.index]
    rets = prices.pct_change(fill_method=None)
    rets = rets.mask(rets.abs() > cfg.data.max_abs_daily_return)
    group = pd.Series({t: g for g, ts in cfg.data.etf_groups.items() for t in ts}, name="sector")
    md = MarketData(prices=prices, close=close, volume=volume, returns=rets, member=prices.notna(),
                    sectors=group.reindex(prices.columns), factors=factors.reindex(prices.index),
                    membership_asof=prices.index.max())
    md._n_members = md.member.sum(axis=1)
    return md


def load(cfg: Config) -> MarketData:
    if cfg.universe in ("industries", "french_portfolios"):
        return load_industries(cfg)
    if cfg.universe == "etfs":
        return load_etfs(cfg)
    cache: Path = cfg.path(cfg.data.cache_dir)
    if not (cache / "adj_close.parquet").exists():
        ingest(cfg)
    prices = pd.read_parquet(cache / "adj_close.parquet")
    close = pd.read_parquet(cache / "close.parquet").reindex_like(prices)
    volume = pd.read_parquet(cache / "volume.parquet").reindex_like(prices)
    snap = pd.read_parquet(cache / "membership.parquet")
    sectors = pd.read_parquet(cache / "sectors.parquet")["sector"]
    factors = pd.read_parquet(cache / "french.parquet")

    # Trading calendar = days on which a broad set of names traded.
    cal = prices.index[prices.notna().sum(axis=1) > 50]
    prices, close, volume = prices.loc[cal], close.loc[cal], volume.loc[cal]

    full_member = membership_matrix(snap, cal)
    n_members = full_member.sum(axis=1)
    member = full_member.reindex(columns=prices.columns, fill_value=False)

    # Clean: non-positive prices and implausible one-day moves are bad ticks.
    prices = prices.where(prices > 0)
    rets = prices.pct_change(fill_method=None)
    bad = rets.abs() > cfg.data.max_abs_daily_return
    rets = rets.mask(bad)

    md = MarketData(
        prices=prices,
        close=close,
        volume=volume,
        returns=rets,
        member=member,
        sectors=sectors.reindex(prices.columns).fillna("Unknown"),
        factors=factors.reindex(cal),
        membership_asof=snap["date"].max(),
    )
    md._n_members = n_members
    if cfg.data.fundamentals:
        from . import edgar
        if not (cache / "edgar_facts.parquet").exists():
            ingest(cfg)
        facts = pd.read_parquet(cache / "edgar_facts.parquet")
        events = edgar.point_in_time_events(facts)
        md.fundamentals = edgar.build_panels(events, pd.read_parquet(cache / "splits.parquet"), cal, prices.columns)
        md.fundamentals.update(edgar.surprise_panels(facts, cal, prices.columns))
    return md
