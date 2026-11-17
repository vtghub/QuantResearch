"""Integrity tests: the failure modes that silently manufacture fake alpha."""
import numpy as np
import pandas as pd
import pytest

from qrp.backtest.engine import run_backtest
from qrp.config import Config
from qrp.data.store import MarketData, membership_matrix
from qrp.portfolio.construct import fit_risk_model, optimise
from qrp.research.evaluate import forward_returns
from qrp.research.stats import bh_reject
from qrp.signals.library import REGISTRY


def synthetic(n_days=1700, n=40, seed=0) -> MarketData:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2010-01-01", periods=n_days)
    cols = [f"S{i:02d}" for i in range(n)]
    mkt = rng.normal(0.0003, 0.01, n_days)
    r = pd.DataFrame(mkt[:, None] * rng.uniform(0.5, 1.5, n) + rng.normal(0, 0.015, (n_days, n)), dates, cols)
    px = 50 * (1 + r).cumprod()
    vol = pd.DataFrame(rng.lognormal(13, 0.5, (n_days, n)), dates, cols)
    md = MarketData(prices=px, close=px, volume=vol, returns=px.pct_change(), member=px.notna(),
                    sectors=pd.Series([f"sec{i % 4}" for i in range(n)], index=cols),
                    factors=pd.DataFrame(index=dates), membership_asof=dates[-1])
    md._n_members = md.member.sum(axis=1)
    return md


def truncate(md: MarketData, t: int) -> MarketData:
    f = lambda x: x.iloc[:t]
    m = MarketData(f(md.prices), f(md.close), f(md.volume), f(md.returns), f(md.member), md.sectors,
                   f(md.factors), md.dates[t - 1])
    m._n_members = f(md._n_members)
    return m


@pytest.mark.parametrize("name", list(REGISTRY))
def test_signal_has_no_lookahead(name):
    """A signal's value on day t must not change when future data is appended."""
    md = synthetic()
    cut = 1500
    full = REGISTRY[name][0](md).iloc[:cut]
    part = REGISTRY[name][0](truncate(md, cut))
    a, b = full.iloc[-60:], part.iloc[-60:]
    assert a.notna().equals(b.notna())
    np.testing.assert_allclose(a.fillna(0).values, b.fillna(0).values, rtol=1e-8, atol=1e-10)


def test_forward_returns_start_after_execution_lag():
    md = synthetic(300, 5)
    fwd = forward_returns(md, horizon=5, lag=1)
    t = 100
    expect = md.prices.iloc[t + 6] / md.prices.iloc[t + 1] - 1
    np.testing.assert_allclose(fwd.iloc[t].values, expect.values, rtol=1e-9)


def test_membership_is_point_in_time():
    snap = pd.DataFrame({"date": pd.to_datetime(["2020-01-01", "2020-03-02"]), "tickers": ["AAA,BRK.B", "AAA,CCC"]})
    cal = pd.bdate_range("2020-01-01", "2020-03-31")
    m = membership_matrix(snap, cal)
    assert m.loc["2020-02-28", "BRK-B"] and not m.loc["2020-02-28", "CCC"]
    assert m.loc["2020-03-02", "CCC"] and not m.loc["2020-03-02", "BRK-B"]


def test_backtest_lag_costs_and_pnl():
    md = synthetic(50, 2)
    cfg = Config()
    cfg.costs.cost_bps, cfg.costs.borrow_bps_annual = 10.0, 0.0
    d = md.dates
    tgt = pd.DataFrame([[1.0, -1.0]], index=[d[10]], columns=md.tickers)
    bt = run_backtest("t", tgt, md, cfg)
    assert bt.net.index[0] == d[11]                              # trade one day after signal
    assert bt.net.iloc[0] == pytest.approx(-2.0 * 10e-4)         # only cost on trade day
    r = md.returns.iloc[12]
    assert bt.gross.loc[d[12]] == pytest.approx(r.iloc[0] - r.iloc[1])   # P&L starts the day after the trade


def test_optimiser_respects_constraints():
    md = synthetic(600, 40)
    cfg = Config()
    cfg.portfolio.max_weight = 0.08
    rm = fit_risk_model(md.returns.iloc[-504:], 5)
    rng = np.random.default_rng(1)
    beta = rng.uniform(0.5, 1.5, 40)
    sec = np.arange(40) % 4
    w = optimise(rng.normal(0, 0.01, 40), rm, beta, sec, np.zeros(40), cfg)
    assert w is not None
    assert abs(w.sum()) < 1e-5
    assert np.abs(w).max() <= cfg.portfolio.max_weight + 1e-5
    assert np.abs(w).sum() <= cfg.portfolio.gross_leverage + 1e-4
    assert abs(beta @ w) <= cfg.portfolio.beta_bound + 1e-4
    assert rm.portfolio_vol(w) * np.sqrt(252) <= cfg.portfolio.target_vol * 1.001
    for s in range(4):
        assert abs(w[sec == s].sum()) <= cfg.portfolio.sector_bound + 1e-4


def test_benjamini_hochberg():
    p = pd.Series({"a": 0.001, "b": 0.02, "c": 0.04, "d": 0.5})
    assert bh_reject(p, 0.05).to_dict() == {"a": True, "b": True, "c": False, "d": False}


def test_fundamentals_are_point_in_time():
    from qrp.data.edgar import build_panels, point_in_time_events
    d = pd.to_datetime
    facts = pd.DataFrame([
        # ticker, item, prio, start, end, val, filed
        ("AAA", "assets", 0, None, "2019-12-31", 100.0, "2020-02-14"),
        ("AAA", "assets", 0, None, "2020-12-31", 150.0, "2021-02-12"),
        ("AAA", "assets", 0, None, "2020-12-31", 999.0, "2021-06-01"),      # restatement: ignored
        ("AAA", "assets", 0, None, "2019-12-31", 100.0, "2021-02-12"),      # comparative: not "latest"
        ("AAA", "net_income", 0, "2020-01-01", "2020-12-31", 10.0, "2021-02-12"),
        ("AAA", "net_income", 0, "2020-10-01", "2020-12-31", 3.0, "2021-02-12"),   # quarter: excluded
        ("AAA", "shares", 0, None, "2021-01-31", 50.0, "2021-02-12"),
    ], columns=["ticker", "item", "prio", "start", "end", "val", "filed"])
    for c in ("start", "end", "filed"):
        facts[c] = d(facts[c])
    cal = pd.bdate_range("2020-01-01", "2021-12-31")
    splits = pd.DataFrame({"AAA": [2.0]}, index=d(["2021-08-02"]))
    p = build_panels(point_in_time_events(facts), splits, cal, pd.Index(["AAA"]))
    a = p["assets"]["AAA"]
    assert np.isnan(a.loc["2020-02-14"]) and a.loc["2020-02-17"] == 100.0     # usable the day after filing
    assert a.loc["2021-02-12"] == 100.0 and a.loc["2021-02-15"] == 150.0
    assert a.loc["2021-12-31"] == 150.0                                        # restatement never enters
    assert p["assets_lag"]["AAA"].loc["2021-02-15"] == 100.0
    assert np.isnan(p["assets_lag"]["AAA"].loc["2020-06-01"])
    assert p["net_income"]["AAA"].loc["2021-03-01"] == 10.0
    assert p["shares"]["AAA"].loc["2021-03-01"] == 100.0                       # restated for the later 2:1 split


def test_paper_only_uses_completed_weeks():
    import datetime as dt

    from qrp.paper import completed_signal_dates, drift
    days = pd.bdate_range("2026-11-02", "2026-11-17")                  # Mon 2 Nov .. Tue 17 Nov
    d = lambda s: pd.Timestamp(s)
    # Tuesday 17th: the week of the 16th is not over, so its Monday/Tuesday are not signal dates
    assert list(completed_signal_dates(days, dt.date(2026, 11, 17))) == [d("2026-11-06"), d("2026-11-13")]
    # on the Friday itself the week is not yet treated as complete; on Saturday it is
    upto = days[days <= "2026-11-13"]
    assert list(completed_signal_dates(upto, dt.date(2026, 11, 13))) == [d("2026-11-06")]
    assert list(completed_signal_dates(upto, dt.date(2026, 11, 14))) == [d("2026-11-06"), d("2026-11-13")]
    # holiday-shortened week: Thursday is the last trading day and becomes the signal date
    short = days[days != "2026-11-13"]
    assert completed_signal_dates(short, dt.date(2026, 11, 15))[-1] == d("2026-11-12")

    w = drift(pd.Series({"A": 0.5, "B": -0.5}), pd.DataFrame({"A": [0.10], "B": [0.0]}))
    assert w["A"] == pytest.approx(0.55 / 1.05) and w["B"] == pytest.approx(-0.5 / 1.05)


def test_paper_stop_rules():
    from qrp.config import Config
    from qrp.paper import stop_status
    cfg = Config()
    i = pd.bdate_range("2026-11-17", periods=4)
    ok = stop_status(pd.Series([0.99, 1.02, 0.95, 1.00], i), pd.Series([0.99, 1.02, 0.95, 1.01], i), cfg)
    assert not ok["stop"] and ok["worst_drawdown"] == pytest.approx(0.95 / 1.02 - 1)
    # a loss from the starting capital counts even though the NAV never made a high
    dd = stop_status(pd.Series([0.9, 0.8, 0.74, 0.9], i), None, cfg)
    assert dd["stop"] and dd["worst_drawdown"] == pytest.approx(-0.26)
    # the breach stays on record after the NAV recovers
    assert stop_status(pd.Series([1.0, 0.7, 1.2, 1.3], i), None, cfg)["stop"]
    gap = stop_status(pd.Series([1.0, 1.0, 1.0, 1.05], i), pd.Series([1.0, 1.0, 1.0, 1.02], i), cfg)
    assert gap["stop"] and gap["backtest_gap"] == pytest.approx(0.03)


def _quarter_facts():
    """One company, fiscal year = calendar year, net income 10 per quarter plus a known
    pattern. 10-Qs carry the quarter and the year-to-date total; the 10-K only the year."""
    rows = []
    val = lambda y, k: 10.0 + k + (y - 2010) * (1 + 0.5 * k) + (5.0 if (y, k) == (2014, 2) else 0.0)
    for y in range(2010, 2015):
        ytd = 0.0
        for k in range(1, 5):
            start = pd.Timestamp(y, 3 * k - 2, 1)
            end = start + pd.offsets.QuarterEnd(0)
            filed = end + pd.Timedelta(days=60 if k == 4 else 35)
            ytd += val(y, k)
            if k < 4:
                rows.append(("AAA", "net_income", 0, start, end, val(y, k), filed))
            if k > 1:
                rows.append(("AAA", "net_income", 0, pd.Timestamp(y, 1, 1), end, ytd, filed))
    return pd.DataFrame(rows, columns=["ticker", "item", "prio", "start", "end", "val", "filed"]), val


def test_quarterly_surprise_is_point_in_time():
    from qrp.data.edgar import SURPRISE_LIFE, quarterly_values, surprise_events, surprise_panels
    facts, val = _quarter_facts()
    q = quarterly_values(facts, "net_income").set_index("end")
    assert len(q) == 20
    # Q4 is derived (year - nine months) and only known when the 10-K is filed
    assert q.loc["2012-12-31", "val"] == pytest.approx(val(2012, 4))
    assert q.loc["2012-12-31", "filed"] == pd.Timestamp("2013-03-01")

    ev = surprise_events(facts, "net_income").set_index("end")
    # first surprise needs 4 earlier seasonal changes: 2011 Q1-Q4 -> first event is 2012 Q1
    assert ev.index.min() == pd.Timestamp("2012-03-31")
    prior = [val(y, k) - val(y - 1, k) for y, k in ((2012, 2), (2012, 3), (2012, 4), (2013, 1),
                                                    (2013, 2), (2013, 3), (2013, 4), (2014, 1))]
    expect = (val(2014, 2) - val(2013, 2)) / np.std(prior, ddof=1)
    assert ev.loc["2014-06-30", "surprise"] == pytest.approx(expect)

    cal = pd.bdate_range("2011-01-03", "2015-06-30")
    filed = pd.Timestamp("2014-08-04")                               # 2014 Q2 10-Q
    full = surprise_panels(facts, cal, pd.Index(["AAA"]))["sue_ni"]["AAA"]
    assert full.loc[filed] != pytest.approx(expect)                  # not usable on the filing day
    assert full.loc[filed + pd.offsets.BDay(1)] == pytest.approx(expect)
    # a filing that has not happened yet changes nothing that came before it
    early = surprise_panels(facts[facts["filed"] < filed], cal, pd.Index(["AAA"]))["sue_ni"]["AAA"]
    pd.testing.assert_series_equal(full.loc[:filed], early.loc[:filed])
    # the surprise expires: after the last filing it runs out SURPRISE_LIFE days later
    last = full.dropna().index[-1]
    assert len(cal[(cal > pd.Timestamp("2015-03-02")) & (cal <= last)]) == SURPRISE_LIFE
