"""Cross-asset trend following on ETFs (time-series momentum).

Unlike the cross-sectional studies, each asset is traded on its *own* trend, so this
module carries its own signals and construction but reuses the platform's backtester,
statistics and stress tests.

PRE-REGISTRATION. Everything in `TrendSpec` was fixed before any result was computed:
the ETF list (oldest liquid fund per asset-class sleeve), four signals taken from the
literature, the construction rule and the split dates.
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats as ss

from .backtest.engine import run_backtest
from .config import Config
from .data.store import MarketData, fetch_prices
from .research.robustness import cost_sensitivity, lag_sensitivity
from .research.stats import (ANN, bh_reject, bootstrap_sharpe_ci, deflated_sharpe, factor_regression,
                             nw_tstat, perf_stats)

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrendSpec:
    etfs: dict = field(default_factory=lambda: {
        "equity": ["SPY", "IWM", "EFA", "EEM", "EWJ"],
        "bonds": ["IEF", "TLT", "LQD", "TIP", "HYG", "EMB"],
        "real": ["GLD", "SLV", "DBC", "USO", "VNQ"],
        "fx": ["UUP", "FXE", "FXY"],
    })
    research_start: str = "2004-01-01"
    discovery_end: str = "2012-12-31"
    validation_end: str = "2018-12-31"
    min_assets: int = 6
    vol_halflife: int = 60
    cov_window: int = 126
    target_vol: float = 0.10
    max_gross: float = 3.0
    rebalance: str = "W-FRI"
    select_alpha: float = 0.05


SIGNAL_DOCS = {
    "tsmom_12": "Sign of the 12-month excess return (Moskowitz-Ooi-Pedersen 2012)",
    "tsmom_1_3_12": "Average sign of 1-, 3- and 12-month excess returns (Hurst-Ooi-Pedersen 2017)",
    "sma_10m": "Price above / below its 10-month moving average (Faber 2007)",
    "tsmom_scaled": "12-month excess return divided by volatility, capped at +-1 (Baltas-Kosowski 2013)",
}


def load_etf_data(cfg: Config, spec: TrendSpec) -> MarketData:
    """ETF *excess* returns (total return minus the T-bill rate), so a long is a funded
    position and a short earns cash - i.e. what a futures-style overlay would earn."""
    cache = cfg.path(cfg.data.cache_dir)
    path = cache / "etf_prices.parquet"
    tickers = [t for ts in spec.etfs.values() for t in ts]
    if not path.exists():
        fetch_prices(tickers, cfg)["Adj Close"].to_parquet(path)
    px = pd.read_parquet(path)[tickers]
    factors = pd.read_parquet(cache / "french.parquet")
    px = px.loc[px.index.isin(factors.index)]
    factors = factors.reindex(px.index)
    excess = px.pct_change(fill_method=None).sub(factors["RF"], axis=0)
    sleeve = pd.Series({t: s for s, ts in spec.etfs.items() for t in ts}, name="sector")
    nan = pd.DataFrame(np.nan, index=px.index, columns=px.columns)
    md = MarketData(prices=(1 + excess.fillna(0)).cumprod().where(px.notna()), close=nan, volume=nan,
                    returns=excess, member=px.notna(), sectors=sleeve, factors=factors,
                    membership_asof=px.index.max())
    md._n_members = md.member.sum(axis=1)
    return md


def trend_signals(md: MarketData, spec: TrendSpec) -> dict[str, pd.DataFrame]:
    """Each in [-1, 1]; row t uses data through the close of day t only."""
    p = md.prices                                   # cumulative excess-return index
    ret = lambda n: p / p.shift(n) - 1
    vol = md.returns.ewm(halflife=spec.vol_halflife, min_periods=60).std() * np.sqrt(ANN)
    return {
        "tsmom_12": np.sign(ret(252)),
        "tsmom_1_3_12": (np.sign(ret(21)) + np.sign(ret(63)) + np.sign(ret(252))).where(ret(252).notna()) / 3,
        "sma_10m": np.sign(p - p.rolling(210, min_periods=200).mean()),
        "tsmom_scaled": (ret(252) / vol).clip(-1, 1),
    }


def build_positions(sig: pd.DataFrame, md: MarketData, spec: TrendSpec) -> pd.DataFrame:
    """Equal risk per asset (inverse volatility), then the whole book is scaled to the
    volatility target using a trailing covariance matrix, with a gross-leverage cap."""
    vol = md.returns.ewm(halflife=spec.vol_halflife, min_periods=60).std() * np.sqrt(ANN)
    d = md.dates[md.dates >= pd.Timestamp(spec.research_start)]
    rdates = pd.DatetimeIndex(pd.Series(d, index=d).resample(spec.rebalance).last().dropna().values)
    pos = {dt: i for i, dt in enumerate(md.dates)}
    out = {}
    for dt in rdates:
        s, v = sig.loc[dt], vol.loc[dt]
        ok = s.notna() & v.notna() & (v > 0)
        if ok.sum() < spec.min_assets:
            continue
        names = ok.index[ok]
        raw = (s[names] / v[names]) / len(names)
        if raw.abs().sum() == 0:
            out[dt] = raw
            continue
        win = md.returns.iloc[max(0, pos[dt] - spec.cov_window + 1) : pos[dt] + 1][names].fillna(0.0)
        port_vol = float(np.sqrt(raw.values @ (win.cov().values * ANN) @ raw.values))
        k = spec.target_vol / port_vol if port_vol > 0 else 0.0
        k = min(k, spec.max_gross / raw.abs().sum())
        out[dt] = raw * k
    return pd.DataFrame(out).T.reindex(columns=md.tickers).fillna(0.0)


def _part(idx: pd.DatetimeIndex, part: str, spec: TrendSpec) -> np.ndarray:
    d_end, v_end = pd.Timestamp(spec.discovery_end), pd.Timestamp(spec.validation_end)
    return {"discovery": idx <= d_end, "validation": (idx > d_end) & (idx <= v_end), "holdout": idx > v_end,
            "out_of_sample": idx > d_end, "full": np.ones(len(idx), bool)}[part]


def _stats(net: pd.Series, gross: pd.Series, passive: pd.Series, md: MarketData, spec: TrendSpec) -> pd.DataFrame:
    rows = {}
    for part in ["discovery", "validation", "holdout", "out_of_sample", "full"]:
        m = _part(net.index, part, spec)
        r = net[m]
        st = perf_stats(r)
        st["gross_sharpe"] = perf_stats(gross[m])["sharpe"]
        fr = factor_regression(r, md.factors)
        st.update({k: fr[k] for k in ("alpha_ann", "alpha_t", "b_Mkt-RF", "b_UMD")})
        # alpha over simply holding the same assets with the same risk scaling
        df = pd.concat([r.rename("r"), passive.rename("p")], axis=1).dropna()
        res = sm.OLS(df["r"], sm.add_constant(df["p"])).fit(cov_type="HAC", cov_kwds={"maxlags": 10})
        st.update({"alpha_vs_passive": res.params["const"] * ANN, "alpha_vs_passive_t": res.tvalues["const"],
                   "beta_passive": res.params["p"]})
        rows[part] = st
    return pd.DataFrame(rows).T


def run_trend(cfg: Config, spec: TrendSpec | None = None) -> dict:
    spec = spec or TrendSpec()
    md = load_etf_data(cfg, spec)
    sigs = trend_signals(md, spec)
    passive_bt = run_backtest("passive", build_positions(md.prices.notna().astype(float).where(md.prices.notna()), md, spec), md, cfg)
    passive = passive_bt.net

    bts, sel_rows = {}, {}
    for name, s in sigs.items():
        bt = run_backtest(name, build_positions(s, md, spec), md, cfg)
        bts[name] = bt
        r = bt.net[_part(bt.net.index, "discovery", spec)]
        t = nw_tstat(r, lags=10)
        sel_rows[name] = {"discovery_sharpe": perf_stats(r)["sharpe"], "t": t,
                          "p_one_sided": float(1 - ss.t.cdf(t, df=len(r) - 1))}
    sel = pd.DataFrame(sel_rows).T
    sel["passes_fdr"] = bh_reject(sel["p_one_sided"], spec.select_alpha)
    chosen = list(sel.index[sel["passes_fdr"]])
    log.info("selected on discovery: %s", chosen)

    res = {"spec": spec, "md": md, "selection": sel, "chosen": chosen, "backtests": bts, "passive": passive_bt,
           "stats": {n: _stats(b.net, b.gross, passive, md, spec) for n, b in bts.items()}}
    res["stats"]["passive"] = _stats(passive, passive_bt.gross, passive, md, spec)
    if chosen:
        comp = sum(sigs[n] for n in chosen) / len(chosen)
        w = build_positions(comp, md, spec)
        bt = run_backtest("trend_composite", w, md, cfg)
        res["backtests"]["trend_composite"] = bt
        res["stats"]["trend_composite"] = _stats(bt.net, bt.gross, passive, md, spec)
        oos = bt.net[_part(bt.net.index, "out_of_sample", spec)]
        lo, hi = bootstrap_sharpe_ci(oos)
        res["oos"] = {**deflated_sharpe(oos, n_trials=len(sigs)), "sharpe_ci_lo": lo, "sharpe_ci_hi": hi}
        # stress tests reuse the platform helpers; they key "out of sample" off cfg.split
        k = Config()
        k.costs = cfg.costs
        k.split.research_start, k.split.discovery_end, k.split.validation_end = (
            spec.research_start, spec.discovery_end, spec.validation_end)
        res["cost_sensitivity"] = cost_sensitivity(w, md, k, costs=(0, 5, 10, 20, 30))
        res["lag_sensitivity"] = lag_sensitivity(w, md, k, lags=(1, 2, 3, 5))
        res["by_year"] = bt.net.groupby(bt.net.index.year).apply(lambda r: (1 + r).prod() - 1)
    return res


def save_trend(res: dict, cfg: Config) -> None:
    out = cfg.path("reports/etf_trend")
    out.mkdir(parents=True, exist_ok=True)
    pd.concat(res["stats"], names=["strategy", "part"]).to_csv(out / "strategy_stats.csv")
    res["selection"].to_csv(out / "selection.csv")
    pd.DataFrame({k: b.net for k, b in res["backtests"].items()}).assign(passive=res["passive"].net).to_parquet(
        out / "daily_net_excess_returns.parquet")
    (out / "run.json").write_text(json.dumps({"spec": asdict(res["spec"]), "chosen": res["chosen"],
                                              "oos": res.get("oos", {})}, indent=2))


def write_trend_report(res: dict, cfg: Config):
    import matplotlib.pyplot as plt

    from .report.html import CSS, INK2, MUTED, SERIES, _png, _table
    spec, sel, stats = res["spec"], res["selection"], res["stats"]
    md = res["md"]
    h = ["<h1>Quant research report – ETF trend following</h1>",
         f'<p class="sub">{len(md.tickers)} ETFs across equities, bonds, real assets and currencies · excess returns '
         f'over T-bills · discovery to {spec.discovery_end}, validation to {spec.validation_end}, holdout after '
         f'· {len(sel)} pre-registered signals</p>', '<div class="verdict">']
    if not res["chosen"]:
        best = sel["discovery_sharpe"].idxmax()
        h.append(f"<p><b>No signal survives.</b> None of the {len(sel)} trend signals has a discovery-window return "
                 f"significantly above zero after false-discovery control. The best, <code>{best}</code>, has a "
                 f"discovery Sharpe of {sel.loc[best, 'discovery_sharpe']:.2f} (t = {sel.loc[best, 't']:.2f}) and an "
                 f"out-of-sample Sharpe of {stats[best].loc['out_of_sample', 'sharpe']:.2f}. No composite was built.</p>")
    else:
        s, o = stats["trend_composite"].loc["out_of_sample"], res["oos"]
        h.append(f"<p><b>Selected: {', '.join(res['chosen'])}.</b> Composite out of sample, net: Sharpe "
                 f"{s['sharpe']:.2f} (95% CI {o['sharpe_ci_lo']:.2f} to {o['sharpe_ci_hi']:.2f}); alpha vs FF5 + "
                 f"momentum {s['alpha_ann']:.1%}/yr (t = {s['alpha_t']:.2f}); alpha vs passive risk parity "
                 f"{s['alpha_vs_passive']:.1%}/yr (t = {s['alpha_vs_passive_t']:.2f}); deflated Sharpe probability "
                 f"{o['dsr']:.2f}.</p>")
    h.append("</div><h2>1. Signals and selection (discovery window only)</h2>")
    t = sel.copy()
    t.insert(0, "definition", [SIGNAL_DOCS[n] for n in t.index])
    t["oos_sharpe"] = [stats[n].loc["out_of_sample", "sharpe"] for n in t.index]
    t["oos_gross_sharpe"] = [stats[n].loc["out_of_sample", "gross_sharpe"] for n in t.index]
    h.append('<div class="wrap">' + _table(t, {"p_one_sided": "{:.3f}"}, default="{:.2f}") + "</div>")

    fig, ax = plt.subplots(figsize=(10, 4))
    series = {**{n: res["backtests"][n].net for n in res["backtests"]}, "passive risk parity": res["passive"].net}
    for (n, r), c in zip(series.items(), SERIES):
        eq = (1 + r).cumprod()
        ax.plot(eq.index, eq.values, color=c, label=n, lw=1.4)
        ax.annotate(f" {eq.iloc[-1]:.2f}", (eq.index[-1], eq.iloc[-1]), fontsize=8, color=INK2, va="center")
    for d, lab in [(spec.discovery_end, "validation"), (spec.validation_end, "holdout")]:
        ax.axvline(pd.Timestamp(d), color=MUTED, lw=0.8, ls=(0, (3, 3)))
        ax.annotate(f" {lab} →", (pd.Timestamp(d), 1), xycoords=("data", "axes fraction"), va="top", fontsize=8, color=INK2)
    ax.set_yscale("log")
    ax.set_title("Growth of 1 in excess of T-bills (net of costs, log scale)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=5)
    h.append("<h2>2. Performance</h2>")
    h.append(f"<p>Each asset gets equal risk (inverse volatility), the book is scaled to {spec.target_vol:.0%} "
             f"volatility with gross leverage capped at {spec.max_gross:.0f}x, rebalanced {spec.rebalance}, traded one "
             f"day after the signal at {cfg.costs.cost_bps:.0f} bp per unit traded plus "
             f"{cfg.costs.borrow_bps_annual:.0f} bp/yr on shorts. <i>Passive risk parity</i> holds every asset long "
             "with the same risk scaling: it is the fair benchmark for whether trend timing adds anything.</p>")
    h.append(_png(fig))
    cols = {"ann_return": "{:.1%}", "ann_vol": "{:.1%}", "sharpe": "{:.2f}", "gross_sharpe": "{:.2f}",
            "max_drawdown": "{:.1%}", "alpha_ann": "{:.1%}", "alpha_t": "{:.2f}", "b_Mkt-RF": "{:.2f}",
            "alpha_vs_passive": "{:.1%}", "alpha_vs_passive_t": "{:.2f}"}
    st = pd.concat(stats)[list(cols)]
    st.index = [f"{a} – {b}" for a, b in st.index]
    h.append('<div class="wrap">' + _table(st, cols) + "</div>")
    if res["chosen"]:
        h.append("<h2>3. Stress tests (composite, out of sample)</h2>")
        h.append(_table(res["cost_sensitivity"], default="{:.2f}") + _table(res["lag_sensitivity"], default="{:.2f}"))
    h.append(f"<h2>{4 if res['chosen'] else 3}. Data notes</h2><p>Yahoo Finance adjusted prices; ETFs enter as they list "
             "(7 in 2003, all 19 by 2008). The list was fixed in advance as the oldest liquid fund per sleeve, but "
             "it is still a list of funds that exist today. Commodity ETFs carry futures roll costs inside their "
             "prices. Shorting ETFs is assumed available at the stated borrow fee.</p>")
    out = cfg.path("reports/etf_trend")
    out.mkdir(parents=True, exist_ok=True)
    path = out / "report.html"
    path.write_text(f"<!doctype html><html><head><meta charset='utf-8'><title>QRP report – ETF trend</title>"
                    f"<style>{CSS}</style></head><body><main>{''.join(h)}</main></body></html>", encoding="utf-8")
    return path
