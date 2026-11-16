"""Self-contained HTML research report (charts embedded as PNG, every chart backed by a table)."""
from __future__ import annotations

import base64
import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..research.evaluate import summary_table
from ..signals.library import REGISTRY

SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
STRAT_COLOR = {"optimised": SERIES[0], "quantile_ls": SERIES[1], "signal_weighted": SERIES[2],
               "optimised_confirmed": SERIES[3]}
STRAT_LABEL = {"optimised": "Optimised", "quantile_ls": "Quintile long/short", "signal_weighted": "Signal-weighted",
               "optimised_confirmed": "Optimised (validation-confirmed signals)"}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "axes.spines.left": False, "font.size": 9, "axes.titlesize": 10,
    "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left", "lines.linewidth": 1.6,
    "legend.frameon": False, "font.family": "DejaVu Sans",
})


def _png(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    return f'<img src="data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}">'


def _splits(ax, cfg, idx):
    for d, lab in [(cfg.split.discovery_end, "validation"), (cfg.split.validation_end, "holdout")]:
        d = pd.Timestamp(d)
        if idx[0] < d < idx[-1]:
            ax.axvline(d, color=MUTED, lw=0.8, ls=(0, (3, 3)))
            ax.annotate(f" {lab} →", (d, 1), xycoords=("data", "axes fraction"), va="top", fontsize=8, color=INK2)


def chart_ic(res) -> str:
    parts = ["discovery", "validation", "holdout"]
    order = res.selection.index[::-1]
    fig, axes = plt.subplots(1, 3, figsize=(10, 0.27 * len(order) + 1.2), sharey=True)
    for ax, p in zip(axes, parts):
        t = summary_table(res.signals, p)["ic_t"].reindex(order)
        cols = [SERIES[0] if n in res.chosen else AXIS for n in order]
        ax.barh(range(len(order)), t.values, color=cols, height=0.62)
        ax.axvline(0, color=AXIS, lw=1)
        ax.set_yticks(range(len(order)), order)
        ax.set_title(f"{p.capitalize()}: IC t-stat")
        ax.grid(axis="y", visible=False)
        ax.set_xlim(-6, 6)
    note = ("Blue = signals fixed in advance from an earlier study." if res.cfg.research.signals_override else
            "Blue = selected on the discovery window. A real signal keeps a positive bar in all three panels.")
    fig.text(0.01, -0.02, note,
             fontsize=8, color=INK2)
    return _png(fig)


def chart_equity(res) -> str:
    fig, ax = plt.subplots(figsize=(10, 4))
    for k, bt in res.backtests.items():
        eq = (1 + bt.net).cumprod()
        ax.plot(eq.index, eq.values, color=STRAT_COLOR[k], label=STRAT_LABEL[k])
        ax.annotate(f" {eq.iloc[-1]:.2f}", (eq.index[-1], eq.iloc[-1]), fontsize=8, color=INK2, va="center")
    ax.set_yscale("log")
    ax.set_title("Growth of 1 (net of costs, log scale)")
    _splits(ax, res.cfg, bt.net.index)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=4)
    return _png(fig)


def chart_drawdown_sharpe(res, key) -> str:
    bt = res.backtests[key]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 2.8))
    eq = (1 + bt.net).cumprod()
    dd = eq / eq.cummax() - 1
    a.fill_between(dd.index, dd.values, 0, color=STRAT_COLOR[key], alpha=0.35, lw=0)
    a.plot(dd.index, dd.values, color=STRAT_COLOR[key], lw=1)
    a.set_title(f"Drawdown – {STRAT_LABEL[key]}")
    a.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    rs = bt.net.rolling(756).mean() / bt.net.rolling(756).std() * np.sqrt(252)
    b.plot(rs.index, rs.values, color=STRAT_COLOR[key])
    b.axhline(0, color=AXIS, lw=1)
    b.set_title("Rolling 3-year Sharpe (net)")
    _splits(b, res.cfg, bt.net.index)
    return _png(fig)


def chart_coverage(res) -> str:
    c = res.diagnostics["coverage_by_year"]
    fig, ax = plt.subplots(figsize=(10, 2.4))
    ax.plot(c.index, c.values, color=SERIES[0])
    ax.set_ylim(0, 1.05)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_title("Share of true index members with price data (below 100% = survivorship bias)")
    return _png(fig)


def _table(df: pd.DataFrame, fmt: dict | None = None, default="{:.3f}") -> str:
    fmt = fmt or {}
    d = df.copy()
    for c in d.columns:
        f = fmt.get(c, default)
        d[c] = [v if isinstance(v, (str, bool, np.bool_)) else ("" if pd.isna(v) else f.format(v)) for v in d[c]]
    return d.to_html(classes="t", border=0, escape=False)


CSS = """
body{font:14px/1.5 -apple-system,Segoe UI,Helvetica,Arial,sans-serif;color:#0b0b0b;background:#f9f9f7;margin:0}
main{max-width:1040px;margin:0 auto;padding:32px 24px 80px}
h1{font-size:26px;margin:0 0 4px} h2{font-size:18px;margin:36px 0 8px;border-top:1px solid #e1e0d9;padding-top:20px}
p,li{color:#52514e;max-width:820px} .sub{color:#898781;margin:0 0 20px}
.verdict{background:#fff;border:1px solid #e1e0d9;border-left:4px solid #2a78d6;padding:14px 18px;border-radius:6px}
.verdict p{color:#0b0b0b;margin:6px 0}
.kpis{display:flex;gap:12px;flex-wrap:wrap;margin:16px 0}
.kpi{background:#fff;border:1px solid #e1e0d9;border-radius:6px;padding:10px 14px;min-width:150px}
.kpi b{display:block;font-size:22px} .kpi span{color:#898781;font-size:12px}
img{max-width:100%;background:#fcfcfb;border:1px solid #e1e0d9;border-radius:6px;margin:8px 0}
table.t{border-collapse:collapse;font-size:12.5px;margin:8px 0 16px;background:#fff}
table.t th,table.t td{padding:4px 10px;border-bottom:1px solid #e1e0d9;text-align:right;white-space:nowrap}
table.t th:first-child,table.t td:first-child{text-align:left} table.t thead th{color:#52514e;font-weight:600}
.wrap{overflow-x:auto;max-width:100%} details{color:#52514e;margin:8px 0} code{background:#efeee9;padding:1px 4px;border-radius:3px}
"""


def write_report(res) -> Path:
    cfg, md = res.cfg, res.md
    out = cfg.path(cfg.report_dir)
    out.mkdir(parents=True, exist_ok=True)
    h: list[str] = []
    uni = {"sp500": "S&P 500 constituents (point-in-time membership, Yahoo Finance prices)",
           "industries": "Ken French 49 industry portfolios (CRSP-based, survivorship-free)",
           "etfs": "Tradable US sector, industry and style ETFs (Yahoo Finance prices)",
           "french_portfolios": "Ken French 49 industries + 75 size/value/profitability/investment portfolios "
                                "(CRSP-based, survivorship-free)"}[cfg.universe]
    h.append(f"<h1>Quant research report – {cfg.universe}</h1>")
    h.append(f'<p class="sub">{uni} · {md.dates[0].date()} to {md.dates[-1].date()} · '
             f'{len(res.signals)} candidate signals · discovery to {cfg.split.discovery_end}, '
             f'validation to {cfg.split.validation_end}, holdout after</p>')

    # ---------------------------------------------------------------- verdict
    v = ['<div class="verdict">']
    if not res.chosen:
        v.append(f"<p><b>No signal survives.</b> None of the {len(res.signals)} candidates has a discovery-window "
                 f"rank-IC that is significantly positive after false-discovery-rate control at "
                 f"{cfg.research.select_alpha:.0%}. No portfolio was built: trading an unselected signal would be "
                 "curve-fitting.</p>")
    else:
        key = "optimised"
        s, o = res.stats.loc[key], res.oos[key]
        oos = s.loc["out_of_sample"]
        if cfg.research.signals_override:
            v.append(f"<p><b>Signals fixed in advance, not selected on this data:</b> {', '.join(res.chosen)}. "
                     f"They were chosen on a different dataset using information up to {cfg.split.discovery_end}, "
                     "so only the validation and holdout periods here are a clean test.</p>")
        else:
            v.append(f"<p><b>Signals selected on discovery ({len(res.chosen)})</b>: {', '.join(res.chosen)}. "
                     f"Positive IC in validation as well: {', '.join(res.confirmed) or 'none'}.</p>")
        v.append(f"<p>Optimised long/short book, out of sample (validation + holdout), net of costs: "
                 f"<b>Sharpe {oos['sharpe']:.2f}</b> (95% CI {o['sharpe_ci_lo']:.2f} to {o['sharpe_ci_hi']:.2f}), "
                 f"return {oos['ann_return']:.1%}/yr at {oos['ann_vol']:.1%} vol. "
                 f"Alpha versus Fama-French 5 + momentum: <b>{oos['alpha_ann']:.1%}/yr, t = {oos['alpha_t']:.2f}</b>. "
                 f"Deflated Sharpe probability {o['dsr']:.2f} (needs &gt; 0.95 to call it real).</p>")
        sig_alpha = abs(oos["alpha_t"]) >= 2 and o["dsr"] >= 0.95
        v.append("<p>" + ("This clears the bar for statistically meaningful alpha."
                          if sig_alpha else
                          "<b>This does not clear the bar for statistically meaningful alpha.</b> The Sharpe "
                          "confidence interval includes zero and the factor-adjusted alpha is not significant "
                          "(factor loadings are in the table below).") + "</p>")
    v.append("</div>")
    h += v

    if res.backtests:
        oos = res.stats.xs("out_of_sample", level="part")
        h.append('<div class="kpis">')
        for k in res.backtests:
            h.append(f'<div class="kpi"><span>{STRAT_LABEL[k]} – OOS net Sharpe</span><b>{oos.loc[k, "sharpe"]:.2f}</b>'
                     f'<span>turnover {oos.loc[k, "turnover_ann"]:.1f}x/yr</span></div>')
        h.append("</div>")

    # ---------------------------------------------------------------- signals
    h.append("<h2>1. Signal research</h2>")
    h.append(f"<p>Each signal is scored by the Spearman rank correlation (IC) between its cross-sectional z-score and "
             f"the next {cfg.research.horizon_days}-day return, entered one day after the signal date, on "
             "non-overlapping periods. Signs are fixed in advance from the published literature.</p>")
    h.append(chart_ic(res))
    sel = res.selection.join(summary_table(res.signals, "validation")[["ic_mean", "ic_t"]].add_prefix("val_"))
    sel = sel.join(summary_table(res.signals, "holdout")[["ic_mean", "ic_t"]].add_prefix("hold_"))
    h.append('<div class="wrap">' + _table(sel, {"ic_p_one_sided": "{:.4f}", "ic_t": "{:.2f}", "val_ic_t": "{:.2f}",
                                                    "hold_ic_t": "{:.2f}"}) + "</div>")
    h.append("<details><summary>Signal definitions</summary><ul>" +
             "".join(f"<li><code>{n}</code> – {REGISTRY[n][1]}</li>" for n in sel.index) + "</ul></details>")

    # -------------------------------------------------------------- portfolio
    if res.backtests:
        pc, cc = cfg.portfolio, cfg.costs
        h.append("<h2>2. Portfolio construction and backtest</h2>")
        h.append(f"<p>Selected signals are blended with equal weights. The optimised book maximises expected alpha "
                 f"net of a {pc.turnover_penalty_bps:.0f} bp turnover penalty, subject to dollar and beta neutrality, "
                 f"a {pc.max_weight:.1%} position cap, {pc.gross_leverage:.0f}x gross leverage and an "
                 f"{pc.target_vol:.0%} ex-ante volatility budget from a {pc.n_stat_factors}-factor PCA risk model. "
                 f"Rebalanced {pc.rebalance}, executed {pc.exec_lag_days} day after the signal, charged "
                 f"{cc.cost_bps:.0f} bp per unit traded and {cc.borrow_bps_annual:.0f} bp/yr borrow on shorts. "
                 "The two naive books use the same signal with no risk model or turnover control.</p>")
        h.append(chart_equity(res))
        h.append(chart_drawdown_sharpe(res, "optimised"))
        cols = {"ann_return": "{:.1%}", "ann_vol": "{:.1%}", "sharpe": "{:.2f}", "gross_sharpe": "{:.2f}",
                "max_drawdown": "{:.1%}", "turnover_ann": "{:.1f}", "alpha_ann": "{:.1%}", "alpha_t": "{:.2f}",
                "info_ratio": "{:.2f}", "b_Mkt-RF": "{:.2f}", "b_SMB": "{:.2f}", "b_HML": "{:.2f}",
                "b_RMW": "{:.2f}", "b_CMA": "{:.2f}", "b_UMD": "{:.2f}", "r2": "{:.2f}"}
        st = res.stats[list(cols)].copy()
        st.index = [f"{STRAT_LABEL[a]} – {b}" for a, b in st.index]
        h.append('<div class="wrap">' + _table(st, cols) + "</div>")
        h.append("<p><code>alpha_ann</code> and <code>alpha_t</code> come from regressing daily net returns on the "
                 "Fama-French five factors plus momentum with Newey-West errors. <code>b_*</code> are factor loadings.</p>")
        h.append("<h2>3. Is it real? Out-of-sample significance</h2>")
        o = pd.DataFrame(res.oos).T
        o.index = [STRAT_LABEL[i] for i in o.index]
        h.append(_table(o.rename(columns={"psr": "P(Sharpe>0)", "dsr": "Deflated Sharpe prob.",
                                          "sr0_ann": "Sharpe hurdle from luck", "sharpe_ci_lo": "Sharpe CI low",
                                          "sharpe_ci_hi": "Sharpe CI high"}), default="{:.2f}"))
        tried = ("a single pre-specified composite (no selection on this data)" if cfg.research.signals_override
                 else f"{len(res.signals)} signals")
        h.append(f"<p>The deflated Sharpe probability discounts for having tried {tried}, for "
                 "non-normal returns and for sample length. The confidence interval is a block bootstrap.</p>")
        if "optimised_confirmed" in res.backtests:
            h.append("<p><b>Caveat on the validation-confirmed book:</b> it drops signals whose IC turned negative "
                     "in validation, so its validation-period numbers are selected in-sample. Only its holdout "
                     "row is clean.</p>")

    n_sec = 4 if res.backtests else 2
    if res.stress:
        st_fmt = {"sharpe": "{:.2f}", "ann_return": "{:.1%}", "alpha_ann": "{:.1%}", "alpha_t": "{:.2f}"}
        pl = res.stress["placebo"]
        h.append(f"<h2>{n_sec}. Stress tests (optimised book)</h2>")
        h.append("<p>Run after the fact as diagnostics; none of them was used to choose anything. Cost and lag "
                 "tables are out of sample (validation + holdout).</p>")
        h.append("<p><b>Trading cost per unit traded</b></p>" + _table(res.stress["cost"], st_fmt))
        h.append("<p><b>Execution delay after the signal</b></p>" + _table(res.stress["lag"], st_fmt))
        h.append("<p><b>By decade (full history, net)</b></p>" + _table(res.stress["decade"], st_fmt))
        h.append(f"<p><b>Placebo.</b> The signal was randomly reassigned to other assets in the same group "
                 f"{pl['n']} times. The real signal's out-of-sample Sharpe in an unoptimised signal-weighted book is "
                 f"{pl['real_sharpe']:.2f}; the fake signals average {pl['null_mean']:.2f} with a 95th percentile of "
                 f"{pl['null_p95']:.2f}. Share of fakes that do at least as well: <b>{pl['p_value']:.2f}</b>.</p>")
        n_sec += 1
    # ------------------------------------------------------------ data quality
    h.append(f"<h2>{n_sec}. Data quality</h2>")
    if cfg.universe == "sp500":
        c = res.diagnostics["coverage_by_year"]
        h.append(f"<p>Membership is point-in-time (as of {md.membership_asof.date()}), but Yahoo Finance no longer "
                 f"serves most delisted tickers. Coverage of true index members is {c.iloc[2]:.0%} in "
                 f"{c.index[2].year} rising to {c.iloc[-1]:.0%} today. The missing names are mostly acquired or "
                 "bankrupt companies, so every result on this universe carries survivorship bias.</p>")
        h.append(chart_coverage(res))
        fc = res.diagnostics.get("fundamentals_coverage_by_year")
        if fc is not None:
            fc = fc[fc.index >= pd.Timestamp(cfg.split.research_start)]
            h.append(f"<p>Fundamentals come from SEC EDGAR filings and are point-in-time (usable the day after "
                     f"filing; restatements ignored). They are available for {fc.iloc[0]:.0%} of true index members "
                     f"in {fc.index[0].year} and {fc.iloc[-1]:.0%} today. Fundamental signals are therefore tested "
                     "on an even more survivor-tilted subset than the price signals. Size-related signals are "
                     "mechanically flattered by this: a small company that is still in the index today is, by "
                     "construction, one that grew.</p>")
        gap = res.diagnostics.get("ew_vs_rsp_ann_gap")
        if gap is not None:
            h.append(f"<p>Size of the bias: the equal-weight return of the names we can see beats the investable "
                     f"equal-weight S&amp;P 500 ETF (RSP) by <b>{gap:.1%} per year</b> since "
                     f"{res.diagnostics['ew_vs_rsp_start']}.</p>")
    elif cfg.universe == "etfs":
        n0 = int(md.member.loc[cfg.split.research_start:].iloc[0].sum())
        h.append(f"<p>Yahoo Finance adjusted prices for a fixed list of {len(md.tickers)} ETFs; {n0} existed at the "
                 "start of the test and the rest enter as they list. These are funds that exist today, so a "
                 "small survivorship tilt remains (closed ETFs are absent). Shorting is assumed available at the "
                 "stated borrow fee.</p>")
    else:
        h.append("<p>These portfolios are built by Ken French from CRSP, which includes delisted stocks, so there "
                 "is no survivorship bias. They are not directly tradable: implementation would use sector ETFs or "
                 "stock baskets, and the cost assumptions here are indicative. The characteristic sorts are spanned "
                 "by the Fama-French factors by construction, so alpha against FF5 + momentum can only come from "
                 "timing them, not from holding them.</p>")
    html = (f"<!doctype html><html><head><meta charset='utf-8'><title>QRP report – {cfg.universe}</title>"
            f"<style>{CSS}</style></head><body><main>{''.join(h)}</main></body></html>")
    path = out / "report.html"
    path.write_text(html, encoding="utf-8")
    return path
