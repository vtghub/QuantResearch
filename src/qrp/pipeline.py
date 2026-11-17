"""End-to-end research run: data -> signals -> selection -> portfolios -> backtests -> stats."""
from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from .backtest.engine import BacktestResult, run_backtest
from .config import Config
from .data.store import MarketData, load, load_benchmarks
from .portfolio.construct import build_optimised, build_quantile, build_signal_weighted, rebalance_dates
from .research.evaluate import (SignalResult, composite, evaluate_all, select_signals,
                                signal_correlation, split_of, summary_table)
from .research.stats import bootstrap_sharpe_ci, deflated_sharpe, factor_regression, perf_stats
from .signals.library import REGISTRY, compute_all

log = logging.getLogger(__name__)
PARTS = ["discovery", "validation", "holdout", "out_of_sample", "full"]


@dataclass
class RunResult:
    cfg: Config
    md: MarketData
    signals: dict[str, SignalResult]
    selection: pd.DataFrame
    chosen: list[str]
    confirmed: list[str]
    corr: pd.DataFrame
    backtests: dict[str, BacktestResult] = field(default_factory=dict)
    stats: pd.DataFrame = field(default_factory=pd.DataFrame)       # index (strategy, part)
    oos: dict = field(default_factory=dict)
    diagnostics: dict = field(default_factory=dict)
    composite_z: pd.DataFrame | None = None
    stress: dict = field(default_factory=dict)


def _part_mask(idx: pd.DatetimeIndex, part: str, cfg: Config) -> np.ndarray:
    sp = split_of(idx, cfg)
    if part == "full":
        return (sp != "warmup").values
    if part == "out_of_sample":
        return sp.isin(["validation", "holdout"]).values
    return (sp == part).values


def strategy_stats(bt: BacktestResult, md: MarketData, cfg: Config) -> pd.DataFrame:
    rows = {}
    for part in PARTS:
        m = _part_mask(bt.net.index, part, cfg)
        r = bt.net[m]
        st = perf_stats(r)
        if not st:
            continue
        st["gross_sharpe"] = perf_stats(bt.gross[m])["sharpe"]
        st["turnover_ann"] = bt.turnover[m].sum() / (m.sum() / 252)
        st.update(factor_regression(r, md.factors))
        rows[part] = st
    return pd.DataFrame(rows).T


def run(cfg: Config) -> RunResult:
    md = load(cfg)
    log.info("universe=%s  %d dates x %d names  (%s .. %s)", cfg.universe, *md.prices.shape,
             md.dates[0].date(), md.dates[-1].date())
    raws = compute_all(md, list(cfg.research.candidates) or None)
    sig = evaluate_all(raws, md, cfg)
    sig = {n: r for n, r in sig.items() if "discovery" in r.summary.index}
    chosen, sel = select_signals(sig, cfg)
    val = summary_table(sig, "validation")
    # Second gate: a discovery-selected signal must keep its sign in validation.
    confirmed = [n for n in chosen if val.loc[n, "ic_mean"] > 0]
    fixed = list(cfg.research.signals_override)
    if fixed:
        chosen = confirmed = fixed
        sel["selected"] = [n in fixed for n in sel.index]
        log.info("signals fixed in advance (no selection on this universe): %s", fixed)
    log.info("selected on discovery: %s", chosen)
    log.info("confirmed on validation: %s", confirmed)
    res = RunResult(cfg, md, sig, sel, chosen, confirmed, signal_correlation(sig, cfg))

    res.diagnostics["coverage_by_year"] = md.coverage().resample("YE").mean()
    if cfg.universe == "sp500":
        bm = load_benchmarks(cfg).reindex(md.dates)
        ew = md.returns.where(md.member).mean(axis=1)
        both = pd.concat([ew.rename("universe_ew"), bm["RSP"]], axis=1).dropna()
        res.diagnostics["ew_vs_rsp_ann_gap"] = float((both["universe_ew"] - both["RSP"]).mean() * 252)
        res.diagnostics["ew_vs_rsp_start"] = str(both.index[0].date())

    if md.fundamentals is not None:
        from .signals.transform import eligible
        univ = eligible(md, cfg)
        have = (univ & md.fundamentals["assets"].notna()).sum(axis=1) / md._n_members
        res.diagnostics["fundamentals_coverage_by_year"] = have.resample("YE").mean()

    rd = rebalance_dates(md, cfg)
    books: dict[str, pd.DataFrame] = {}
    if chosen:
        z = composite(raws, chosen, md, cfg, rd)
        res.composite_z = z
        books["optimised"] = build_optimised(z, md, cfg)
        books["quantile_ls"] = build_quantile(z, cfg)
        books["signal_weighted"] = build_signal_weighted(z, cfg)
    if confirmed and confirmed != chosen:
        zc = composite(raws, confirmed, md, cfg, rd)
        books["optimised_confirmed"] = build_optimised(zc, md, cfg)
    stats = {}
    for name, w in books.items():
        w = w.loc[w.abs().sum(axis=1) > 0]
        bt = run_backtest(name, w, md, cfg)
        res.backtests[name] = bt
        stats[name] = strategy_stats(bt, md, cfg)
        m = _part_mask(bt.net.index, "out_of_sample", cfg)
        r = bt.net[m]
        lo, hi = bootstrap_sharpe_ci(r)
        res.oos[name] = {**deflated_sharpe(r, n_trials=1 if fixed else len(sig)), "sharpe_ci_lo": lo, "sharpe_ci_hi": hi}
    if stats:
        res.stats = pd.concat(stats, names=["strategy", "part"])
    return res


def save(res: RunResult) -> None:
    out = res.cfg.path(res.cfg.report_dir)
    out.mkdir(parents=True, exist_ok=True)
    pd.concat({p: summary_table(res.signals, p) for p in ["discovery", "validation", "holdout"]},
              names=["part", "signal"]).to_csv(out / "signal_summary.csv")
    res.selection.to_csv(out / "selection.csv")
    if res.backtests:
        res.stats.to_csv(out / "strategy_stats.csv")
        pd.DataFrame({k: b.net for k, b in res.backtests.items()}).to_parquet(out / "daily_net_returns.parquet")
        for k, b in res.backtests.items():
            b.weights.to_parquet(out / f"weights_{k}.parquet")
    meta = {"config": asdict(res.cfg), "chosen": res.chosen, "confirmed": res.confirmed, "oos": res.oos,
            "n_candidate_signals": len(res.signals),
            "diagnostics": {k: v for k, v in res.diagnostics.items() if not isinstance(v, pd.Series)}}
    (out / "run.json").write_text(json.dumps(meta, indent=2, default=str))


def run_stress(res: RunResult, n_placebo: int = 200) -> None:
    """Stress the optimised book. Diagnostic only - nothing here feeds back into choices."""
    from .research.robustness import by_decade, cost_sensitivity, lag_sensitivity, placebo_test
    bt = res.backtests["optimised"]
    res.stress = {
        "cost": cost_sensitivity(bt.weights, res.md, res.cfg),
        "lag": lag_sensitivity(bt.weights, res.md, res.cfg),
        "decade": by_decade(bt.net, res.md),
        "placebo": placebo_test(res.composite_z, res.md, res.cfg, n=n_placebo),
    }
    out = res.cfg.path(res.cfg.report_dir)
    for k in ("cost", "lag", "decade"):
        res.stress[k].to_csv(out / f"stress_{k}.csv")
    (out / "stress_placebo.json").write_text(json.dumps(res.stress["placebo"], indent=2))
