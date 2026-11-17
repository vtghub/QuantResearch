"""Paper trading for a fixed-signal book (e.g. config/etf_momentum.yaml).

Each run:
  1. downloads fresh prices and keeps only completed trading days;
  2. finds weekly signal dates that are complete and not yet logged;
  3. builds target weights with the same optimiser as the backtest, starting from the
     last logged book (the very first run is seeded from the full backtest path);
  4. writes an order sheet (current drifted weights -> target) and appends to the log;
  5. recomputes the paper P&L from the logged weights with the backtest engine.

The log is append-only: targets are never rewritten after the fact, so the paper record
cannot be improved by later data revisions. Nothing here places real orders.
"""
from __future__ import annotations

import datetime as dt
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest.engine import run_backtest
from .config import Config
from .data.store import MarketData, load_etfs
from .portfolio.construct import build_optimised
from .research.evaluate import composite
from .research.stats import perf_stats
from .signals.library import compute_all

log = logging.getLogger(__name__)


def completed_signal_dates(dates: pd.DatetimeIndex, today: dt.date, rule: str = "W-FRI") -> pd.DatetimeIndex:
    """Last trading day of each week, keeping only weeks that are over as of `today`
    (so a mid-week run can never treat a partial week as a signal date)."""
    last = pd.Series(dates, index=dates).resample(rule).last().dropna()
    week_end = last.index.date                      # the Friday that closes each bucket
    return pd.DatetimeIndex(last.values[[today > w for w in week_end]])


def drift(target: pd.Series, returns: pd.DataFrame) -> pd.Series:
    """Weights after holding `target` through the rows of `returns` (as the backtester does)."""
    w = target.astype(float).copy()
    for _, r in returns.reindex(columns=w.index).fillna(0.0).iterrows():
        w = w * (1 + r) / (1 + float(w @ r))
    return w


def stop_status(nav: pd.Series, rerun_nav: pd.Series | None, cfg: Config) -> dict:
    """Check the pre-set stop rules. `nav` is the paper NAV (starting capital = 1);
    `rerun_nav` is the NAV of the same process re-run today from the first logged book."""
    high = np.maximum(nav.cummax(), 1.0)                    # the starting capital counts as a high
    dd = float((nav / high - 1).min())
    out = {"worst_drawdown": dd, "drawdown_limit": -cfg.paper.max_drawdown, "reasons": []}
    if dd <= -cfg.paper.max_drawdown:
        out["reasons"].append(f"drawdown {dd:.1%} reached the {-cfg.paper.max_drawdown:.0%} limit")
    if rerun_nav is not None:
        gap = float(nav.iloc[-1] - rerun_nav.iloc[-1])
        out.update({"backtest_gap": gap, "gap_limit": cfg.paper.max_backtest_gap})
        if abs(gap) > cfg.paper.max_backtest_gap:
            out["reasons"].append(f"paper return differs from the re-run backtest by {gap:+.1%} "
                                  f"(limit {cfg.paper.max_backtest_gap:.0%})")
    out["stop"] = bool(out["reasons"])
    return out


def paper_dir(cfg: Config) -> Path:
    return cfg.path("paper") / Path(cfg.report_dir).name


def run_paper(cfg: Config, capital: float = 100_000.0, asof: str | None = None, dry_run: bool = False) -> dict:
    names = list(cfg.research.signals_override)
    if cfg.universe != "etfs" or not names:
        raise SystemExit("paper trading needs a fixed-signal ETF config, e.g. -c config/etf_momentum.yaml")
    today = pd.Timestamp(asof).date() if asof else dt.date.today()
    md: MarketData = load_etfs(cfg, live=True, before=today)
    lag = cfg.portfolio.exec_lag_days
    out = paper_dir(cfg)
    wpath, lpath = out / "target_weights.csv", out / "ledger.csv"
    logged = pd.read_csv(wpath, index_col=0, parse_dates=True) if wpath.exists() else pd.DataFrame()

    sig_dates = completed_signal_dates(md.dates, today, cfg.portfolio.rebalance)
    sig_dates = sig_dates[sig_dates >= pd.Timestamp(cfg.split.research_start)]
    raws = compute_all(md, names)
    seeded = logged.empty
    if seeded:
        # First run: follow the backtest path up to now so the starting book matches it.
        z = composite(raws, names, md, cfg, sig_dates)
        new = build_optimised(z, md, cfg).iloc[[-1]]
    else:
        todo = sig_dates[sig_dates > logged.index[-1]]
        if len(todo) == 0:
            new = pd.DataFrame()
        else:
            z = composite(raws, names, md, cfg, todo)
            new = build_optimised(z, md, cfg, w_init=logged.iloc[-1])

    res = {"today": today, "data_through": md.dates[-1], "dir": out, "new_dates": list(new.index), "seeded": seeded}
    all_w = pd.concat([logged.reindex(columns=md.tickers).fillna(0.0), new]) if len(new) else \
        logged.reindex(columns=md.tickers).fillna(0.0)
    if all_w.empty:
        return res

    # ---- order sheet for the latest target
    d = all_w.index[-1]
    target = all_w.iloc[-1]
    pos = md.dates.get_loc(d)
    if len(all_w) > 1:
        prev_d = all_w.index[-2]
        held_from = md.dates.get_loc(prev_d) + lag            # previous book traded at this close
        current = drift(all_w.iloc[-2], md.returns.iloc[held_from + 1 : pos + 1])
    else:
        current = pd.Series(0.0, index=target.index)
    px = md.close.iloc[pos]
    orders = pd.DataFrame({"group": md.sectors, "current_w": current, "target_w": target})
    orders["trade_w"] = orders["target_w"] - orders["current_w"]
    orders["trade_usd"] = orders["trade_w"] * capital
    orders["last_close"] = px
    orders["trade_shares"] = (orders["trade_usd"] / px).round().astype("Int64")
    orders["target_usd"] = orders["target_w"] * capital
    orders = orders[(orders["target_w"].abs() > 1e-6) | (orders["current_w"].abs() > 1e-6)]
    orders = orders.sort_values("target_w", ascending=False)
    traded = float(orders["trade_w"].abs().sum())
    trade_day = md.dates[pos + lag] if pos + lag < len(md.dates) else None
    res.update({"signal_date": d, "orders": orders, "traded": traded,
                "est_cost_usd": traded * capital * cfg.costs.cost_bps / 1e4,
                "trade_day": trade_day, "long": float(target[target > 0].sum()),
                "short": float(target[target < 0].sum()), "n_positions": int((target != 0).sum())})

    # ---- paper P&L from logged targets only
    if len(all_w) and md.dates.get_loc(all_w.index[0]) + lag < len(md.dates) - 1:
        bt = run_backtest("paper", all_w, md, cfg)
        res["nav"] = (1 + bt.net).cumprod().rename("nav")
        res["pnl"] = {"since": bt.net.index[0], "days": len(bt.net), "net_return": float(res["nav"].iloc[-1] - 1),
                      **{k: v for k, v in perf_stats(bt.net).items() if k in ("ann_vol", "sharpe", "max_drawdown")}}
        rerun_nav = None
        if len(all_w) > 1:
            # Same process re-run on today's data from the first logged book. Any gap to the
            # paper NAV comes from revised prices or a changed process, never from luck.
            zc = composite(raws, names, md, cfg, all_w.index[1:])
            rerun = pd.concat([all_w.iloc[[0]], build_optimised(zc, md, cfg, w_init=all_w.iloc[0])])
            rerun_nav = (1 + run_backtest("rerun", rerun, md, cfg).net).cumprod()
        res["stop"] = stop_status(res["nav"], rerun_nav, cfg)

    if not dry_run:
        out.mkdir(parents=True, exist_ok=True)
        if len(new):
            all_w.loc[:, (all_w != 0).any()].to_csv(wpath)
            rows = pd.DataFrame({
                "signal_date": [x.date() for x in new.index],
                "logged_on": today,
                "seeded_from_backtest": seeded,
                # a target logged after its trade day could not really have been traded on time
                "late": [md.dates.get_loc(x) + lag < len(md.dates) and md.dates[md.dates.get_loc(x) + lag].date() < today
                         for x in new.index],
                "gross": new.abs().sum(axis=1).round(4).values,
                "n_positions": (new != 0).sum(axis=1).values,
            })
            rows.to_csv(lpath, mode="a", header=not lpath.exists(), index=False)
            orders.round(6).to_csv(out / f"orders_{d.date()}.csv")
        if "nav" in res:
            res["nav"].to_csv(out / "nav.csv")
    return res


def print_paper(res: dict, capital: float) -> None:
    print(f"today {res['today']}   prices through {res['data_through'].date()}   log: {res['dir']}")
    if "orders" not in res:
        print("no completed signal week yet - nothing to do")
        return
    if not res["new_dates"]:
        print(f"no new signal week since {res['signal_date'].date()}; showing the current book")
    elif res["seeded"]:
        print("first run: starting book seeded from the backtest path")
    td = res["trade_day"].date() if res["trade_day"] is not None else "next trading day"
    print(f"\nsignal date {res['signal_date'].date()}  ->  trade at the close of {td}")
    print(f"long {res['long']:.1%}  short {res['short']:.1%}  positions {res['n_positions']}  "
          f"to trade {res['traded']:.1%} of capital  est. cost ${res['est_cost_usd']:,.0f} on ${capital:,.0f}\n")
    o = res["orders"].copy()
    for c in ("current_w", "target_w", "trade_w"):
        o[c] = o[c].map("{:+.2%}".format)
    for c in ("trade_usd", "target_usd"):
        o[c] = o[c].map("{:+,.0f}".format)
    o["last_close"] = o["last_close"].map("{:.2f}".format)
    print(o[["group", "current_w", "target_w", "trade_w", "trade_usd", "trade_shares", "last_close"]].to_string())
    if "pnl" in res:
        p = res["pnl"]
        print(f"\npaper P&L since {p['since'].date()} ({p['days']} trading days): {p['net_return']:+.2%} net")
    else:
        print("\npaper P&L: starts accruing the day after the first trade")
    s = res.get("stop")
    if s:
        gap = f"   gap to re-run backtest {s['backtest_gap']:+.2%} (limit {s['gap_limit']:.0%})" if "backtest_gap" in s else ""
        print(f"stop rules: worst drawdown {s['worst_drawdown']:.1%} (limit {s['drawdown_limit']:.0%}){gap}"
              f"   ->  {'STOP' if s['stop'] else 'ok'}")
        if s["stop"]:
            print("\n*** STOP RULE TRIGGERED: " + "; ".join(s["reasons"]) + ". ***")
            print("*** Stop trading this book and review before doing anything else. ***")
