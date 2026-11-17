"""Command line: `qrp ingest|run|signals|trend|paper [--config config/sp500.yaml]`."""
from __future__ import annotations

import argparse
import logging
import warnings


def main() -> None:
    ap = argparse.ArgumentParser(prog="qrp", description="Quant research platform on free market data")
    ap.add_argument("command", choices=["ingest", "run", "signals", "trend", "paper"])
    ap.add_argument("--config", "-c", default=None, help="YAML overrides (see config/)")
    ap.add_argument("--refresh", action="store_true", help="re-download cached data")
    ap.add_argument("--stress", action="store_true", help="also run stress tests on the optimised book")
    ap.add_argument("--capital", type=float, default=100_000.0, help="paper: notional capital for the order sheet")
    ap.add_argument("--asof", default=None, help="paper: pretend today is this date (YYYY-MM-DD)")
    ap.add_argument("--dry-run", action="store_true", help="paper: show orders without writing to the log")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    warnings.filterwarnings("ignore", category=RuntimeWarning)

    from .config import load_config
    cfg = load_config(args.config)

    if args.command == "ingest":
        from .data.store import ingest
        ingest(cfg, refresh=args.refresh)
    elif args.command == "signals":
        from .signals.library import REGISTRY
        for n, (_, doc) in REGISTRY.items():
            print(f"{n:16s} {doc}")
    elif args.command == "paper":
        from .paper import print_paper, run_paper
        print_paper(run_paper(cfg, args.capital, args.asof, args.dry_run), args.capital)
    elif args.command == "trend":
        from .trend import run_trend, save_trend, write_trend_report
        res = run_trend(cfg)
        save_trend(res, cfg)
        print(res["selection"].round(3).to_string())
        print(f"report: {write_trend_report(res, cfg)}")
    else:
        from .pipeline import run, save
        from .report.html import write_report
        res = run(cfg)
        save(res)
        if args.stress and "optimised" in res.backtests:
            from .pipeline import run_stress
            run_stress(res)
        path = write_report(res)
        if not res.stats.empty:
            cols = ["ann_return", "ann_vol", "sharpe", "gross_sharpe", "max_drawdown", "alpha_ann", "alpha_t", "turnover_ann"]
            print(res.stats[cols].round(3).to_string())
        print(f"report: {path}")
