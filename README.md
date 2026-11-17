# QRP — a quant research platform on free market data

Finds cross-sectional equity signals, tests whether they are real, builds risk-controlled
long/short portfolios from the survivors and reports honestly on the result.

```bash
uv sync
uv run qrp ingest                           # download + cache all data (~3 min, no API keys)
uv run qrp run -c config/industries.yaml    # survivorship-free universe
uv run qrp run -c config/sp500.yaml         # single stocks, price/volume signals
uv run qrp run -c config/sp500_fundamentals.yaml   # + SEC EDGAR fundamentals (first run downloads ~10 min)
uv run qrp run -c config/french_portfolios.yaml    # 124 survivorship-free portfolios
uv run qrp run -c config/etf_momentum.yaml --stress  # tradable ETF momentum book + stress tests
uv run qrp trend                            # cross-asset ETF trend following (time-series)
uv run qrp signals                          # list candidate signals
uv run pytest                               # look-ahead and engine integrity tests
```

Each run writes `reports/<universe>/report.html` plus CSV/parquet artefacts.

## Architecture

```
data/store.py        free sources -> parquet cache -> MarketData bundle
data/edgar.py        SEC XBRL company facts -> point-in-time fundamentals panels
signals/library.py   registry of candidate signals (sign fixed by published prior)
signals/fundamental.py  value, quality, accrual, investment and issuance signals
signals/transform.py universe mask, winsorised z-score, sector neutralisation
research/evaluate.py rank-IC, quantile spreads, FDR selection, equal-weight composite
research/stats.py    Newey-West, FF5+UMD regression, deflated Sharpe, block bootstrap
portfolio/construct.py  PCA risk model + convex optimiser; two naive baselines
backtest/engine.py   daily simulation: execution lag, drift, costs, borrow
research/robustness.py  cost / execution-lag sensitivity, per-decade, permutation placebo
trend.py             time-series trend following on ETFs (own signals + construction)
pipeline.py          orchestration;  report/html.py  self-contained report
config.py            every tunable choice in one place (YAML overrides in config/)
```

| Data | Source |
|---|---|
| Daily adjusted prices and volume | Yahoo Finance (`yfinance`) |
| Point-in-time S&P 500 membership | github.com/fja05680/sp500 |
| GICS sectors | Wikipedia |
| Point-in-time fundamentals, 2009+ | SEC EDGAR XBRL company facts |
| Stock splits | Yahoo Finance |
| FF5 + momentum factors, 49 industry portfolios | Ken French Data Library |

## Research protocol

1. **Candidates declared up front.** 18 price/volume and 9 fundamental signals, each oriented by its published sign.
2. **Three-way time split.** Selection uses the discovery window only; validation confirms;
   holdout is reported and never used for a choice.
3. **Multiple-testing control.** Benjamini-Hochberg at 5% on discovery IC t-stats, then
   redundant signals (correlation > 0.7) are dropped.
4. **No fitted weights.** Survivors are blended with equal weights.
5. **Realistic trading.** Signal at close *t*, trade at close *t+1*, 10 bp per unit traded,
   50 bp/yr borrow.
6. **Alpha is measured, not assumed.** Net returns are regressed on FF5 + momentum; the
   out-of-sample Sharpe gets a bootstrap interval and a deflated-Sharpe probability.

## Known limitations

- **Survivorship bias in the stock universe.** Yahoo drops most delisted tickers: only ~53%
  of 2005 index members have data. The report quantifies this. Treat stock-level results as
  optimistic; the industry universe is the clean cross-check.
- **Fundamentals cover current index members only by default.** The SEC's ticker-to-CIK file
  requires a User-Agent with contact details; without it the platform uses the CIKs Wikipedia
  lists for today's members. Set `QRP_SEC_USER_AGENT="Your Name you@example.com"` and delete
  `data/cache/edgar_facts.parquet` to fetch every priced ticker.
- Fundamentals use fiscal-year flows (no trailing-twelve-month roll) and non-dimensional share
  counts, which can be wrong for multi-class companies.
- Industry portfolios are not directly tradable; costs there are indicative.
- Sectors for delisted names are unknown and grouped as one bucket.

## Paper trading the ETF momentum book

```bash
uv run qrp paper -c config/etf_momentum.yaml --capital 100000
```

Run it once a week, on the weekend or before Monday's close. It downloads fresh prices, builds
the target book for the last completed week with the same optimiser as the backtest, prints an
order sheet (current drifted weights to target, in weights, dollars and shares) and updates
`paper/etf_momentum/`:

| File | Content |
|---|---|
| `target_weights.csv` | every logged target book, by signal date (append-only) |
| `ledger.csv` | when each book was logged, and whether it was logged too late to trade on time |
| `orders_<date>.csv` | the order sheet for that signal date |
| `nav.csv` | paper net asset value, computed from the logged books with the backtest engine |

Trades are assumed to fill at the close of the first trading day after the signal date, at the
configured cost. Weeks you skip are back-filled on the next run and flagged `late`. Use
`--dry-run` to preview without logging and `--asof YYYY-MM-DD` to pretend it is another day.
Nothing places real orders.

### Stop rules

Fixed on 2026-11-16, before the paper record had a single day of P&L. Every run checks them
and prints `STOP RULE TRIGGERED` if either is met:

1. **Drawdown.** Stop if the paper NAV falls 25% below its high (the starting capital counts
   as a high). The backtest's worst drawdown was 28% (2001-2012) and 16% in the clean
   2013-2026 test, so 25% means the book is behaving worse than almost all of its history.
2. **Gap to the backtest.** Each run re-runs the same process on today's data from the first
   logged book. Stop if the paper return differs from that re-run by more than 2 percentage
   points: the gap can only come from revised prices or a changed process, so a large one
   means the record or the code can no longer be trusted.

A triggered rule means stop and review; it is not cleared by the NAV recovering. The limits
live in `PaperConfig` (`paper:` in the YAML) and should not be loosened after the fact.

What the paper record cannot do: at a Sharpe ratio near 0.5, a year of results cannot show
whether the momentum premium is real. It shows whether the process runs as backtested.

### Weekly schedule

`scripts/paper_weekly.ps1` runs the command and appends the output to
`paper/etf_momentum/runs.log`. It is registered as the Windows scheduled task
`QRP paper trading (weekly)`, Saturdays at 09:00, and runs at the next opportunity if the
machine was off. Remove it with
`Unregister-ScheduledTask -TaskName "QRP paper trading (weekly)"`.

## Pre-registered study: post-earnings drift

`config/sp500_pead.yaml` holds the full protocol: two signals (`sue`, `rev_surprise`), their
sign, the data rules, the split and the pass rule. It was committed on 2026-11-16 before either
signal had been computed against returns, and the study is run once:

```bash
uv run qrp run -c config/sp500_pead.yaml --stress
```

`research.candidates` restricts the tested family, so the multiple-testing correction covers
exactly the signals named in advance.

## Adding a signal

```python
@signal("my_signal", "what it is and the paper that motivates its sign")
def my_signal(md):            # md: MarketData; row t may use data up to close t only
    return md.prices / md.prices.rolling(100).mean()
```

`tests/test_integrity.py` automatically checks every registered signal for look-ahead.
Each added signal raises the multiple-testing bar for all the others.

## Findings so far

| Study | Selected on discovery | Out-of-sample net Sharpe | Alpha vs FF5 + momentum |
|---|---|---|---|
| S&P 500, price/volume | none | - | - |
| S&P 500 + EDGAR fundamentals | small size (survivorship artefact) | 0.25 | t = 1.6 |
| 49 industries | 6 momentum-type | 0.23 | t = 0.7 |
| 124 French portfolios | 6 momentum-type | 0.25 | t = 0.6 |
| ETF trend following | none | - | - |
| **ETF momentum (signals fixed in advance)** | not applicable | **0.48** (2013-2026) | t = 0.8 |
| S&P 500 post-earnings drift (pre-registered, 2 signals) | none | - | - |

No study has produced statistically meaningful alpha.

The post-earnings drift study (`config/sp500_pead.yaml`, run once on 2026-11-16) is a null
result. The mean rank IC is positive in all three periods for both signals but far too small
to pass: on discovery, revenue surprise 0.018 (t = 1.5, p = 0.07) and earnings surprise 0.005
(t = 0.7); in the holdout both are below 0.005. No portfolio was built. The handicaps named
in the protocol (signal starts at the SEC filing, weeks after the announcement; large-cap
universe) are the likely reason, and no variants will be tried on this data.

The one usable result is the **ETF momentum book** (`config/etf_momentum.yaml`): three momentum
signals chosen on Ken French industry data up to 2012, applied unchanged to 36 tradable sector,
industry and style ETFs. From 2013 it earns 4.8%/yr at 10% volatility net of costs with about
2.8x annual turnover. It is a harvest of the momentum premium (loading 0.38 on the momentum
factor), not alpha, and its Sharpe confidence interval is wide (0.02 to 0.98). The consistent positive result is that
optimised construction (risk model + turnover control) beats naive long/short books after costs.
