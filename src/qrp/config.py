"""Central configuration. Every research choice that could be tuned lives here,
so that the number of degrees of freedom is visible and auditable."""
from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


@dataclass
class DataConfig:
    cache_dir: str = "data/cache"
    start: str = "2003-01-01"          # price history start (needs >=1y warm-up before research start)
    membership_url: str = (
        "https://raw.githubusercontent.com/fja05680/sp500/master/"
        "S%26P%20500%20Historical%20Components%20%26%20Changes%20(Updated).csv"
    )
    sectors_url: str = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    french_base: str = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
    batch_size: int = 100
    fundamentals: bool = False         # load SEC EDGAR point-in-time fundamentals (sp500 universe)
    # SEC asks automated clients to identify themselves; override with env QRP_SEC_USER_AGENT
    sec_user_agent: str = "qrp-research-client/0.1 (academic research script)"
    max_abs_daily_return: float = 0.80  # larger moves are treated as bad ticks and nulled
    # Tradable universe for universe="etfs": group -> tickers (fixed list, funds enter as they list)
    etf_groups: dict = field(default_factory=lambda: {
        "sector": ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY", "XLRE", "XLC"],
        "industry": ["IYR", "IBB", "SMH", "IYT", "IGV", "IYZ", "XBI", "XHB", "XME", "XRT", "XOP", "KBE",
                     "KRE", "ITB", "ITA", "IHI", "GDX", "OIH"],
        "style": ["IWB", "IWM", "IJH", "IWD", "IWF", "IWN", "IWO"],
    })


@dataclass
class SplitConfig:
    """Three-way temporal split. Selection uses *only* discovery.
    Validation confirms; holdout is reported once and never used for any choice."""
    research_start: str = "2005-01-01"
    discovery_end: str = "2014-12-31"
    validation_end: str = "2019-12-31"


@dataclass
class ResearchConfig:
    horizon_days: int = 21             # forward-return horizon for IC
    n_quantiles: int = 5
    min_history_days: int = 252
    min_names: int = 100
    winsor_z: float = 3.0
    sector_neutral: bool = True
    select_alpha: float = 0.05         # FDR level (Benjamini-Hochberg) on discovery IC t-stats
    max_pairwise_corr: float = 0.70    # drop redundant signals from the composite
    nw_lags: int = 6
    # If set, these signals are used as-is and NO selection is done on this universe
    # (for carrying a signal chosen on one dataset over to another).
    signals_override: list = field(default_factory=list)
    # If set, only these signals are computed and tested (the pre-registered family);
    # selection and the multiple-testing correction then run over this list alone.
    candidates: list = field(default_factory=list)


@dataclass
class PortfolioConfig:
    rebalance: str = "W-FRI"           # pandas offset alias; weekly rebalancing
    exec_lag_days: int = 1             # signal at close t -> trade at close t+lag
    risk_lookback_days: int = 504
    n_stat_factors: int = 10
    target_vol: float = 0.08           # annualised ex-ante volatility target
    gross_leverage: float = 2.0        # 100% long / 100% short
    max_weight: float = 0.015
    sector_bound: float = 0.02         # |net sector exposure|
    beta_bound: float = 0.02           # |net market beta|
    turnover_penalty_bps: float = 15.0  # optimizer's assumed one-way cost
    assumed_ic: float = 0.03           # Grinold: alpha = IC * vol * z


@dataclass
class CostConfig:
    cost_bps: float = 10.0             # one-way: half-spread + impact + commissions
    borrow_bps_annual: float = 50.0    # stock-loan fee on short notional


@dataclass
class PaperConfig:
    """Stop rules for paper trading. Fixed before the paper record began (2026-11-16)."""
    max_drawdown: float = 0.25         # stop if paper NAV falls this far below its high (or start)
    max_backtest_gap: float = 0.02     # stop if paper return differs from a re-run backtest by more


@dataclass
class Config:
    universe: str = "sp500"            # "sp500" (Yahoo, PIT membership) | "industries" (Ken French 49)
    data: DataConfig = field(default_factory=DataConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    paper: PaperConfig = field(default_factory=PaperConfig)
    research: ResearchConfig = field(default_factory=ResearchConfig)
    portfolio: PortfolioConfig = field(default_factory=PortfolioConfig)
    costs: CostConfig = field(default_factory=CostConfig)
    report_dir: str = "reports"

    def path(self, rel: str) -> Path:
        p = Path(rel)
        return p if p.is_absolute() else ROOT / p


def _merge(obj, overrides: dict):
    for f in fields(obj):
        if f.name not in overrides:
            continue
        cur = getattr(obj, f.name)
        if is_dataclass(cur):
            _merge(cur, overrides[f.name] or {})
        else:
            setattr(obj, f.name, overrides[f.name])
    unknown = set(overrides) - {f.name for f in fields(obj)}
    if unknown:
        raise KeyError(f"Unknown config keys: {sorted(unknown)}")


def load_config(path: str | Path | None = None) -> Config:
    cfg = Config()
    if path is not None:
        with open(path) as fh:
            _merge(cfg, yaml.safe_load(fh) or {})
    return cfg
