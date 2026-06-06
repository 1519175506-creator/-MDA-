"""TuShare market data, HS300 PIT filter, and narrative-gap backtests."""

from interactive_factor.market.backtest_portfolio import run_portfolio_backtest
from interactive_factor.market.backtest_regression import run_regression_backtest
from interactive_factor.market.filter_panel import build_hs300_gap_panel
from interactive_factor.market.hs300_io import load_index_weight, membership_asof_batch
from interactive_factor.market.tushare_download import download_market_p0, download_market_p1

__all__ = [
    "build_hs300_gap_panel",
    "download_market_p0",
    "download_market_p1",
    "load_index_weight",
    "membership_asof_batch",
    "run_portfolio_backtest",
    "run_regression_backtest",
]
