#!/usr/bin/env python3
"""Portfolio + regression backtest on narrative_gap_hs300 panel."""

from __future__ import annotations

import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from interactive_factor.market.backtest_portfolio import run_portfolio_backtest
from interactive_factor.market.backtest_regression import run_regression_backtest


def main() -> int:
    port = run_portfolio_backtest()
    reg = run_regression_backtest()
    print(json.dumps({"portfolio": port, "regression": reg}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
