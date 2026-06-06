#!/usr/bin/env python3
"""Download TuShare P0/P1 market data for HS300 narrative-gap backtest."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from interactive_factor.market.tushare_download import download_market_p0, download_market_p1


def main() -> int:
    p = argparse.ArgumentParser(description="Download TuShare market data (thesis backtest)")
    p.add_argument("--p1", action="store_true", help="Also download P1 (daily_basic, suspend, limits)")
    p.add_argument("--force", action="store_true", help="Re-download even if files exist")
    args = p.parse_args()
    out = {"p0": download_market_p0(force=args.force)}
    if args.p1:
        out["p1"] = download_market_p1(force=args.force)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
