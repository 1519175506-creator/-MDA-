#!/usr/bin/env python3
"""Export semi-annual HS300 constituent pool (2010–2025)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from interactive_factor.config import ARTIFACTS_DIR
from interactive_factor.market.hs300_constituents import export_semiannual_constituents


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--year-start", type=int, default=2010)
    ap.add_argument("--year-end", type=int, default=2025)
    ap.add_argument("--out", type=str, default="")
    ap.add_argument("--no-matrix-fallback", action="store_true")
    args = ap.parse_args()

    df, path, qc = export_semiannual_constituents(
        year_start=args.year_start,
        year_end=args.year_end,
        out_csv=Path(args.out) if args.out else None,
        matrix_fallback=not args.no_matrix_fallback,
    )
    print(json.dumps({"rows": len(df), "wrote": str(path), "qc": qc}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
