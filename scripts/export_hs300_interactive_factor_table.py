#!/usr/bin/env python3
"""Export HS300 interactive factor table (2015–2023 semi-annual, TuShare PIT, NaN-filled)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from interactive_factor.config import ARTIFACTS_DIR
from interactive_factor.export.hs300_factor_table import export_hs300_factor_table


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--monthly-panel", type=str, default=str(ARTIFACTS_DIR / "monthly_factor_panel.parquet"))
    ap.add_argument("--year-start", type=int, default=2015)
    ap.add_argument("--year-end", type=int, default=2023)
    ap.add_argument("--window-days", type=int, default=90)
    ap.add_argument("--min-questions", type=int, default=5)
    ap.add_argument("--weight", type=str, default="")
    ap.add_argument("--out", type=str, default="")
    ap.add_argument("--no-wide-sheet", action="store_true")
    args = ap.parse_args()

    df, csv_path, qc = export_hs300_factor_table(
        monthly_panel_path=Path(args.monthly_panel),
        year_start=args.year_start,
        year_end=args.year_end,
        window_days=args.window_days,
        min_questions=args.min_questions,
        weight_path=Path(args.weight) if args.weight else None,
        out_csv=Path(args.out) if args.out else None,
        write_wide_sheet=not args.no_wide_sheet,
    )
    print(
        json.dumps(
            {"rows": len(df), "wrote_csv": str(csv_path), "qc_path": str(csv_path.with_name(csv_path.stem + "_qc.json")), "qc": qc},
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
