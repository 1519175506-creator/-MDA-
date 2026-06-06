#!/usr/bin/env python3
"""Compare SSE PIT backfill before/after coverage (2016-2019)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from interactive_factor.config import ARTIFACTS_DIR
from interactive_factor.exchange import interactive_exchange
from interactive_factor.scode import normalize_scode


def coverage_by_year(
    scope: pd.DataFrame,
    interactive: pd.DataFrame,
    *,
    year_start: int,
    year_end: int,
) -> list[dict]:
    scope = scope.copy()
    interactive = interactive.copy()
    scope["scode6"] = scope["scode"].map(normalize_scode)
    scope["year"] = pd.to_datetime(scope["anatime"]).dt.year
    scope["ex"] = scope["scode6"].map(interactive_exchange)
    interactive["scode6"] = interactive["scode"].map(normalize_scode)
    interactive["anatime_str"] = pd.to_datetime(interactive["anatime"]).dt.strftime("%Y-%m-%d")
    ikeys = set(zip(interactive["scode6"], interactive["anatime_str"]))

    rows: list[dict] = []
    for year in range(year_start, year_end + 1):
        s = scope.loc[(scope["year"] == year) & (scope["ex"] == "SSE")]
        stocks = sorted(s["scode6"].unique())
        covered = 0
        for sc in stocks:
            wins = [(sc, at) for at in s.loc[s["scode6"] == sc, "anatime"].dt.strftime("%Y-%m-%d")]
            if all(k in ikeys for k in wins):
                covered += 1
        n = len(stocks)
        rows.append(
            {
                "year": year,
                "scope_stocks": n,
                "covered_stocks": covered,
                "missing_stocks": n - covered,
                "coverage_pct": round(100.0 * covered / n, 2) if n else 0.0,
            }
        )
    return rows


def main() -> int:
    p = argparse.ArgumentParser(description="SSE PIT backfill before/after QC")
    p.add_argument("--artifacts-dir", type=str, default=str(ARTIFACTS_DIR))
    p.add_argument("--year-start", type=int, default=2016)
    p.add_argument("--year-end", type=int, default=2019)
    p.add_argument(
        "--baseline-json",
        type=str,
        default="",
        help="Baseline QC snapshot (default: artifacts/diagnostics/sse_pit_backfill_baseline_{year_start}_{year_end}.json)",
    )
    args = p.parse_args()
    art = Path(args.artifacts_dir)

    baseline_path = Path(args.baseline_json) if args.baseline_json else (
        art / "diagnostics" / f"sse_pit_backfill_baseline_{int(args.year_start)}_{int(args.year_end)}.json"
    )
    if not baseline_path.is_file():
        raise SystemExit(f"baseline not found: {baseline_path}")

    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    scope = pd.read_parquet(art / "mda_hs300_scope_2015_2024.parquet")
    interactive = pd.read_parquet(art / "interactive_period_2015_2024.parquet")

    after = coverage_by_year(
        scope,
        interactive,
        year_start=int(args.year_start),
        year_end=int(args.year_end),
    )

    qc = {
        "year_start": int(args.year_start),
        "year_end": int(args.year_end),
        "baseline": baseline.get("by_year", []),
        "after": after,
        "interactive_period_rows": int(len(interactive)),
        "interactive_period_rows_before": int(baseline.get("interactive_period_rows_before", 0) or 0),
        "delta_interactive_period_rows": int(len(interactive))
        - int(baseline.get("interactive_period_rows_before", 0) or 0),
        "delta_covered_stocks": {},
    }
    base_map = {r["year"]: r for r in baseline.get("by_year", [])}
    for row in after:
        y = row["year"]
        b = base_map.get(y, {})
        qc["delta_covered_stocks"][y] = int(row["covered_stocks"]) - int(b.get("covered_stocks", 0))

    out_path = art / "diagnostics" / f"sse_pit_backfill_qc_{int(args.year_start)}_{int(args.year_end)}.json"
    out_path.write_text(json.dumps(qc, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(qc, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
