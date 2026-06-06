#!/usr/bin/env python3
"""Export PIT-aligned SSE missing-stock audit and refresh scope-interactive diff CSV.

Outputs (under artifacts/ by default):
  - diagnostics/sse_pit_missing_by_stock_2016_2019.csv
  - diagnostics/sse_pit_missing_by_year_2016_2019.csv
  - sse_backfill_pit_2016_2019_codes.txt
  - interactive_missing_windows_vs_scope_2015_2024.csv (refreshed)
  - diagnostics/sse_pit_backfill_baseline.json (before backfill QC snapshot)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from interactive_factor.config import ARTIFACTS_DIR, SSE_DATA_DIR
from interactive_factor.exchange import interactive_exchange, load_hs300_sse_scodes
from interactive_factor.narrative.align import months_in_window, window_bounds
from interactive_factor.scode import normalize_scode


def _csv_status(scode: str, sse_dir: Path) -> str:
    p = sse_dir / f"SH.{scode}.csv"
    if not p.is_file():
        return "no_csv"
    if p.stat().st_size < 200:
        return "empty_csv"
    return "has_csv"


def _panel_nq_in_window(
    scode: str,
    anatime: pd.Timestamp,
    monthly_panel: pd.DataFrame,
    *,
    window_days: int = 90,
) -> float:
    start, end = window_bounds(anatime, window_days=window_days)
    months = months_in_window(start, end)
    sub = monthly_panel.loc[
        (monthly_panel["scode"] == scode) & (monthly_panel["year_month"].isin(months))
    ]
    if sub.empty:
        return 0.0
    return float(sub["n_questions"].sum())


def build_missing_windows(
    scope: pd.DataFrame,
    interactive: pd.DataFrame,
) -> pd.DataFrame:
    scope = scope.copy()
    interactive = interactive.copy()
    scope["scode6"] = scope["scode"].map(normalize_scode)
    interactive["scode6"] = interactive["scode"].map(normalize_scode)
    scope["anatime"] = pd.to_datetime(scope["anatime"], errors="coerce")
    interactive["anatime"] = pd.to_datetime(interactive["anatime"], errors="coerce")
    scope = scope.dropna(subset=["scode6", "anatime"])
    interactive = interactive.dropna(subset=["scode6", "anatime"])

    scope["anatime_str"] = scope["anatime"].dt.strftime("%Y-%m-%d")
    interactive["anatime_str"] = interactive["anatime"].dt.strftime("%Y-%m-%d")
    scope_keys = set(zip(scope["scode6"], scope["anatime_str"]))
    int_keys = set(zip(interactive["scode6"], interactive["anatime_str"]))
    missing_keys = scope_keys - int_keys

    rows: list[dict] = []
    for scode, anatime_str in missing_keys:
        hit = scope.loc[(scope["scode6"] == scode) & (scope["anatime_str"] == anatime_str)]
        if hit.empty:
            continue
        r = hit.iloc[0]
        rows.append(
            {
                "scode": scode,
                "anatime": anatime_str,
                "exchange": interactive_exchange(scode),
                "year": int(pd.Timestamp(anatime_str).year),
            }
        )
    return pd.DataFrame(rows)


def sse_year_summary(
    scope: pd.DataFrame,
    interactive: pd.DataFrame,
    pred_codes: set[str],
    *,
    year_start: int,
    year_end: int,
) -> pd.DataFrame:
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
        covered: list[str] = []
        missing: list[str] = []
        for sc in stocks:
            wins = [(sc, at) for at in s.loc[s["scode6"] == sc, "anatime"].dt.strftime("%Y-%m-%d")]
            if all(k in ikeys for k in wins):
                covered.append(sc)
            else:
                missing.append(sc)
        never = [sc for sc in missing if sc not in pred_codes]
        in_pred = [sc for sc in missing if sc in pred_codes]
        rows.append(
            {
                "year": year,
                "scope_stocks": len(stocks),
                "covered_stocks": len(covered),
                "missing_stocks": len(missing),
                "never_in_sse_pred": len(never),
                "in_pred_still_missing": len(in_pred),
            }
        )
    return pd.DataFrame(rows)


def sse_stock_detail(
    scope: pd.DataFrame,
    interactive: pd.DataFrame,
    missing: pd.DataFrame,
    pred_codes: set[str],
    infer_scope: set[str],
    monthly_panel: pd.DataFrame,
    sse_dir: Path,
    *,
    year_start: int,
    year_end: int,
) -> pd.DataFrame:
    scope = scope.copy()
    scope["scode6"] = scope["scode"].map(normalize_scode)
    scope["year"] = pd.to_datetime(scope["anatime"]).dt.year
    scope["ex"] = scope["scode6"].map(interactive_exchange)
    scope["anatime_str"] = pd.to_datetime(scope["anatime"]).dt.strftime("%Y-%m-%d")

    interactive_keys = set(
        zip(
            interactive["scode"].map(normalize_scode),
            pd.to_datetime(interactive["anatime"]).dt.strftime("%Y-%m-%d"),
        )
    )

    miss_sse = missing.loc[
        (missing["year"].between(year_start, year_end)) & (missing["exchange"] == "SSE")
    ].copy()
    if miss_sse.empty:
        return pd.DataFrame()

    mp = monthly_panel.copy()
    mp["scode"] = mp["scode"].map(normalize_scode)

    rows: list[dict] = []
    for scode in sorted(miss_sse["scode"].unique()):
        sub = miss_sse.loc[miss_sse["scode"] == scode]
        years = sorted(sub["year"].unique())
        nq_vals: list[float] = []
        for _, r in sub.iterrows():
            nq = _panel_nq_in_window(scode, pd.Timestamp(r["anatime"]), mp)
            nq_vals.append(nq)
        rows.append(
            {
                "scode": scode,
                "years_missing": ",".join(str(y) for y in years),
                "n_missing_windows": int(len(sub)),
                "in_sse_pred": scode in pred_codes,
                "csv_status": _csv_status(scode, sse_dir),
                "infer_scope_hs300_sh": scode in infer_scope,
                "panel_nq_max_in_missing_windows": max(nq_vals) if nq_vals else 0.0,
                "panel_nq_min_in_missing_windows": min(nq_vals) if nq_vals else 0.0,
            }
        )
    return pd.DataFrame(rows)


def export_audit(
    art: Path,
    *,
    year_start: int = 2016,
    year_end: int = 2019,
    force_baseline: bool = False,
) -> dict:
    diag = art / "diagnostics"
    diag.mkdir(parents=True, exist_ok=True)

    scope_path = art / "mda_hs300_scope_2015_2024.parquet"
    interactive_path = art / "interactive_period_2015_2024.parquet"
    pred_path = art / "sse_predictions_hs300.parquet"
    panel_path = art / "monthly_factor_panel.parquet"

    scope = pd.read_parquet(scope_path)
    interactive = pd.read_parquet(interactive_path)
    pred_codes: set[str] = set()
    if pred_path.is_file():
        pred_codes = set(
            pd.read_parquet(pred_path, columns=["scode"])["scode"].map(normalize_scode).dropna()
        )
    monthly_panel = pd.read_parquet(panel_path) if panel_path.is_file() else pd.DataFrame()
    infer_scope = load_hs300_sse_scodes()

    missing = build_missing_windows(scope, interactive)
    missing_csv = art / "interactive_missing_windows_vs_scope_2015_2024.csv"
    missing.to_csv(missing_csv, index=False, encoding="utf-8-sig")

    by_year = sse_year_summary(
        scope, interactive, pred_codes, year_start=year_start, year_end=year_end
    )
    by_year_path = diag / f"sse_pit_missing_by_year_{year_start}_{year_end}.csv"
    by_year.to_csv(by_year_path, index=False, encoding="utf-8-sig")

    by_stock = sse_stock_detail(
        scope,
        interactive,
        missing,
        pred_codes,
        infer_scope,
        monthly_panel,
        SSE_DATA_DIR,
        year_start=year_start,
        year_end=year_end,
    )
    by_stock_path = diag / f"sse_pit_missing_by_stock_{year_start}_{year_end}.csv"
    by_stock.to_csv(by_stock_path, index=False, encoding="utf-8-sig")

    codes = sorted(by_stock["scode"].unique()) if not by_stock.empty else []
    codes_path = art / f"sse_backfill_pit_{year_start}_{year_end}_codes.txt"
    codes_path.write_text("\n".join(codes) + ("\n" if codes else ""), encoding="utf-8")
    # Legacy alias for 2016-2019 pipeline
    if year_start == 2016 and year_end == 2019:
        (art / "sse_backfill_pit_2016_2019_codes.txt").write_text(codes_path.read_text(encoding="utf-8"), encoding="utf-8")

    baseline = {
        "year_start": year_start,
        "year_end": year_end,
        "n_missing_windows_total": int(len(missing)),
        "n_sse_backfill_codes": len(codes),
        "n_never_in_sse_pred": int((~by_stock["in_sse_pred"]).sum()) if not by_stock.empty else 0,
        "n_in_pred_still_missing": int(by_stock["in_sse_pred"].sum()) if not by_stock.empty else 0,
        "by_year": by_year.to_dict(orient="records"),
        "outputs": {
            "missing_windows_csv": str(missing_csv),
            "by_year_csv": str(by_year_path),
            "by_stock_csv": str(by_stock_path),
            "codes_txt": str(codes_path),
        },
    }
    baseline_path = diag / f"sse_pit_backfill_baseline_{year_start}_{year_end}.json"
    if not baseline_path.is_file() or force_baseline:
        baseline_path.write_text(json.dumps(baseline, ensure_ascii=False, indent=2), encoding="utf-8")
        baseline["baseline_json"] = str(baseline_path)
    else:
        baseline["baseline_json"] = str(baseline_path)
        baseline["baseline_preserved"] = True
    return baseline


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export PIT SSE missing audit for backfill")
    p.add_argument("--artifacts-dir", type=str, default=str(ARTIFACTS_DIR))
    p.add_argument("--year-start", type=int, default=2016)
    p.add_argument("--year-end", type=int, default=2019)
    p.add_argument(
        "--force-baseline",
        action="store_true",
        help="Overwrite sse_pit_backfill_baseline.json even if it already exists",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    summary = export_audit(
        Path(args.artifacts_dir),
        year_start=int(args.year_start),
        year_end=int(args.year_end),
        force_baseline=bool(args.force_baseline),
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
