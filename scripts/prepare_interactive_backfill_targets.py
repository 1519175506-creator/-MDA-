#!/usr/bin/env python3
"""Build interactive backfill targets from missing (scode, anatime) windows.

Input:
  artifacts/interactive_missing_windows_vs_scope_2015_2024.csv

Outputs (under artifacts/ by default):
  - interactive_backfill_stock_windows.csv
  - interactive_backfill_sse_stock_windows.csv
  - interactive_backfill_szse_stock_windows.csv
  - interactive_backfill_sse_codes.txt
  - interactive_backfill_szse_codes.txt
  - interactive_backfill_summary.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def normalize_scode(val: object) -> str | None:
    if val is None:
        return None
    s = str(val).strip().upper()
    if not s:
        return None
    for prefix in ("SH.", "SZ.", "SSE.", "SZSE."):
        if s.startswith(prefix):
            s = s[len(prefix) :]
    digits = "".join(ch for ch in s if ch.isdigit())
    if not digits:
        return None
    return digits[-6:].zfill(6)


def exchange_of(scode: str) -> str:
    return "sse" if scode.startswith(("6", "9")) else "szse"


def build_targets(missing_path: Path, out_dir: Path) -> dict[str, str | int]:
    df = pd.read_csv(missing_path, low_memory=False)
    need_cols = {"scode", "anatime"}
    miss = need_cols - set(df.columns)
    if miss:
        raise ValueError(f"missing required columns: {sorted(miss)}")

    work = df.copy()
    work["scode"] = work["scode"].map(normalize_scode)
    work["anatime"] = pd.to_datetime(work["anatime"], errors="coerce")
    work = work.dropna(subset=["scode", "anatime"]).copy()
    work["scode"] = work["scode"].astype(str)
    work["exchange"] = work["scode"].map(exchange_of)
    work["window_start"] = work["anatime"] - pd.to_timedelta(90, unit="D")

    # stock-level crawl plan: one row per stock with min/max date boundaries
    by_stock = (
        work.groupby(["exchange", "scode"], as_index=False)
        .agg(
            missing_windows=("anatime", "size"),
            window_start_min=("window_start", "min"),
            window_end_max=("anatime", "max"),
            first_missing_anatime=("anatime", "min"),
            last_missing_anatime=("anatime", "max"),
        )
        .sort_values(["exchange", "missing_windows", "scode"], ascending=[True, False, True])
    )
    by_stock["fetch_start"] = by_stock["window_start_min"].dt.strftime("%Y-%m-%d")
    by_stock["fetch_end"] = by_stock["window_end_max"].dt.strftime("%Y-%m-%d")
    by_stock["first_missing_anatime"] = by_stock["first_missing_anatime"].dt.strftime("%Y-%m-%d")
    by_stock["last_missing_anatime"] = by_stock["last_missing_anatime"].dt.strftime("%Y-%m-%d")
    by_stock = by_stock.drop(columns=["window_start_min", "window_end_max"])

    out_dir.mkdir(parents=True, exist_ok=True)
    all_csv = out_dir / "interactive_backfill_stock_windows.csv"
    sse_csv = out_dir / "interactive_backfill_sse_stock_windows.csv"
    szse_csv = out_dir / "interactive_backfill_szse_stock_windows.csv"
    sse_codes = out_dir / "interactive_backfill_sse_codes.txt"
    szse_codes = out_dir / "interactive_backfill_szse_codes.txt"
    summary_json = out_dir / "interactive_backfill_summary.json"

    by_stock.to_csv(all_csv, index=False, encoding="utf-8-sig")
    by_stock.loc[by_stock["exchange"] == "sse"].to_csv(sse_csv, index=False, encoding="utf-8-sig")
    by_stock.loc[by_stock["exchange"] == "szse"].to_csv(szse_csv, index=False, encoding="utf-8-sig")

    sse_list = sorted(by_stock.loc[by_stock["exchange"] == "sse", "scode"].dropna().astype(str).unique().tolist())
    szse_list = sorted(by_stock.loc[by_stock["exchange"] == "szse", "scode"].dropna().astype(str).unique().tolist())
    sse_codes.write_text("\n".join(sse_list) + ("\n" if sse_list else ""), encoding="utf-8")
    szse_codes.write_text("\n".join(szse_list) + ("\n" if szse_list else ""), encoding="utf-8")

    summary = {
        "missing_rows_input": int(len(work)),
        "stocks_total": int(by_stock["scode"].nunique()),
        "stocks_sse": int((by_stock["exchange"] == "sse").sum()),
        "stocks_szse": int((by_stock["exchange"] == "szse").sum()),
        "outputs": {
            "stock_windows": str(all_csv),
            "sse_stock_windows": str(sse_csv),
            "szse_stock_windows": str(szse_csv),
            "sse_codes": str(sse_codes),
            "szse_codes": str(szse_codes),
        },
    }
    summary_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    summary["summary_json"] = str(summary_json)
    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prepare targeted interactive backfill stock/date ranges from missing windows")
    p.add_argument(
        "--missing-csv",
        type=str,
        default="artifacts/interactive_missing_windows_vs_scope_2015_2024.csv",
        help="CSV generated from scope - interactive key diff",
    )
    p.add_argument(
        "--out-dir",
        type=str,
        default="artifacts",
        help="Where to write backfill target files",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    summary = build_targets(Path(args.missing_csv), Path(args.out_dir))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

