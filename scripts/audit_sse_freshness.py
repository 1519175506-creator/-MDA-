#!/usr/bin/env python3
"""Audit SSE e互动 CSV freshness (questionDate max per file)."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

from interactive_factor.config import SSE_DATA_DIR


def _parse_cn_datetime(series: pd.Series) -> pd.Series:
    s = series.astype(str).str.strip()
    s = s.str.replace(r"年|月", "-", regex=True).str.replace("日", " ", regex=False)
    return pd.to_datetime(s, errors="coerce")


def audit_sse(root: Path, *, sample: int = 0) -> dict:
    files = sorted(root.glob("SH.*.csv"))
    if sample > 0:
        files = files[:sample]
    max_dates: list[pd.Timestamp] = []
    stale_2024 = stale_2025 = fresh = 0
    per_stock: list[dict] = []
    for p in files:
        scode = p.stem.replace("SH.", "")
        try:
            df = pd.read_csv(p, usecols=["questionDate"], low_memory=False)
        except Exception:
            continue
        ts = _parse_cn_datetime(df["questionDate"])
        m = ts.max()
        if pd.isna(m):
            continue
        max_dates.append(m)
        row = {"scode": scode, "max_question_date": str(m), "rows": int(len(df))}
        per_stock.append(row)
        if m.year >= 2025:
            fresh += 1
        elif m.year >= 2024:
            stale_2025 += 1
        else:
            stale_2024 += 1
    s = pd.Series(max_dates)
    out = {
        "root": str(root),
        "n_files_scanned": len(files),
        "n_with_parseable_dates": len(s),
        "max_overall": str(s.max()) if len(s) else None,
        "median_max": str(s.median()) if len(s) else None,
        "p10_max": str(s.quantile(0.10)) if len(s) else None,
        "n_max_year_ge_2025": fresh,
        "n_max_year_2024": stale_2025,
        "n_max_year_le_2023": stale_2024,
        "needs_merge_crawl": stale_2024 + stale_2025,
    }
    if per_stock:
        worst = sorted(per_stock, key=lambda r: r["max_question_date"])[:10]
        best = sorted(per_stock, key=lambda r: r["max_question_date"], reverse=True)[:10]
        out["stalest_10"] = worst
        out["freshest_10"] = best
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=0, help="Scan first N files only (0=all)")
    ap.add_argument("--out", default="artifacts/diagnostics/sse_freshness_audit.json")
    args = ap.parse_args()
    root = SSE_DATA_DIR.resolve()
    report = audit_sse(root, sample=args.sample)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
