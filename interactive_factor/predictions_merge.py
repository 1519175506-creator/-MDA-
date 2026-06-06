"""Merge SZSE and SSE interactive predictions with exchange routing."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from interactive_factor.exchange import (
    filter_predictions_by_exchange,
    interactive_exchange,
)


def merge_dual_exchange_predictions(
    szse_parquet: Path,
    sse_parquet: Path,
    out_parquet: Path,
    *,
    dedupe_on: str = "sample_id",
) -> dict[str, int | str]:
    """Keep SZSE-routed rows from szse file + SSE file; drop cross-listed SH rows from SZSE dump."""
    szse = pd.read_parquet(szse_parquet)
    sse = pd.read_parquet(sse_parquet)

    szse_f = filter_predictions_by_exchange(szse, "SZSE")
    sse_f = filter_predictions_by_exchange(sse, "SSE")

    if "exchange" not in szse_f.columns:
        szse_f = szse_f.copy()
        szse_f["exchange"] = "SZSE"
    if "exchange" not in sse_f.columns:
        sse_f = sse_f.copy()
        sse_f["exchange"] = "SSE"

    merged = pd.concat([szse_f, sse_f], ignore_index=True)
    n_before = len(merged)
    if dedupe_on in merged.columns:
        merged = merged.drop_duplicates(subset=[dedupe_on], keep="last")
    n_after = len(merged)

    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(out_parquet, index=False)

    sh_from_sse = int((merged["scode"].astype(str).str.zfill(6).str.startswith("6")).sum())
    sz_from_szse = int(
        merged["scode"].map(lambda x: interactive_exchange(str(x)) == "SZSE").sum()
    )

    summary = {
        "wrote": str(out_parquet),
        "szse_input_rows": int(len(szse)),
        "szse_kept_rows": int(len(szse_f)),
        "szse_dropped_sh_rows": int(len(szse) - len(szse_f)),
        "sse_input_rows": int(len(sse)),
        "sse_kept_rows": int(len(sse_f)),
        "merged_rows_before_dedupe": n_before,
        "merged_rows_after_dedupe": n_after,
        "dedupe_dropped": n_before - n_after,
        "merged_sh_like_rows": sh_from_sse,
        "merged_szse_routed_rows": sz_from_szse,
    }
    sidecar = out_parquet.with_suffix(".merge_summary.json")
    sidecar.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary
