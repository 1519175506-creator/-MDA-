"""Aggregate monthly interactive factors into MD&A report-period windows."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from tqdm import tqdm

from interactive_factor.config import (
    ARTIFACTS_DIR,
    MIN_QUESTIONS_PERIOD,
    NARRATIVE_WINDOW_DAYS,
)
from interactive_factor.narrative.align import months_in_window, normalize_scode, window_bounds


def build_interactive_period_panel(
    mda_period: pd.DataFrame,
    monthly_panel: pd.DataFrame,
    *,
    window_days: int = NARRATIVE_WINDOW_DAYS,
    min_questions: int = MIN_QUESTIONS_PERIOD,
    out_parquet: Path | None = None,
) -> pd.DataFrame:
    """For each (scode, anatime) in MD&A, aggregate factor_c over calendar months in the lookback window."""
    mp = monthly_panel.copy()
    mp["scode"] = mp["scode"].map(normalize_scode)
    mp = mp.dropna(subset=["scode"])
    mp["year_month"] = mp["year_month"].astype(str)

    factor_col = "factor_c_basic_minus_spec_soft"
    if factor_col not in mp.columns:
        raise ValueError(f"monthly panel missing {factor_col}")

    rows: list[dict] = []
    for rec in tqdm(mda_period.itertuples(index=False), total=len(mda_period), desc="interactive windows"):
        scode = normalize_scode(getattr(rec, "scode"))
        anatime = pd.Timestamp(getattr(rec, "anatime"))
        if scode is None:
            continue
        start, end = window_bounds(anatime, window_days=window_days)
        months = months_in_window(start, end)
        sub = mp.loc[(mp["scode"] == scode) & (mp["year_month"].isin(months))]
        n_q = float(sub["n_questions"].sum()) if not sub.empty else 0.0
        if n_q < min_questions:
            continue
        w = sub["n_questions"].astype(float)
        fc = sub[factor_col].astype(float)
        if w.sum() > 0:
            interactive_narrative = float((fc * w).sum() / w.sum())
        else:
            interactive_narrative = float("nan")
        rows.append(
            {
                "scode": scode,
                "anatime": anatime,
                "window_start": start,
                "window_end": end,
                "interactive_narrative": interactive_narrative,
                "interactive_n_questions": n_q,
                "interactive_months_hit": int(len(sub)),
            }
        )
    out = pd.DataFrame(rows)
    if out_parquet is None:
        out_parquet = ARTIFACTS_DIR / "interactive_period.parquet"
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_parquet, index=False)
    return out
