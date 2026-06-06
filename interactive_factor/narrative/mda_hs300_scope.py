"""Build HS300 point-in-time MD&A scope table."""

from __future__ import annotations

import json
from pathlib import Path

import exchange_calendars as ec
import pandas as pd

from interactive_factor.config import ARTIFACTS_DIR, NARRATIVE_YEAR_END, NARRATIVE_YEAR_START
from interactive_factor.market.hs300_io import flag_hs300_pit, load_index_weight
from interactive_factor.narrative.align import normalize_scode


def _cutoff_ymd_from_anatime(anatime: pd.Timestamp, cal) -> int:
    end = pd.Timestamp(anatime).normalize()
    start = end.replace(day=1)
    sessions = cal.sessions_in_range(start, end)
    if len(sessions) == 0:
        return int(end.strftime("%Y%m%d"))
    return int(pd.Timestamp(sessions[-1]).strftime("%Y%m%d"))


def build_mda_hs300_scope(
    mda_period: pd.DataFrame | None = None,
    *,
    mda_path: Path | None = None,
    weight_path: Path | None = None,
    out_parquet: Path | None = None,
    out_qc_json: Path | None = None,
    year_start: int = NARRATIVE_YEAR_START,
    year_end: int = NARRATIVE_YEAR_END,
    reference_gap_path: Path | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Filter MD&A panel to HS300 PIT rows by report-month cutoff."""
    if mda_period is None:
        path = mda_path or (ARTIFACTS_DIR / "mda_period.parquet")
        mda_period = pd.read_parquet(path)
    weight_df = load_index_weight(weight_path)
    mda = mda_period.copy()
    mda["scode"] = mda["scode"].map(normalize_scode)
    mda["anatime"] = pd.to_datetime(mda["anatime"])
    mda = mda.dropna(subset=["scode", "anatime"]).copy()
    y = mda["anatime"].dt.year
    mda = mda.loc[(y >= int(year_start)) & (y <= int(year_end))].copy()

    cal = ec.get_calendar("XSHG")
    mda["cutoff_ymd"] = [_cutoff_ymd_from_anatime(t, cal) for t in mda["anatime"]]
    mda["in_hs300_pit"] = flag_hs300_pit(mda, weight_df)
    scoped = mda.loc[mda["in_hs300_pit"]].copy()
    scoped = scoped.drop_duplicates(subset=["scode", "anatime"], keep="first")

    if out_parquet is None:
        out_parquet = ARTIFACTS_DIR / "mda_hs300_scope.parquet"
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    scoped.to_parquet(out_parquet, index=False)

    by_year = (
        scoped.assign(year=scoped["anatime"].dt.year)
        .groupby("year")
        .size()
        .astype(int)
        .to_dict()
    )
    qc: dict[str, object] = {
        "year_start": int(year_start),
        "year_end": int(year_end),
        "n_rows": int(len(scoped)),
        "n_stocks": int(scoped["scode"].nunique()) if not scoped.empty else 0,
        "n_with_text_path": int(scoped["mda_text_path"].notna().sum()) if "mda_text_path" in scoped.columns else 0,
        "n_text_exists_true": int(scoped["mda_text_exists"].fillna(False).sum())
        if "mda_text_exists" in scoped.columns
        else 0,
        "rows_by_year": {str(k): int(v) for k, v in by_year.items()},
        "out_parquet": str(out_parquet),
    }

    ref_path = reference_gap_path or (ARTIFACTS_DIR / "narrative_gap_hs300.parquet")
    if ref_path.is_file():
        ref = pd.read_parquet(ref_path)[["scode", "anatime"]].drop_duplicates()
        ref["scode"] = ref["scode"].map(normalize_scode)
        ref["anatime"] = pd.to_datetime(ref["anatime"])
        merge = scoped[["scode", "anatime"]].merge(ref, on=["scode", "anatime"], how="inner")
        qc["n_overlap_with_narrative_gap_hs300"] = int(len(merge))

    if out_qc_json is None:
        out_qc_json = ARTIFACTS_DIR / "mda_hs300_scope_qc.json"
    out_qc_json.parent.mkdir(parents=True, exist_ok=True)
    out_qc_json.write_text(json.dumps(qc, ensure_ascii=False, indent=2), encoding="utf-8")

    return scoped, qc
