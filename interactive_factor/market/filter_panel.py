"""Filter narrative gap panel to HS300 point-in-time universe."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

import exchange_calendars as ec

from interactive_factor.config import ARTIFACTS_DIR, NARRATIVE_YEAR_END, NARRATIVE_YEAR_START
from interactive_factor.market.hs300_io import flag_hs300_pit, load_index_weight, weight_asof
from interactive_factor.narrative.align import normalize_scode


def _cutoff_ymd_from_anatime(anatime: pd.Timestamp, cal) -> int:
    end = pd.Timestamp(anatime).normalize()
    start = end.replace(day=1)
    sessions = cal.sessions_in_range(start, end)
    if len(sessions) == 0:
        return int(end.strftime("%Y%m%d"))
    return int(pd.Timestamp(sessions[-1]).strftime("%Y%m%d"))


def build_hs300_narrative_scope(
    mda_period: pd.DataFrame,
    interactive_period: pd.DataFrame,
    *,
    weight_df: pd.DataFrame | None = None,
    year_start: int = NARRATIVE_YEAR_START,
    year_end: int = NARRATIVE_YEAR_END,
) -> pd.DataFrame:
    """(scode, anatime) keys: MD&A ∩ interactive, sample years, HS300 PIT at month-end cutoff."""
    weight_df = weight_df if weight_df is not None else load_index_weight()
    mda = mda_period.copy()
    mda["scode"] = mda["scode"].map(normalize_scode)
    mda["anatime"] = pd.to_datetime(mda["anatime"])
    ip = interactive_period.copy()
    ip["scode"] = ip["scode"].map(normalize_scode)
    ip["anatime"] = pd.to_datetime(ip["anatime"])
    merged = mda.merge(ip[["scode", "anatime"]], on=["scode", "anatime"], how="inner")
    y = merged["anatime"].dt.year
    merged = merged.loc[(y >= year_start) & (y <= year_end)].copy()
    cal = ec.get_calendar("XSHG")
    merged["cutoff_ymd"] = [_cutoff_ymd_from_anatime(t, cal) for t in merged["anatime"]]
    merged["in_hs300_pit"] = flag_hs300_pit(merged, weight_df)
    scope = merged.loc[merged["in_hs300_pit"], ["scode", "anatime"]].drop_duplicates()
    return scope.reset_index(drop=True)


def build_hs300_gap_panel(
    gap_panel: pd.DataFrame | None = None,
    *,
    gap_path: Path | None = None,
    weight_path: Path | None = None,
    out_parquet: Path | None = None,
) -> pd.DataFrame:
    if gap_panel is None:
        gap_path = gap_path or (ARTIFACTS_DIR / "narrative_gap_panel.parquet")
        gap_panel = pd.read_parquet(gap_path)
    weight_df = load_index_weight(weight_path)
    df = gap_panel.copy()
    df["scode"] = df["scode"].map(normalize_scode)
    df = df.dropna(subset=["scode", "cutoff_ymd"])
    df["in_hs300_pit"] = flag_hs300_pit(df, weight_df)
    filtered = df.loc[df["in_hs300_pit"]].copy()
    weights: list[float] = []
    for row in filtered.itertuples(index=False):
        w = weight_asof(int(row.cutoff_ymd), weight_df)
        weights.append(float(w.get(row.scode, float("nan"))))
    filtered["hs300_weight"] = weights
    if out_parquet is None:
        out_parquet = ARTIFACTS_DIR / "narrative_gap_hs300.parquet"
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    filtered.to_parquet(out_parquet, index=False)
    qc = {
        "n_input": int(len(df)),
        "n_hs300_pit": int(len(filtered)),
        "n_stocks": int(filtered["scode"].nunique()) if not filtered.empty else 0,
        "anatime_min": str(filtered["anatime"].min()) if not filtered.empty else None,
        "anatime_max": str(filtered["anatime"].max()) if not filtered.empty else None,
        "pit_rule": "latest index_weight trade_date <= cutoff_ymd",
    }
    (ARTIFACTS_DIR / "narrative_gap_hs300_qc.json").write_text(
        json.dumps(qc, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return filtered
