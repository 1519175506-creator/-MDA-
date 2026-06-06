"""Stock-period alignment for MD&A vs market narrative sources."""

from __future__ import annotations

from datetime import timedelta
import os
from pathlib import Path
import pandas as pd

from interactive_factor.config import (
    GUBA_MAX_POSTS_PER_WINDOW,
    MIN_QUESTIONS_PERIOD,
    NARRATIVE_WINDOW_DAYS,
    NARRATIVE_YEAR_END,
    NARRATIVE_YEAR_START,
    RANDOM_SEED,
    THESIS_RAW_DATA_ROOT,
)
from interactive_factor.scode import normalize_scode

__all__ = [
    "normalize_scode",
    "alignment_spec_dict",
    "filter_anatime_years",
    "months_in_window",
    "window_bounds",
]


def window_bounds(anatime: pd.Timestamp, *, window_days: int = NARRATIVE_WINDOW_DAYS) -> tuple[pd.Timestamp, pd.Timestamp]:
    end = pd.Timestamp(anatime).normalize()
    start = end - timedelta(days=int(window_days))
    return start, end


def months_in_window(start: pd.Timestamp, end: pd.Timestamp) -> list[str]:
    """Calendar months (YYYY-MM) overlapping [start, end] inclusive."""
    cur = pd.Timestamp(start).to_period("M")
    last = pd.Timestamp(end).to_period("M")
    out: list[str] = []
    while cur <= last:
        out.append(str(cur))
        cur = cur + 1
    return out


def alignment_spec_dict() -> dict[str, Any]:
    from interactive_factor.exchange import exchange_routing_spec

    universe = load_universe_scodes()
    return {
        "primary_key": ["scode", "anatime"],
        "window": f"[anatime - {NARRATIVE_WINDOW_DAYS} days, anatime]",
        "sample_years": [NARRATIVE_YEAR_START, NARRATIVE_YEAR_END],
        "min_questions_period": MIN_QUESTIONS_PERIOD,
        "guba_max_posts_per_window": GUBA_MAX_POSTS_PER_WINDOW,
        "random_seed": RANDOM_SEED,
        "thesis_raw_data_root": str(THESIS_RAW_DATA_ROOT),
        "universe_source": "THESIS_UNIVERSE_CSV" if universe else "mda_interactive_intersection",
        "universe_size": len(universe) if universe else None,
        "universe_note": "MVP: MD&A rows in sample years intersect stocks with monthly interactive panel; optional THESIS_UNIVERSE_CSV for HS300/CSI500",
        "exchange_routing": exchange_routing_spec(),
        "interactive_predictions": "merged_predictions.parquet (SZSE-filtered + SSE HS300 e互动)",
    }


def load_universe_scodes(path: Path | str | None = None) -> set[str] | None:
    """Optional component-stock list (one scode per line or CSV with scode column)."""
    p = path or os.environ.get("THESIS_UNIVERSE_CSV", "")
    if not p:
        return None
    fp = Path(p).expanduser().resolve()
    if not fp.is_file():
        return None
    if fp.suffix.lower() == ".csv":
        df = pd.read_csv(fp)
        col = "scode" if "scode" in df.columns else df.columns[0]
        return {s for s in (normalize_scode(x) for x in df[col]) if s}
    lines = fp.read_text(encoding="utf-8", errors="ignore").splitlines()
    return {s for s in (normalize_scode(x.strip()) for x in lines if x.strip()) if s}


def filter_by_universe(df: pd.DataFrame, *, scode_col: str = "scode") -> pd.DataFrame:
    universe = load_universe_scodes()
    if universe is None or df.empty or scode_col not in df.columns:
        return df
    out = df.copy()
    out[scode_col] = out[scode_col].map(normalize_scode)
    return out.loc[out[scode_col].isin(universe)].copy()


def filter_mda_sample_years(df: pd.DataFrame, *, year_col: str = "year") -> pd.DataFrame:
    if df.empty or year_col not in df.columns:
        return df
    y = pd.to_numeric(df[year_col], errors="coerce")
    return df.loc[(y >= NARRATIVE_YEAR_START) & (y <= NARRATIVE_YEAR_END)].copy()


def filter_anatime_years(
    df: pd.DataFrame,
    *,
    year_start: int = NARRATIVE_YEAR_START,
    year_end: int = NARRATIVE_YEAR_END,
    anatime_col: str = "anatime",
) -> pd.DataFrame:
    """Keep rows whose anatime calendar year falls in [year_start, year_end]."""
    if df.empty or anatime_col not in df.columns:
        return df
    out = df.copy()
    out[anatime_col] = pd.to_datetime(out[anatime_col], errors="coerce")
    y = out[anatime_col].dt.year
    return out.loc[(y >= int(year_start)) & (y <= int(year_end))].copy()
