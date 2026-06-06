"""Semi-annual HS300 constituent pools (2010–2025) from TuShare and/or local matrix."""

from __future__ import annotations

import json
from pathlib import Path

import exchange_calendars as ec
import pandas as pd

from interactive_factor.config import ARTIFACTS_DIR, HS300_WEIGHT_DIR, THESIS_RAW_DATA_ROOT
from interactive_factor.export.hs300_factor_table import scode_to_exchange_ticker
from interactive_factor.market.hs300_io import load_index_weight, membership_asof, weight_asof, ts_code_to_scode
from interactive_factor.market.matrix_weight import build_index_weight_from_matrix
from interactive_factor.scode import normalize_scode


def semiannual_periods(year_start: int = 2010, year_end: int = 2025) -> list[tuple[str, pd.Timestamp]]:
    """Return [(period_label '2010-06', period_end Timestamp), ...]."""
    out: list[tuple[str, pd.Timestamp]] = []
    for year in range(int(year_start), int(year_end) + 1):
        out.append((f"{year}-06", pd.Timestamp(year, 6, 30)))
        out.append((f"{year}-12", pd.Timestamp(year, 12, 31)))
    return out


def _cutoff_ymd(period_end: pd.Timestamp, cal) -> int:
    end = pd.Timestamp(period_end).normalize()
    start = end.replace(day=1)
    sessions = cal.sessions_in_range(start, end)
    if len(sessions) == 0:
        return int(end.strftime("%Y%m%d"))
    return int(pd.Timestamp(sessions[-1]).strftime("%Y%m%d"))


def _matrix_members_for_period(period_label: str) -> set[str]:
    matrix_path = THESIS_RAW_DATA_ROOT / "HS300_Constituents" / "hs300_constituents_matrix.csv"
    if not matrix_path.is_file():
        return set()
    m = pd.read_csv(matrix_path)
    col = f"in_{period_label}"
    if col not in m.columns:
        return set()
    code_col = "品种代码" if "品种代码" in m.columns else m.columns[0]
    members = m.loc[pd.to_numeric(m[col], errors="coerce").fillna(0).astype(int) == 1, code_col]
    return {normalize_scode(str(x)) for x in members if normalize_scode(str(x))}


def build_semiannual_constituents(
    *,
    year_start: int = 2010,
    year_end: int = 2025,
    weight_df: pd.DataFrame | None = None,
    prefer_tushare: bool = True,
    matrix_fallback: bool = True,
) -> pd.DataFrame:
    """
    Long table: one row per (period, stock) in HS300 at semi-annual rebalance.

    Uses TuShare index_weight PIT at period-end cutoff when available; optional matrix
    fallback for earlier periods (flagged in `data_source`).
    """
    cal = ec.get_calendar("XSHG")
    if weight_df is None:
        try:
            weight_df = load_index_weight()
        except FileNotFoundError:
            weight_df = pd.DataFrame()

    tushare_min = (
        int(weight_df["trade_date"].min()) if not weight_df.empty and "trade_date" in weight_df.columns else None
    )

    rows: list[dict] = []
    for period_label, period_end in semiannual_periods(year_start, year_end):
        cutoff = _cutoff_ymd(period_end, cal)
        members: set[str] = set()
        source = ""
        weights = pd.Series(dtype=float)

        if prefer_tushare and not weight_df.empty and tushare_min is not None and cutoff >= tushare_min:
            members = membership_asof(cutoff, weight_df)
            if members:
                source = "tushare_index_weight"
                weights = weight_asof(cutoff, weight_df)

        if not members and matrix_fallback:
            members = _matrix_members_for_period(period_label)
            if members:
                source = "akshare_matrix_inclusion"

        for scode in sorted(members):
            if scode is None:
                continue
            rows.append(
                {
                    "period": period_label,
                    "period_end": period_end.normalize(),
                    "cutoff_ymd": cutoff,
                    "scode": scode_to_exchange_ticker(scode),
                    "weight": float(weights.get(scode, float("nan"))) if len(weights) else float("nan"),
                    "data_source": source,
                }
            )

    return pd.DataFrame(rows)


def export_semiannual_constituents(
    *,
    year_start: int = 2010,
    year_end: int = 2025,
    out_csv: Path | str | None = None,
    out_xlsx: Path | str | None = None,
    matrix_fallback: bool = True,
) -> tuple[pd.DataFrame, Path, dict]:
    art = ARTIFACTS_DIR
    art.mkdir(parents=True, exist_ok=True)
    out_csv = Path(out_csv or art / f"hs300_constituents_semiannual_{year_start}_{year_end}.csv")
    out_xlsx = Path(out_xlsx or out_csv.with_suffix(".xlsx"))

    df = build_semiannual_constituents(
        year_start=year_start,
        year_end=year_end,
        matrix_fallback=matrix_fallback,
    )
    if not df.empty and "weight" in df.columns:
        df["weight"] = pd.to_numeric(df["weight"], errors="coerce")

    df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    periods = semiannual_periods(year_start, year_end)
    by_period: list[dict] = []
    for pl, _ in periods:
        sub = df.loc[df["period"] == pl] if not df.empty else pd.DataFrame()
        by_period.append(
            {
                "period": pl,
                "n_members": int(len(sub)),
                "data_source": sub["data_source"].iloc[0] if len(sub) else None,
            }
        )

    qc = {
        "year_start": year_start,
        "year_end": year_end,
        "n_periods": len(periods),
        "n_rows": int(len(df)),
        "n_unique_tickers": int(df["scode"].nunique()) if not df.empty else 0,
        "by_period": by_period,
        "note_matrix": "akshare_matrix: inclusion-date rebuild; early periods under-count (~58 in 2010-06).",
        "note_tushare": "tushare_index_weight: ~300 members per period when local file has trade_date <= cutoff (API often from 2016-01).",
    }
    (out_csv.with_name(out_csv.stem + "_qc.json")).write_text(
        json.dumps(qc, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    if not df.empty:
        wide = df.pivot_table(index="scode", columns="period", values="weight", aggfunc="first")
        with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
            df.to_excel(writer, sheet_name="long", index=False)
            wide.reset_index().to_excel(writer, sheet_name="weight_wide", index=False)
    else:
        df.to_excel(out_xlsx, index=False)

    return df, out_csv, qc
