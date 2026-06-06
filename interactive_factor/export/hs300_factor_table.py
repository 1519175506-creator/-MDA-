"""Export HS300 PIT × fixed report-period interactive factor table (NaN-filled)."""

from __future__ import annotations

import json
from pathlib import Path

import exchange_calendars as ec
import pandas as pd

from interactive_factor.config import ARTIFACTS_DIR, MIN_QUESTIONS_PERIOD, NARRATIVE_WINDOW_DAYS
from interactive_factor.exchange import interactive_exchange
from interactive_factor.market.hs300_io import load_index_weight, membership_asof, weight_asof
from interactive_factor.narrative.align import months_in_window, window_bounds
from interactive_factor.scode import normalize_scode

FACTOR_COLS = (
    "factor_a_hard_share_basic",
    "factor_a_hard_share_basic_ex_invalid",
    "factor_b_mean_prob_basic",
    "factor_c_basic_minus_spec_soft",
)

NUMERIC_EXPORT_COLS = (
    "hs300_weight",
    "n_questions",
    *FACTOR_COLS,
)


def scode_to_exchange_ticker(scode: str | None) -> str | None:
    """Six-digit scode -> SH600000 / SZ000001 by listing exchange."""
    sc = normalize_scode(scode)
    if sc is None:
        return None
    ex = interactive_exchange(sc)
    if ex == "SSE":
        return f"SH{sc}"
    if ex == "SZSE":
        return f"SZ{sc}"
    return sc


def format_factor_export_table(df: pd.DataFrame) -> pd.DataFrame:
    """SH/SZ ticker in scode; factor columns as float (NaN if missing)."""
    if df.empty:
        return df
    out = df.copy()
    if "scode" in out.columns:
        out["scode"] = out["scode"].map(scode_to_exchange_ticker)
    for col in NUMERIC_EXPORT_COLS:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    if "cutoff_ymd" in out.columns:
        out["cutoff_ymd"] = pd.to_numeric(out["cutoff_ymd"], errors="coerce").astype("Int64")
    if "in_hs300_pit" in out.columns:
        out["in_hs300_pit"] = out["in_hs300_pit"].astype(bool)
    return out


def calendar_year_months(year_start: int = 2020, year_end: int = 2024) -> list[str]:
    """YYYY-MM strings from Jan year_start through Dec year_end."""
    out: list[str] = []
    for year in range(int(year_start), int(year_end) + 1):
        for month in range(1, 13):
            out.append(f"{year}-{month:02d}")
    return out


def _cutoff_ymd_from_year_month(year_month: str, cal) -> int:
    ym = str(year_month)
    year, month = int(ym[:4]), int(ym[5:7])
    end = pd.Timestamp(year, month, 1) + pd.offsets.MonthEnd(0)
    start = end.replace(day=1)
    sessions = cal.sessions_in_range(start, end)
    if len(sessions) == 0:
        return int(end.strftime("%Y%m%d"))
    return int(pd.Timestamp(sessions[-1]).strftime("%Y%m%d"))


def build_hs300_monthly_skeleton(
    year_months: list[str],
    weight_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """One row per (year_month, scode) for PIT HS300 members at month-end."""
    weight_df = weight_df if weight_df is not None else load_index_weight()
    cal = ec.get_calendar("XSHG")
    rows: list[dict] = []
    for ym in year_months:
        cutoff = _cutoff_ymd_from_year_month(ym, cal)
        members = membership_asof(cutoff, weight_df)
        if not members:
            continue
        w = weight_asof(cutoff, weight_df)
        for scode in sorted(members):
            rows.append(
                {
                    "year_month": ym,
                    "scode": scode,
                    "cutoff_ymd": cutoff,
                    "in_hs300_pit": True,
                    "hs300_weight": float(w.get(scode, float("nan"))),
                }
            )
    if not rows:
        return pd.DataFrame(
            columns=["year_month", "scode", "cutoff_ymd", "in_hs300_pit", "hs300_weight"]
        )
    return pd.DataFrame(rows)


def fixed_period_ends(year_start: int = 2015, year_end: int = 2023) -> list[pd.Timestamp]:
    """Semi-annual report ends: Jun 30 and Dec 31 for each year in range."""
    out: list[pd.Timestamp] = []
    for year in range(int(year_start), int(year_end) + 1):
        out.append(pd.Timestamp(year, 6, 30))
        out.append(pd.Timestamp(year, 12, 31))
    return out


def _cutoff_ymd_from_period_end(period_end: pd.Timestamp, cal) -> int:
    end = pd.Timestamp(period_end).normalize()
    start = end.replace(day=1)
    sessions = cal.sessions_in_range(start, end)
    if len(sessions) == 0:
        return int(end.strftime("%Y%m%d"))
    return int(pd.Timestamp(sessions[-1]).strftime("%Y%m%d"))


def build_hs300_skeleton(
    period_ends: list[pd.Timestamp],
    weight_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """One row per (period_end, scode) for PIT HS300 members; empty periods omitted."""
    weight_df = weight_df if weight_df is not None else load_index_weight()
    cal = ec.get_calendar("XSHG")
    rows: list[dict] = []
    for pe in period_ends:
        cutoff = _cutoff_ymd_from_period_end(pe, cal)
        members = membership_asof(cutoff, weight_df)
        if not members:
            continue
        w = weight_asof(cutoff, weight_df)
        for scode in sorted(members):
            rows.append(
                {
                    "period_end": pd.Timestamp(pe).normalize(),
                    "scode": scode,
                    "cutoff_ymd": cutoff,
                    "in_hs300_pit": True,
                    "hs300_weight": float(w.get(scode, float("nan"))),
                }
            )
    if not rows:
        return pd.DataFrame(
            columns=["period_end", "scode", "cutoff_ymd", "in_hs300_pit", "hs300_weight"]
        )
    return pd.DataFrame(rows)


def aggregate_factors_at_periods(
    monthly_panel: pd.DataFrame,
    period_ends: list[pd.Timestamp],
    *,
    window_days: int = NARRATIVE_WINDOW_DAYS,
    min_questions: int = MIN_QUESTIONS_PERIOD,
) -> pd.DataFrame:
    """Weighted monthly factors over [period_end - window_days, period_end] per scode."""
    mp = monthly_panel.copy()
    mp["scode"] = mp["scode"].map(normalize_scode)
    mp = mp.dropna(subset=["scode"])
    mp["year_month"] = mp["year_month"].astype(str)
    missing = [c for c in FACTOR_COLS if c not in mp.columns]
    if missing:
        raise ValueError(f"monthly panel missing columns: {missing}")

    rows: list[dict] = []
    for pe in period_ends:
        start, end = window_bounds(pe, window_days=window_days)
        months = set(months_in_window(start, end))
        sub = mp.loc[mp["year_month"].isin(months)]
        if sub.empty:
            continue
        for scode, g in sub.groupby("scode", sort=False):
            n_q = float(g["n_questions"].sum())
            months_hit = int(len(g))
            base = {
                "period_end": pd.Timestamp(pe).normalize(),
                "scode": scode,
                "n_questions": n_q,
                "interactive_months_hit": months_hit,
            }
            if n_q < min_questions:
                for col in FACTOR_COLS:
                    base[col] = float("nan")
                base["interactive_narrative"] = float("nan")
                rows.append(base)
                continue
            w = g["n_questions"].astype(float)
            wsum = w.sum()
            for col in FACTOR_COLS:
                base[col] = float((g[col].astype(float) * w).sum() / wsum) if wsum > 0 else float("nan")
            base["interactive_narrative"] = base["factor_c_basic_minus_spec_soft"]
            rows.append(base)

    if not rows:
        return pd.DataFrame(
            columns=["period_end", "scode", "n_questions", "interactive_months_hit", *FACTOR_COLS, "interactive_narrative"]
        )
    return pd.DataFrame(rows)


def _period_label(pe: pd.Timestamp) -> str:
    pe = pd.Timestamp(pe)
    half = "H1" if pe.month <= 6 else "H2"
    return f"{pe.year}{half}"


def export_hs300_factor_table(
    *,
    monthly_panel_path: Path | str,
    year_start: int = 2015,
    year_end: int = 2023,
    window_days: int = NARRATIVE_WINDOW_DAYS,
    min_questions: int = MIN_QUESTIONS_PERIOD,
    weight_path: Path | str | None = None,
    out_csv: Path | str | None = None,
    out_xlsx: Path | str | None = None,
    write_wide_sheet: bool = True,
) -> tuple[pd.DataFrame, Path, dict]:
    """Build skeleton, aggregate factors, merge with NaN fill; write CSV/XLSX and QC."""
    art = ARTIFACTS_DIR
    art.mkdir(parents=True, exist_ok=True)
    out_csv = Path(out_csv or art / f"hs300_interactive_factor_{year_start}_{year_end}.csv")
    out_xlsx = Path(out_xlsx or out_csv.with_suffix(".xlsx"))
    qc_path = out_csv.with_name(out_csv.stem + "_qc.json")

    mp = pd.read_parquet(Path(monthly_panel_path))
    period_ends = fixed_period_ends(year_start, year_end)
    weight_df = load_index_weight(Path(weight_path) if weight_path else None)

    skeleton = build_hs300_skeleton(period_ends, weight_df)
    factors = aggregate_factors_at_periods(
        mp, period_ends, window_days=window_days, min_questions=min_questions
    )

    if skeleton.empty:
        out = pd.DataFrame()
    else:
        out = skeleton.merge(factors, on=["period_end", "scode"], how="left")
        out["exchange"] = out["scode"].map(lambda s: interactive_exchange(s) if s else "UNKNOWN")
        out = format_factor_export_table(out)
        out = out.drop(columns=["exchange"], errors="ignore")

    out.to_csv(out_csv, index=False, encoding="utf-8-sig")

    if write_wide_sheet and not out.empty:
        wide = out.pivot_table(
            index="scode",
            columns="period_end",
            values="factor_c_basic_minus_spec_soft",
            aggfunc="first",
        )
        wide.columns = [_period_label(c) for c in wide.columns]
        with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
            out.to_excel(writer, sheet_name="long", index=False)
            wide.reset_index().to_excel(writer, sheet_name="factor_c_wide", index=False)
    else:
        out.to_excel(out_xlsx, index=False)

    qc = _build_qc(out, period_ends, skeleton, factors, year_start, year_end, window_days, min_questions)
    qc_path.write_text(json.dumps(qc, ensure_ascii=False, indent=2), encoding="utf-8")
    return out, out_csv, qc


def _build_qc(
    out: pd.DataFrame,
    period_ends: list[pd.Timestamp],
    skeleton: pd.DataFrame,
    factors: pd.DataFrame,
    year_start: int,
    year_end: int,
    window_days: int,
    min_questions: int,
) -> dict:
    pit_rows: list[dict] = []
    for pe in period_ends:
        pe_n = pd.Timestamp(pe).normalize()
        sk = skeleton.loc[skeleton["period_end"] == pe_n] if not skeleton.empty else pd.DataFrame()
        merged = out.loc[out["period_end"] == pe_n] if not out.empty else pd.DataFrame()
        n_sk = len(sk)
        n_fac = int(merged["factor_c_basic_minus_spec_soft"].notna().sum()) if not merged.empty else 0
        pit_rows.append(
            {
                "period_end": str(pe_n.date()),
                "n_hs300_members": n_sk,
                "n_with_factor_c": n_fac,
                "factor_c_coverage": float(n_fac / n_sk) if n_sk else None,
            }
        )

    exchange_counts: dict[str, int] = {}
    if not out.empty and "exchange" in out.columns:
        exchange_counts = out["exchange"].value_counts().to_dict()

    return {
        "year_start": year_start,
        "year_end": year_end,
        "window_days": window_days,
        "min_questions": min_questions,
        "n_period_ends_requested": len(period_ends),
        "n_skeleton_rows": int(len(skeleton)),
        "n_output_rows": int(len(out)),
        "n_unique_stocks": int(out["scode"].nunique()) if not out.empty else 0,
        "pit_constituent_source": "tushare_index_weight_only",
        "note_2015_2018": "TuShare weight starts 20190628; periods before 2019-06-30 have zero skeleton rows.",
        "by_period": pit_rows,
        "exchange_counts": exchange_counts,
        "factor_c_nonnull_share": float(out["factor_c_basic_minus_spec_soft"].notna().mean())
        if not out.empty
        else None,
    }


def export_hs300_monthly_factor_table(
    *,
    monthly_panel_path: Path | str,
    year_start: int = 2020,
    year_end: int = 2024,
    weight_path: Path | str | None = None,
    out_csv: Path | str | None = None,
    out_xlsx: Path | str | None = None,
    pit_skeleton: bool = True,
) -> tuple[pd.DataFrame, Path, dict]:
    """Export stock×month interactive factors for HS300 PIT (or raw panel slice if pit_skeleton=False)."""
    art = ARTIFACTS_DIR
    art.mkdir(parents=True, exist_ok=True)
    out_csv = Path(out_csv or art / f"hs300_monthly_factor_{year_start}_{year_end}.csv")
    out_xlsx = Path(out_xlsx or out_csv.with_suffix(".xlsx"))
    qc_path = out_csv.with_name(out_csv.stem + "_qc.json")

    mp = pd.read_parquet(Path(monthly_panel_path))
    mp["scode"] = mp["scode"].map(normalize_scode)
    mp["year_month"] = mp["year_month"].astype(str)
    yms = calendar_year_months(year_start, year_end)
    mp = mp.loc[mp["year_month"].isin(yms)].copy()

    if pit_skeleton:
        weight_df = load_index_weight(Path(weight_path) if weight_path else None)
        skeleton = build_hs300_monthly_skeleton(yms, weight_df)
        panel_cols = ["scode", "year_month", "n_questions", *FACTOR_COLS]
        factors = mp[[c for c in panel_cols if c in mp.columns]]
        out = skeleton.merge(factors, on=["scode", "year_month"], how="left")
    else:
        out = mp.copy()
        out["in_hs300_pit"] = pd.NA
        out["hs300_weight"] = float("nan")
        out["cutoff_ymd"] = pd.NA

    if not out.empty:
        out["exchange"] = out["scode"].map(lambda s: interactive_exchange(s) if s else "UNKNOWN")
        out = format_factor_export_table(out)
        out = out.drop(columns=["exchange"], errors="ignore")

    out.to_csv(out_csv, index=False, encoding="utf-8-sig")
    out.to_excel(out_xlsx, index=False)

    by_month: list[dict] = []
    for ym in yms:
        sub = out.loc[out["year_month"] == ym] if not out.empty else pd.DataFrame()
        n = len(sub)
        n_fac = int(sub["factor_c_basic_minus_spec_soft"].notna().sum()) if n and "factor_c_basic_minus_spec_soft" in sub.columns else 0
        by_month.append(
            {
                "year_month": ym,
                "n_rows": n,
                "n_with_factor_c": n_fac,
                "factor_c_coverage": float(n_fac / n) if n else None,
            }
        )

    qc = {
        "export_type": "monthly_panel",
        "year_start": year_start,
        "year_end": year_end,
        "pit_skeleton": pit_skeleton,
        "n_year_months": len(yms),
        "n_output_rows": int(len(out)),
        "n_unique_stocks": int(out["scode"].nunique()) if not out.empty else 0,
        "pit_constituent_source": "tushare_index_weight" if pit_skeleton else None,
        "note": "HS300 PIT from TuShare index_weight (full file from 2016-01); missing factor cells are NaN.",
        "by_month": by_month,
        "factor_c_nonnull_share": float(out["factor_c_basic_minus_spec_soft"].notna().mean())
        if not out.empty and "factor_c_basic_minus_spec_soft" in out.columns
        else None,
    }
    qc_path.write_text(json.dumps(qc, ensure_ascii=False, indent=2), encoding="utf-8")
    return out, out_csv, qc
