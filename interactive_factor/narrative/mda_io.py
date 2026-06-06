"""Load MD&A metadata (xlsx) and full text (txt) into a stock×report-period panel."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from tqdm import tqdm

from interactive_factor.config import MDA_DATA_DIR
from interactive_factor.narrative.align import filter_by_universe, normalize_scode


def _mda_xlsx_path(root: Path, year: int) -> Path | None:
    ydir = root / str(year)
    for name in (f"管理层讨论与分析_{year}.xlsx", f"MDA_{year}.xlsx"):
        p = ydir / name
        if p.is_file():
            return p
    for p in ydir.glob("*.xlsx"):
        if "管理层" in p.name or "MDA" in p.name.upper():
            return p
    return None


def _mda_text_path(root: Path, year: int, scode: str, anatime: pd.Timestamp) -> Path:
    date_str = pd.Timestamp(anatime).strftime("%Y-%m-%d")
    return root / str(year) / "文本" / f"{scode}_{date_str}.txt"


def load_mda_year(root: Path, year: int) -> pd.DataFrame:
    xlsx = _mda_xlsx_path(root, year)
    if xlsx is None:
        return pd.DataFrame()
    df = pd.read_excel(xlsx, skiprows=1)
    col_map = {
        "股票代码": "scode",
        "公司简称": "coname",
        "会计年度": "year",
        "经营分析时间": "anatime",
        "正面词汇数量": "posvocnum",
        "负面词汇数量": "negvocnum",
        "句子数量": "sentnum",
        "文字数量": "charnum",
        "词汇数量": "wordnum",
    }
    df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
    if "Scode" in df.columns and "scode" not in df.columns:
        df = df.rename(columns={"Scode": "scode", "Coname": "coname", "Year": "year", "Anatime": "anatime"})
    if "Posvocnum" in df.columns:
        df = df.rename(
            columns={
                "Posvocnum": "posvocnum",
                "Negvocnum": "negvocnum",
                "Sentnum": "sentnum",
                "Charnum": "charnum",
                "WordNum": "wordnum",
            }
        )
    if "scode" not in df.columns:
        return pd.DataFrame()
    df["scode"] = df["scode"].map(normalize_scode)
    df = df.dropna(subset=["scode"])
    df["anatime"] = pd.to_datetime(df["anatime"], errors="coerce")
    df = df.dropna(subset=["anatime"])
    for c in ("posvocnum", "negvocnum", "sentnum", "charnum", "wordnum"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    if "year" not in df.columns:
        df["year"] = df["anatime"].dt.year
    else:
        df["year"] = pd.to_numeric(df["year"], errors="coerce").fillna(df["anatime"].dt.year).astype(int)
    df["mda_tone"] = (df["posvocnum"] - df["negvocnum"]) / (
        df["posvocnum"].fillna(0) + df["negvocnum"].fillna(0) + 1
    )
    df["report_year"] = int(year)
    return df


def attach_mda_text_paths(df: pd.DataFrame, root: Path) -> pd.DataFrame:
    if df.empty:
        return df
    paths: list[str | None] = []
    exists: list[bool] = []
    for row in df.itertuples(index=False):
        scode = getattr(row, "scode")
        anatime = getattr(row, "anatime")
        ry = int(getattr(row, "report_year"))
        p = _mda_text_path(root, ry, scode, anatime)
        paths.append(str(p) if p.is_file() else None)
        exists.append(p.is_file())
    out = df.copy()
    out["mda_text_path"] = paths
    out["mda_text_exists"] = exists
    return out


def build_mda_period_panel(
    *,
    mda_root: Path | None = None,
    year_start: int | None = None,
    year_end: int | None = None,
    out_parquet: Path | None = None,
) -> pd.DataFrame:
    from interactive_factor.config import ARTIFACTS_DIR, NARRATIVE_YEAR_END, NARRATIVE_YEAR_START

    root = (mda_root or MDA_DATA_DIR).resolve()
    ys = year_start if year_start is not None else NARRATIVE_YEAR_START
    ye = year_end if year_end is not None else NARRATIVE_YEAR_END
    parts: list[pd.DataFrame] = []
    for year in tqdm(range(ys, ye + 1), desc="MDA years"):
        part = load_mda_year(root, year)
        if not part.empty:
            parts.append(part)
    if not parts:
        raise RuntimeError(f"No MD&A xlsx found under {root} for {ys}-{ye}")
    df = pd.concat(parts, ignore_index=True)
    # Keep explicit [year_start, year_end] passed to this builder.
    y = pd.to_datetime(df["anatime"], errors="coerce").dt.year
    df = df.loc[(y >= int(ys)) & (y <= int(ye))].copy()
    df = filter_by_universe(df)
    df = attach_mda_text_paths(df, root)
    df = df.drop_duplicates(subset=["scode", "anatime"], keep="first")
    if out_parquet is None:
        out_parquet = ARTIFACTS_DIR / "mda_period.parquet"
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_parquet, index=False)
    return df
