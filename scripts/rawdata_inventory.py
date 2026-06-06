#!/usr/bin/env python3
"""Inventory thesis RawData: datasets, scodes, date spans, rows per scode×year."""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd
from tqdm import tqdm

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from interactive_factor.config import (
    GUBA_DATA_DIR,
    MDA_DATA_DIR,
    SSE_DATA_DIR,
    SZSE_THESIS_DATA_DIR,
    THESIS_RAW_DATA_ROOT,
)
from interactive_factor.data_io import discover_xlsx_files
from interactive_factor.narrative.mda_io import _mda_xlsx_path
from interactive_factor.scode import normalize_scode

_SSE_DATE = re.compile(r"(\d{4})年(\d{1,2})月(\d{1,2})日")


def _year_counts_from_series(ts: pd.Series) -> dict[int, int]:
    ts = pd.to_datetime(ts, errors="coerce").dropna()
    if ts.empty:
        return {}
    return {int(y): int(c) for y, c in ts.dt.year.value_counts().sort_index().items()}


def _scan_csv_posts(path: Path, date_col: str) -> tuple[str | None, dict[int, int], int, str | None, str | None]:
    scode = normalize_scode(path.stem.split("(")[0])
    try:
        df = pd.read_csv(path, usecols=[date_col], low_memory=False)
    except ValueError:
        df = pd.read_csv(path, low_memory=False)
        if date_col not in df.columns:
            return scode, {}, 0, None, None
        df = df[[date_col]]
    except Exception:
        return scode, {}, 0, None, None
    ts = pd.to_datetime(df[date_col], errors="coerce")
    valid = ts.dropna()
    if valid.empty:
        return scode, {}, 0, None, None
    return (
        scode,
        _year_counts_from_series(valid),
        int(len(valid)),
        str(valid.min())[:19],
        str(valid.max())[:19],
    )


def inventory_guba(root: Path) -> pd.DataFrame:
    rows: list[dict] = []
    files = sorted(root.glob("*.csv"))
    for path in tqdm(files, desc="guba"):
        scode, yc, n, mn, mx = _scan_csv_posts(path, "post_publish_time")
        if not scode:
            continue
        if not yc:
            rows.append(
                {
                    "dataset": "guba",
                    "scode": scode,
                    "calendar_year": pd.NA,
                    "rows": n,
                    "file": path.name,
                    "min_time": mn,
                    "max_time": mx,
                }
            )
            continue
        for year, cnt in yc.items():
            rows.append(
                {
                    "dataset": "guba",
                    "scode": scode,
                    "calendar_year": year,
                    "rows": cnt,
                    "file": path.name,
                    "min_time": mn,
                    "max_time": mx,
                }
            )
    return pd.DataFrame(rows)


def inventory_sse(root: Path) -> pd.DataFrame:
    rows: list[dict] = []
    files = sorted(root.glob("SH.*.csv"))
    for path in tqdm(files, desc="sse"):
        scode = normalize_scode(path.stem.replace("SH.", ""))
        try:
            df = pd.read_csv(path, usecols=["questionDate"], low_memory=False)
        except Exception:
            continue
        raw = df["questionDate"].astype(str)
        parsed: list[pd.Timestamp] = []
        for s in raw:
            m = _SSE_DATE.search(s)
            if m:
                y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
                parsed.append(pd.Timestamp(y, mo, d))
            else:
                t = pd.to_datetime(s, errors="coerce")
                if pd.notna(t):
                    parsed.append(t)
        ts = pd.Series(parsed)
        yc = _year_counts_from_series(ts)
        mn = str(ts.min())[:10] if len(ts) else None
        mx = str(ts.max())[:10] if len(ts) else None
        n = int(len(ts))
        if not yc:
            rows.append(
                {
                    "dataset": "sse_e互动",
                    "scode": scode,
                    "calendar_year": pd.NA,
                    "rows": n,
                    "file": path.name,
                    "min_time": mn,
                    "max_time": mx,
                }
            )
        else:
            for year, cnt in yc.items():
                rows.append(
                    {
                        "dataset": "sse_e互动",
                        "scode": scode,
                        "calendar_year": year,
                        "rows": cnt,
                        "file": path.name,
                        "min_time": mn,
                        "max_time": mx,
                    }
                )
    return pd.DataFrame(rows)


def inventory_szse(root: Path) -> pd.DataFrame:
    rows: list[dict] = []
    for path in tqdm(discover_xlsx_files(root), desc="szse"):
        try:
            df = pd.read_excel(path, skiprows=1, usecols=lambda c: c in ("Scode", "Qtm"))
        except Exception:
            try:
                df = pd.read_excel(path, skiprows=1)
            except Exception:
                continue
        if "Scode" not in df.columns or "Qtm" not in df.columns:
            continue
        df = df.rename(columns={"Scode": "scode"})
        df["scode"] = df["scode"].map(normalize_scode)
        df["qtm"] = pd.to_datetime(df["Qtm"], errors="coerce")
        df = df.dropna(subset=["scode", "qtm"])
        rel = path.relative_to(root)
        folder_year = rel.parts[0] if rel.parts and rel.parts[0].isdigit() else ""
        for (scode, year), g in df.groupby([df["scode"], df["qtm"].dt.year]):
            rows.append(
                {
                    "dataset": "szse_互动易",
                    "scode": scode,
                    "calendar_year": int(year),
                    "rows": int(len(g)),
                    "file": str(rel),
                    "min_time": str(g["qtm"].min())[:19],
                    "max_time": str(g["qtm"].max())[:19],
                }
            )
        if folder_year and df["qtm"].notna().any():
            pass
    return pd.DataFrame(rows)


def inventory_mda(root: Path) -> pd.DataFrame:
    rows: list[dict] = []
    years = sorted(int(p.name) for p in root.iterdir() if p.is_dir() and p.name.isdigit())
    for year in tqdm(years, desc="mda"):
        xlsx = _mda_xlsx_path(root, year)
        if xlsx is None:
            continue
        try:
            df = pd.read_excel(xlsx, skiprows=1)
        except Exception:
            continue
        col_map = {"股票代码": "scode", "经营分析时间": "anatime", "Scode": "scode", "Anatime": "anatime"}
        df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
        if "scode" not in df.columns:
            continue
        df["scode"] = df["scode"].map(normalize_scode)
        df["anatime"] = pd.to_datetime(df.get("anatime"), errors="coerce")
        df = df.dropna(subset=["scode", "anatime"])
        for (scode, cal_year), g in df.groupby([df["scode"], df["anatime"].dt.year]):
            rows.append(
                {
                    "dataset": "mda",
                    "scode": scode,
                    "calendar_year": int(cal_year),
                    "rows": int(len(g)),
                    "file": xlsx.name,
                    "min_time": str(g["anatime"].min())[:19],
                    "max_time": str(g["anatime"].max())[:19],
                }
            )
    return pd.DataFrame(rows)


def _summarize_dataset(df: pd.DataFrame, name: str) -> dict:
    if df.empty:
        return {"dataset": name, "n_files_or_years": 0, "n_stocks": 0, "n_rows": 0}
    stocks = df["scode"].dropna().unique()
    per_stock = df.groupby("scode", dropna=False).agg(
        total_rows=("rows", "sum"),
        year_min=("calendar_year", "min"),
        year_max=("calendar_year", "max"),
        time_min=("min_time", "min"),
        time_max=("max_time", "max"),
    )
    return {
        "dataset": name,
        "n_stocks": int(len(stocks)),
        "n_row_records": int(len(df)),
        "total_rows": int(df["rows"].sum()),
        "global_time_min": str(df["min_time"].dropna().min()) if df["min_time"].notna().any() else None,
        "global_time_max": str(df["max_time"].dropna().max()) if df["max_time"].notna().any() else None,
        "calendar_year_min": int(df["calendar_year"].min()) if df["calendar_year"].notna().any() else None,
        "calendar_year_max": int(df["calendar_year"].max()) if df["calendar_year"].notna().any() else None,
        "median_rows_per_stock": float(per_stock["total_rows"].median()),
    }


def main() -> int:
    root = THESIS_RAW_DATA_ROOT
    art = _REPO / "artifacts"
    art.mkdir(parents=True, exist_ok=True)

    parts = [
        inventory_guba(GUBA_DATA_DIR),
        inventory_sse(SSE_DATA_DIR),
        inventory_szse(SZSE_THESIS_DATA_DIR),
        inventory_mda(MDA_DATA_DIR),
    ]
    detail = pd.concat([p for p in parts if not p.empty], ignore_index=True)
    detail_path = art / "rawdata_by_stock_year.csv"
    detail.to_csv(detail_path, index=False, encoding="utf-8-sig")

    summaries = [
        _summarize_dataset(parts[0], "1990_2024股吧数据"),
        _summarize_dataset(parts[1], "上交所互动数据"),
        _summarize_dataset(parts[2], "2010-2025深交所互动数据"),
        _summarize_dataset(parts[3], "2002_2024_管理层讨论与分析"),
    ]
    summaries.append(
        {
            "dataset": "market",
            "note": "TuShare 行情: stock_basic, index_daily_000300, daily_*, stk_limit, suspend_d 等",
            "path": str(root / "market"),
        }
    )
    summaries.append(
        {
            "dataset": "HS300_Constituents",
            "note": "成分股历史与权重 CSV",
            "path": str(root / "HS300_Constituents"),
        }
    )
    summaries.append(
        {
            "dataset": "A股公告披露摘要",
            "note": "ANN_SummaryInfo.xlsx（摘要）",
            "path": str(root / "A股公告披露摘要"),
        }
    )

    summary_path = art / "rawdata_inventory_summary.json"
    summary_path.write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8")

    # pivot: dataset × year total rows
    if not detail.empty:
        pivot = (
            detail.dropna(subset=["calendar_year"])
            .groupby(["dataset", "calendar_year"], as_index=False)["rows"]
            .sum()
        )
        pivot.to_csv(art / "rawdata_rows_by_dataset_year.csv", index=False, encoding="utf-8-sig")

    print(json.dumps({"wrote": [str(detail_path), str(summary_path)]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
