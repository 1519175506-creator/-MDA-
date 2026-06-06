"""Merge external 2010–2015 HS300 lists with TuShare semi-annual constituents."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from interactive_factor.config import ARTIFACTS_DIR, THESIS_RAW_DATA_ROOT
from interactive_factor.export.hs300_factor_table import scode_to_exchange_ticker
from interactive_factor.market.hs300_constituents import (
    build_semiannual_constituents,
    export_semiannual_constituents,
    semiannual_periods,
)
from interactive_factor.scode import normalize_scode

# User-reported missing names in 2010-01 snapshot
PATCH_2010_01_SCODES = ("600246", "600312")
PATCH_2010_01_NAMES = ("万通地产", "平高电气")

_PERIOD_ALIASES = (
    "period",
    "期间",
    "调整日期",
    "日期",
    "时间",
    "生效日期",
    "调样日期",
    "year_month",
    "年月",
)
_CODE_ALIASES = (
    "scode",
    "代码",
    "股票代码",
    "证券代码",
    "成分券代码",
    "品种代码",
    "code",
    "ticker",
)
_NAME_ALIASES = ("名称", "股票名称", "证券名称", "成分券名称", "品种名称", "name", "coname")


def _pick_column(columns: list[str], aliases: tuple[str, ...]) -> str | None:
    lower = {str(c).strip().lower(): c for c in columns}
    for a in aliases:
        if a.lower() in lower:
            return lower[a.lower()]
    for c in columns:
        cs = str(c).strip()
        for a in aliases:
            if a in cs:
                return c
    return None


def _normalize_period_label(val) -> str | None:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    if isinstance(val, pd.Timestamp):
        return f"{val.year}-{val.month:02d}"
    s = str(val).strip()
    if not s or s.lower() == "nan":
        return None
    m = re.search(r"(20\d{2})\s*年\s*(\d{1,2})\s*月", s)
    if m:
        return f"{int(m.group(1))}-{int(m.group(2)):02d}"
    m = re.search(r"(20\d{2})[-/](\d{1,2})", s)
    if m:
        return f"{int(m.group(1))}-{int(m.group(2)):02d}"
    if re.fullmatch(r"20\d{6}", s):
        return f"{int(s[:4])}-{int(s[4:6]):02d}"
    ts = pd.to_datetime(s, errors="coerce")
    if pd.notna(ts):
        return f"{int(ts.year)}-{int(ts.month):02d}"
    return s


def _period_to_semiannual(period_label: str) -> tuple[str, pd.Timestamp]:
    """Map YYYY-MM to semi-annual period label and period_end (Jun/Dec)."""
    parts = period_label.split("-")
    if len(parts) != 2:
        raise ValueError(f"bad period label: {period_label}")
    year, month = int(parts[0]), int(parts[1])
    if month <= 6:
        return f"{year}-06", pd.Timestamp(year, 6, 30)
    return f"{year}-12", pd.Timestamp(year, 12, 31)


def _load_external_wide_format(raw: pd.DataFrame) -> pd.DataFrame:
    """Wide sheet: first column = rebalance date; header columns = SH/SZ tickers."""
    date_col = raw.columns[0]
    rows: list[dict] = []

    # Some exports use the first rebalance date as the column header (row below is 2010-07-01).
    first_hdr = str(date_col).strip()
    if re.match(r"20\d{2}[-/]", first_hdr):
        period_raw = _normalize_period_label(first_hdr)
        if period_raw:
            semi, period_end = _period_to_semiannual(period_raw)
            members = {str(c).strip() for c in raw.columns if str(c).startswith(("SH", "SZ"))}
            for ticker in sorted(members):
                sc = normalize_scode(ticker)
                if sc is None:
                    continue
                rows.append(
                    {
                        "period": semi,
                        "period_end": period_end,
                        "period_raw": period_raw,
                        "scode": scode_to_exchange_ticker(sc),
                        "weight": float("nan"),
                        "data_source": "external_xlsx_2010_2015",
                        "name": None,
                    }
                )

    for _, row in raw.iterrows():
        period_raw = _normalize_period_label(row[date_col])
        if not period_raw:
            continue
        semi, period_end = _period_to_semiannual(period_raw)
        members: set[str] = set()
        for col in raw.columns[1:]:
            cstr = str(col).strip()
            if cstr.startswith(("SH", "SZ")):
                members.add(cstr)
                continue
            val = row[col]
            if isinstance(val, str) and val.strip().startswith(("SH", "SZ")):
                members.add(val.strip())
        for ticker in sorted(members):
            sc = normalize_scode(ticker)
            if sc is None:
                continue
            rows.append(
                {
                    "period": semi,
                    "period_end": period_end,
                    "period_raw": period_raw,
                    "scode": scode_to_exchange_ticker(sc),
                    "weight": float("nan"),
                    "data_source": "external_xlsx_2010_2015",
                    "name": None,
                }
            )
    return pd.DataFrame(rows)


def load_external_constituents_xlsx(path: Path | str) -> pd.DataFrame:
    """Parse external HS300 workbook (wide rebalance×ticker or long format)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"External constituents file not found: {path}")

    xl = pd.ExcelFile(path)
    frames: list[pd.DataFrame] = []
    for sheet in xl.sheet_names:
        raw = pd.read_excel(path, sheet_name=sheet)
        if raw.empty:
            continue
        header_tickers = sum(1 for c in raw.columns if str(c).startswith(("SH", "SZ")))
        if header_tickers >= 200:
            frames.append(_load_external_wide_format(raw))
            continue
        pcol = _pick_column(list(raw.columns), _PERIOD_ALIASES)
        ccol = _pick_column(list(raw.columns), _CODE_ALIASES)
        if pcol is None or ccol is None:
            continue
        ncol = _pick_column(list(raw.columns), _NAME_ALIASES)
        sub = raw[[pcol, ccol] + ([ncol] if ncol else [])].copy()
        sub.columns = ["period_raw", "code_raw"] + (["name"] if ncol else [])
        sub["period"] = sub["period_raw"].map(_normalize_period_label)
        sub["scode"] = sub["code_raw"].map(normalize_scode)
        sub = sub.dropna(subset=["period", "scode"])
        rows: list[dict] = []
        for period_label, g in sub.groupby("period"):
            semi, period_end = _period_to_semiannual(str(period_label))
            for _, r in g.drop_duplicates(subset=["scode"]).iterrows():
                sc = normalize_scode(r["scode"])
                rows.append(
                    {
                        "period": semi,
                        "period_end": period_end,
                        "period_raw": str(period_label),
                        "scode": scode_to_exchange_ticker(sc),
                        "weight": float("nan"),
                        "data_source": "external_xlsx_2010_2015",
                        "name": r.get("name") if "name" in r.index else None,
                    }
                )
        frames.append(pd.DataFrame(rows))

    if not frames:
        raise ValueError(f"No usable sheet/columns in {path}")

    return pd.concat(frames, ignore_index=True).drop_duplicates(subset=["period", "scode"], keep="first")


def patch_2010_01_members(df: pd.DataFrame) -> pd.DataFrame:
    """Add 600246 / 600312 to the 2010-01 constituent snapshot (semi period 2010-06)."""
    semi, pe = _period_to_semiannual("2010-01")
    existing = set(df.loc[df["period"] == semi, "scode"].astype(str)) if not df.empty else set()
    extra: list[dict] = []
    for sc, nm in zip(PATCH_2010_01_SCODES, PATCH_2010_01_NAMES):
        ticker = scode_to_exchange_ticker(sc)
        if ticker in existing:
            continue
        extra.append(
            {
                "period": semi,
                "period_end": pe,
                "period_raw": "2010-01",
                "scode": ticker,
                "weight": float("nan"),
                "data_source": "manual_patch_2010_01",
                "name": nm,
            }
        )
    if not extra:
        return df
    return pd.concat([df, pd.DataFrame(extra)], ignore_index=True).drop_duplicates(
        subset=["period", "scode"], keep="first"
    )


def build_merged_constituents_2010_2025(
    external_xlsx: Path | str,
    *,
    year_start: int = 2010,
    year_end: int = 2025,
) -> pd.DataFrame:
    ext = load_external_constituents_xlsx(external_xlsx)
    ext = patch_2010_01_members(ext)

    tushare = build_semiannual_constituents(
        year_start=2016,
        year_end=year_end,
        prefer_tushare=True,
        matrix_fallback=False,
    )
    if not tushare.empty:
        tushare["scode"] = tushare["scode"].map(
            lambda s: scode_to_exchange_ticker(normalize_scode(s)) if s else s
        )

    ext_years = ext["period"].str.slice(0, 4).astype(int)
    ext = ext.loc[ext_years <= 2015].copy()
    tushare = tushare.loc[tushare["period"].str.slice(0, 4).astype(int) >= 2016].copy()

    merged = pd.concat(
        [
            ext[["period", "period_end", "scode", "weight", "data_source"]],
            tushare[["period", "period_end", "scode", "weight", "data_source"]],
        ],
        ignore_index=True,
    )
    merged = merged.drop_duplicates(subset=["period", "scode"], keep="first").sort_values(
        ["period", "scode"]
    )
    return merged.reset_index(drop=True)


def export_merged_constituents_2010_2025(
    external_xlsx: Path | str,
    *,
    year_start: int = 2010,
    year_end: int = 2025,
    out_csv: Path | str | None = None,
) -> tuple[pd.DataFrame, Path, dict]:
    art = ARTIFACTS_DIR
    raw_dir = THESIS_RAW_DATA_ROOT / "HS300_Constituents"
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_csv = Path(out_csv or art / f"hs300_constituents_semiannual_{year_start}_{year_end}.csv")
    out_xlsx = out_csv.with_suffix(".xlsx")

    merged = build_merged_constituents_2010_2025(external_xlsx, year_start=year_start, year_end=year_end)
    merged.to_csv(out_csv, index=False, encoding="utf-8-sig")
    merged.to_csv(raw_dir / out_csv.name, index=False, encoding="utf-8-sig")

    by_period = []
    for pl, g in merged.groupby("period"):
        by_period.append(
            {
                "period": pl,
                "n_members": int(len(g)),
                "data_source": g["data_source"].iloc[0] if len(g) else None,
            }
        )

    qc = {
        "year_start": year_start,
        "year_end": year_end,
        "n_rows": int(len(merged)),
        "n_periods": int(merged["period"].nunique()),
        "patch_2010_01": list(PATCH_2010_01_SCODES),
        "by_period": by_period,
    }
    qc_path = out_csv.with_name(out_csv.stem + "_qc.json")
    qc_path.write_text(json.dumps(qc, ensure_ascii=False, indent=2), encoding="utf-8")

    if not merged.empty:
        wide = merged.pivot_table(index="scode", columns="period", values="weight", aggfunc="first")
        with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
            merged.to_excel(writer, sheet_name="long", index=False)
            wide.reset_index().to_excel(writer, sheet_name="weight_wide", index=False)

    return merged, out_csv, qc
