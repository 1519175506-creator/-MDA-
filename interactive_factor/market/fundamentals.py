"""Report-period fundamentals for MD&A abnormal-tone controls."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from interactive_factor.config import THESIS_MARKET_DIR
from interactive_factor.market.hs300_io import scode_to_ts_code
from interactive_factor.narrative.align import normalize_scode


def _default_fina_path(path: Path | None = None) -> Path:
    return path or (THESIS_MARKET_DIR / "fina_indicator_hs300.parquet")


def _default_bs_path(path: Path | None = None) -> Path:
    return path or (THESIS_MARKET_DIR / "balancesheet_hs300.parquet")


def _default_stock_basic(path: Path | None = None) -> Path:
    return path or (THESIS_MARKET_DIR / "stock_basic.csv")


def load_mda_fundamentals(
    *,
    fina_path: Path | None = None,
    balancesheet_path: Path | None = None,
    stock_basic_path: Path | None = None,
) -> pd.DataFrame:
    """Load and merge fina_indicator + balancesheet + stock_basic industry."""
    fp_fina = _default_fina_path(fina_path)
    fp_bs = _default_bs_path(balancesheet_path)
    if not fp_fina.is_file() or not fp_bs.is_file():
        return pd.DataFrame()

    fina = pd.read_parquet(fp_fina)
    bs = pd.read_parquet(fp_bs)
    for df in (fina, bs):
        df["ts_code"] = df["ts_code"].astype(str)
        df["ann_date"] = pd.to_numeric(df.get("ann_date"), errors="coerce").astype("Int64")
        df["end_date"] = pd.to_numeric(df.get("end_date"), errors="coerce").astype("Int64")
        if "update_flag" in df.columns:
            df["update_flag"] = df["update_flag"].astype(str)
        else:
            df["update_flag"] = ""
    fina = fina.sort_values(["ts_code", "ann_date", "end_date", "update_flag"]).drop_duplicates(
        subset=["ts_code", "ann_date", "end_date"], keep="last"
    )
    bs = bs.sort_values(["ts_code", "ann_date", "end_date", "update_flag"]).drop_duplicates(
        subset=["ts_code", "ann_date", "end_date"], keep="last"
    )
    keep_fina = [c for c in ("ts_code", "ann_date", "end_date", "roe", "roa", "roa_dp") if c in fina.columns]
    keep_bs = [c for c in ("ts_code", "ann_date", "end_date", "total_assets", "total_liab") if c in bs.columns]
    merged = fina[keep_fina].merge(
        bs[keep_bs],
        on=["ts_code", "ann_date", "end_date"],
        how="outer",
        suffixes=("", "_bs"),
    )
    merged["ann_date"] = pd.to_numeric(merged["ann_date"], errors="coerce").astype("Int64")
    merged["end_date"] = pd.to_numeric(merged["end_date"], errors="coerce").astype("Int64")
    merged = merged.dropna(subset=["ts_code", "ann_date"]).copy()
    for c in ("roe", "roa", "roa_dp", "total_assets", "total_liab"):
        if c in merged.columns:
            merged[c] = pd.to_numeric(merged[c], errors="coerce")

    if "roa" not in merged.columns or merged["roa"].isna().all():
        if "roa_dp" in merged.columns:
            merged["roa"] = merged["roa_dp"]
    merged["ln_assets"] = np.log(merged["total_assets"].where(merged["total_assets"] > 0))
    merged["leverage"] = np.where(
        merged["total_assets"] > 0, merged["total_liab"] / merged["total_assets"], np.nan
    )

    sb_path = _default_stock_basic(stock_basic_path)
    if sb_path.is_file():
        sb = pd.read_csv(sb_path)
        if "ts_code" in sb.columns:
            sb["ts_code"] = sb["ts_code"].astype(str)
            if "industry" in sb.columns:
                merged = merged.merge(sb[["ts_code", "industry"]], on="ts_code", how="left")
    return merged


def attach_event_fundamentals(
    events: pd.DataFrame,
    fundamentals: pd.DataFrame,
    *,
    scode_col: str = "scode",
    anatime_col: str = "anatime",
) -> pd.DataFrame:
    """Attach latest announced fundamentals as of event date for each stock."""
    out = events.copy()
    out[scode_col] = out[scode_col].map(normalize_scode)
    out[anatime_col] = pd.to_datetime(out[anatime_col], errors="coerce")
    out["ts_code"] = out[scode_col].map(scode_to_ts_code)
    out["event_date"] = out[anatime_col].dt.strftime("%Y%m%d")
    out["event_date"] = pd.to_numeric(out["event_date"], errors="coerce").astype("Int64")

    if fundamentals.empty:
        out["roa"] = np.nan
        out["ln_assets"] = np.nan
        out["leverage"] = np.nan
        out["industry"] = np.nan
        return out

    merged_parts: list[pd.DataFrame] = []
    for ts_code, grp in out.groupby("ts_code", dropna=False):
        g = grp.sort_values("event_date")
        if not isinstance(ts_code, str) or not ts_code:
            g = g.copy()
            g["roa"] = np.nan
            g["ln_assets"] = np.nan
            g["leverage"] = np.nan
            g["industry"] = np.nan
            merged_parts.append(g)
            continue
        f = fundamentals.loc[fundamentals["ts_code"] == ts_code].copy()
        if f.empty:
            g = g.copy()
            g["roa"] = np.nan
            g["ln_assets"] = np.nan
            g["leverage"] = np.nan
            g["industry"] = np.nan
            merged_parts.append(g)
            continue
        f = f.sort_values("ann_date")
        cols = [c for c in ("ann_date", "roa", "ln_assets", "leverage", "industry") if c in f.columns]
        merged = pd.merge_asof(
            g,
            f[cols],
            left_on="event_date",
            right_on="ann_date",
            direction="backward",
        )
        merged_parts.append(merged)
    out2 = pd.concat(merged_parts, ignore_index=True)
    return out2
