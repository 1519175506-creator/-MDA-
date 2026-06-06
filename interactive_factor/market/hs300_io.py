"""HS300 index_weight point-in-time membership."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from interactive_factor.config import ARTIFACTS_DIR, HS300_WEIGHT_DIR
from interactive_factor.narrative.align import normalize_scode


def ts_code_to_scode(ts_code: str) -> str | None:
    if not ts_code or pd.isna(ts_code):
        return None
    s = str(ts_code).strip()
    if "." in s:
        s = s.split(".")[0]
    return normalize_scode(s)


def scode_to_ts_code(scode: str) -> str:
    sc = normalize_scode(scode) or scode
    if sc.startswith(("6", "9")):
        return f"{sc}.SH"
    return f"{sc}.SZ"


def load_index_weight(path: Path | None = None) -> pd.DataFrame:
    if path is not None:
        fp = Path(path)
    else:
        candidates = [
            HS300_WEIGHT_DIR / "hs300_index_weight_201001_202512.csv",
            HS300_WEIGHT_DIR / "hs300_index_weight_201906_202512.csv",
        ]
        fp = next((p for p in candidates if p.is_file()), candidates[-1])
    if not fp.is_file():
        raise FileNotFoundError(f"HS300 index_weight not found: {fp}")
    df = pd.read_csv(fp)
    df["trade_date"] = pd.to_numeric(df["trade_date"], errors="coerce").astype("Int64")
    df["con_code"] = df["con_code"].astype(str)
    df["scode"] = df["con_code"].map(ts_code_to_scode)
    df = df.dropna(subset=["trade_date", "scode"])
    return df


def load_semiannual_constituents(path: Path | None = None) -> pd.DataFrame:
    """Load merged semi-annual HS300 members for early-year PIT fallback."""
    if path is not None:
        fp = Path(path)
    else:
        candidates = [
            ARTIFACTS_DIR / "hs300_constituents_semiannual_2010_2025.csv",
            ARTIFACTS_DIR / "hs300_constituents_semiannual_2010_2024.csv",
        ]
        fp = next((p for p in candidates if p.is_file()), candidates[0])
    if not fp.is_file():
        return pd.DataFrame()
    df = pd.read_csv(fp)
    if "period_end" not in df.columns or "scode" not in df.columns:
        return pd.DataFrame()
    pe = pd.to_datetime(df["period_end"], errors="coerce")
    df = df.assign(period_end_ymd=pd.to_numeric(pe.dt.strftime("%Y%m%d"), errors="coerce").astype("Int64"))
    df["scode"] = df["scode"].map(normalize_scode)
    df = df.dropna(subset=["period_end_ymd", "scode"])
    return df


def _members_by_const_period_end(const_df: pd.DataFrame) -> dict[int, set[str]]:
    if const_df.empty:
        return {}
    out: dict[int, set[str]] = {}
    for d, grp in const_df.groupby("period_end_ymd"):
        out[int(d)] = set(grp["scode"].dropna().astype(str))
    return out


def effective_trade_date(cutoff_ymd: int, weight_df: pd.DataFrame) -> int | None:
    dates = sorted(int(d) for d in weight_df["trade_date"].dropna().unique())
    eligible = [d for d in dates if d <= int(cutoff_ymd)]
    return eligible[-1] if eligible else None


def membership_asof(cutoff_ymd: int, weight_df: pd.DataFrame) -> set[str]:
    eff = effective_trade_date(cutoff_ymd, weight_df)
    if eff is None:
        const_df = load_semiannual_constituents()
        if const_df.empty:
            return set()
        dates = sorted(int(d) for d in const_df["period_end_ymd"].dropna().unique())
        eligible = [d for d in dates if d <= int(cutoff_ymd)]
        if not eligible:
            return set()
        eff2 = eligible[-1]
        sub2 = const_df.loc[const_df["period_end_ymd"] == eff2, "scode"]
        return set(sub2.dropna().astype(str))
    sub = weight_df.loc[weight_df["trade_date"] == eff, "scode"]
    return set(sub.dropna().astype(str))


def weight_asof(cutoff_ymd: int, weight_df: pd.DataFrame) -> pd.Series:
    eff = effective_trade_date(cutoff_ymd, weight_df)
    if eff is None:
        return pd.Series(dtype=float)
    sub = weight_df.loc[weight_df["trade_date"] == eff, ["scode", "weight"]].dropna()
    return sub.groupby("scode")["weight"].first()


def membership_asof_batch(cutoff_ymds: pd.Series, weight_df: pd.DataFrame, scodes: pd.Series) -> pd.Series:
    """Return bool Series: each row in HS300 at its cutoff_ymd."""
    dates = sorted(int(d) for d in weight_df["trade_date"].dropna().unique())
    members_by_date = {
        d: set(weight_df.loc[weight_df["trade_date"] == d, "scode"].dropna().astype(str)) for d in dates
    }
    const_df = load_semiannual_constituents()
    const_dates = sorted(int(d) for d in const_df["period_end_ymd"].dropna().unique()) if not const_df.empty else []
    const_members_by_date = _members_by_const_period_end(const_df)
    flags: list[bool] = []
    for cutoff, scode in zip(cutoff_ymds.astype(int), scodes.map(normalize_scode)):
        eligible = [d for d in dates if d <= int(cutoff)]
        if scode is None:
            flags.append(False)
            continue
        if eligible:
            flags.append(str(scode) in members_by_date[eligible[-1]])
            continue
        eligible_const = [d for d in const_dates if d <= int(cutoff)]
        if not eligible_const:
            flags.append(False)
            continue
        flags.append(str(scode) in const_members_by_date[eligible_const[-1]])
    return pd.Series(flags, index=cutoff_ymds.index)


def flag_hs300_pit(
    df: pd.DataFrame,
    weight_df: pd.DataFrame,
    *,
    scode_col: str = "scode",
    cutoff_col: str = "cutoff_ymd",
) -> pd.Series:
    """For each row, True if scode is in HS300 as of cutoff_ymd."""
    dates = sorted(int(d) for d in weight_df["trade_date"].dropna().unique())
    members_by_date = {
        d: set(weight_df.loc[weight_df["trade_date"] == d, "scode"].dropna().astype(str)) for d in dates
    }
    const_df = load_semiannual_constituents()
    const_dates = sorted(int(d) for d in const_df["period_end_ymd"].dropna().unique()) if not const_df.empty else []
    const_members_by_date = _members_by_const_period_end(const_df)
    flags: list[bool] = []
    for row in df.itertuples(index=False):
        scode = normalize_scode(getattr(row, scode_col))
        cutoff = int(getattr(row, cutoff_col))
        eligible = [d for d in dates if d <= cutoff]
        if scode is None:
            flags.append(False)
            continue
        if eligible:
            eff = eligible[-1]
            flags.append(scode in members_by_date[eff])
            continue
        eligible_const = [d for d in const_dates if d <= cutoff]
        if not eligible_const:
            flags.append(False)
            continue
        eff_const = eligible_const[-1]
        flags.append(scode in const_members_by_date[eff_const])
    return pd.Series(flags, index=df.index)
