"""Tradability filters: suspension and limit-up/down on portfolio formation day."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from interactive_factor.config import THESIS_MARKET_DIR
from interactive_factor.market.returns import _next_session


def load_suspend_d(path: Path | None = None) -> pd.DataFrame:
    fp = path or (THESIS_MARKET_DIR / "suspend_d_hs300.parquet")
    if not fp.is_file():
        return pd.DataFrame(columns=["ts_code", "trade_date", "suspend_type"])
    df = pd.read_parquet(fp)
    df["ts_code"] = df["ts_code"].astype(str)
    df["trade_date"] = pd.to_numeric(df["trade_date"], errors="coerce").astype(int)
    return df


def load_stk_limit(path: Path | None = None) -> pd.DataFrame:
    fp = path or (THESIS_MARKET_DIR / "stk_limit_hs300.parquet")
    if not fp.is_file():
        return pd.DataFrame(columns=["ts_code", "trade_date", "up_limit", "down_limit"])
    df = pd.read_parquet(fp)
    df["ts_code"] = df["ts_code"].astype(str)
    df["trade_date"] = pd.to_numeric(df["trade_date"], errors="coerce").astype(int)
    df["up_limit"] = pd.to_numeric(df["up_limit"], errors="coerce")
    df["down_limit"] = pd.to_numeric(df["down_limit"], errors="coerce")
    return df


def suspended_on_date(suspend: pd.DataFrame) -> set[tuple[str, int]]:
    if suspend.empty:
        return set()
    sub = suspend.loc[suspend["suspend_type"].astype(str).str.upper() == "S"]
    return set(zip(sub["ts_code"].astype(str), sub["trade_date"].astype(int)))


def attach_formation_tradable(
    panel: pd.DataFrame,
    prices: pd.DataFrame,
    open_days: list[int],
    *,
    suspend: pd.DataFrame | None = None,
    limits: pd.DataFrame | None = None,
    skip_limit: bool = False,
    ts_code_col: str = "ts_code",
    cutoff_col: str = "cutoff_ymd",
    flag_col: str = "tradable_formation",
) -> pd.DataFrame:
    """Mark rows tradable at first session after cutoff (not suspended; optionally not at limit).

    Limit filter uses **closing** price vs TuShare limit bands — a conservative rule for
    close-to-close event-study portfolios. Set ``skip_limit=True`` for robustness (suspend only).
    """
    out = panel.copy()
    suspend = suspend if suspend is not None else load_suspend_d()
    limits = limits if limits is not None else load_stk_limit()
    susp_set = suspended_on_date(suspend)

    formation: list[int | None] = []
    for cutoff in out[cutoff_col].astype(int):
        formation.append(_next_session(open_days, int(cutoff), offset=1))
    out["_formation_ymd"] = formation

    close_col = "close" if "close" in prices.columns else "close_hfq"
    px = prices[[ts_code_col, "trade_date", close_col]].copy()
    px["trade_date"] = pd.to_numeric(px["trade_date"], errors="coerce").astype(int)
    px = px.rename(columns={close_col: "_close", "trade_date": "_formation_ymd"})
    merged = out.merge(px, on=[ts_code_col, "_formation_ymd"], how="left")

    tradable = merged["_formation_ymd"].notna() & merged["_close"].notna() & (merged["_close"] > 0)
    if susp_set:
        is_susp = [
            (tc, int(d) if pd.notna(d) else -1) in susp_set
            for tc, d in zip(merged[ts_code_col].astype(str), merged["_formation_ymd"])
        ]
        tradable &= ~pd.Series(is_susp, index=merged.index)

    if not skip_limit and not limits.empty:
        lim = limits.rename(columns={"trade_date": "_formation_ymd"})
        merged = merged.merge(
            lim[[ts_code_col, "_formation_ymd", "up_limit", "down_limit"]],
            on=[ts_code_col, "_formation_ymd"],
            how="left",
        )
        close = merged["_close"].astype(float)
        up = merged["up_limit"].astype(float)
        down = merged["down_limit"].astype(float)
        has_lim = up.notna() & down.notna()
        atol = np.maximum(close.abs() * 1e-4, 0.01)
        limit_up = has_lim & (close >= up - atol)
        limit_down = has_lim & (close <= down + atol)
        tradable &= ~(limit_up | limit_down)

    out[flag_col] = tradable.to_numpy(dtype=bool)
    return out.drop(columns=["_formation_ymd"], errors="ignore")
