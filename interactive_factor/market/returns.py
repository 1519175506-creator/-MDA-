"""Forward returns and trading-day utilities."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from interactive_factor.config import THESIS_MARKET_DIR


def load_trade_cal(path: Path | None = None) -> list[int]:
    fp = path or (THESIS_MARKET_DIR / "trade_cal_sse.csv")
    cal = pd.read_csv(fp)
    open_days = cal.loc[cal["is_open"] == 1, "cal_date"].astype(int).sort_values().tolist()
    return open_days


def load_daily_hfq(path: Path | None = None) -> pd.DataFrame:
    fp = path or (THESIS_MARKET_DIR / "daily_hfq_hs300.parquet")
    df = pd.read_parquet(fp)
    df["trade_date"] = pd.to_numeric(df["trade_date"], errors="coerce").astype(int)
    df["ts_code"] = df["ts_code"].astype(str)
    if "close_hfq" not in df.columns:
        df["close_hfq"] = df["close"]
    return df


def load_index_daily(path: Path | None = None) -> pd.DataFrame:
    fp = path or (THESIS_MARKET_DIR / "index_daily_000300.csv")
    df = pd.read_csv(fp)
    df["trade_date"] = pd.to_numeric(df["trade_date"], errors="coerce").astype(int)
    if "pct_chg" in df.columns:
        df["ret"] = pd.to_numeric(df["pct_chg"], errors="coerce") / 100.0
    else:
        df = df.sort_values("trade_date")
        df["ret"] = df["close"].pct_change()
    return df


def _next_session(open_days: list[int], d: int, offset: int = 1) -> int | None:
    idx = None
    for i, day in enumerate(open_days):
        if day > d:
            idx = i
            break
    if idx is None:
        return None
    target = idx + offset - 1
    if target >= len(open_days):
        return None
    return open_days[target]


def forward_index_return(
    index: pd.DataFrame,
    open_days: list[int],
    *,
    event_date: int,
    horizon_sessions: int,
) -> float:
    """HS300 (or loaded index) buy-and-hold return over the same session window as stocks."""
    start = _next_session(open_days, event_date, offset=1)
    end = _next_session(open_days, event_date, offset=horizon_sessions)
    if start is None or end is None:
        return float("nan")
    sub = index.sort_values("trade_date")
    by_date = sub.set_index("trade_date")["close"]
    if start not in by_date.index or end not in by_date.index:
        return float("nan")
    v0, v1 = float(by_date.loc[start]), float(by_date.loc[end])
    if v0 <= 0:
        return float("nan")
    return v1 / v0 - 1.0


def forward_return(
    prices: pd.DataFrame,
    open_days: list[int],
    *,
    ts_code: str,
    event_date: int,
    horizon_sessions: int,
) -> float:
    sub = prices.loc[prices["ts_code"] == ts_code].sort_values("trade_date")
    if sub.empty:
        return float("nan")
    start = _next_session(open_days, event_date, offset=1)
    end = _next_session(open_days, event_date, offset=horizon_sessions)
    if start is None or end is None:
        return float("nan")
    p0 = sub.loc[sub["trade_date"] == start, "close_hfq"]
    p1 = sub.loc[sub["trade_date"] == end, "close_hfq"]
    if p0.empty or p1.empty:
        return float("nan")
    v0, v1 = float(p0.iloc[0]), float(p1.iloc[0])
    if v0 <= 0:
        return float("nan")
    return v1 / v0 - 1.0


def _horizon_session_dates(open_days: list[int], cutoffs: np.ndarray, horizon_sessions: int) -> tuple[np.ndarray, np.ndarray]:
    """Map each cutoff to (start, end) session dates; NaN when out of calendar range."""
    od = np.asarray(open_days, dtype=np.int64)
    start_i = np.searchsorted(od, cutoffs, side="right")
    end_i = start_i + int(horizon_sessions) - 1
    ok = (start_i < len(od)) & (end_i < len(od))
    start = np.where(ok, od[np.minimum(start_i, len(od) - 1)], np.nan)
    end = np.where(ok, od[np.minimum(end_i, len(od) - 1)], np.nan)
    start = start.astype(float)
    end = end.astype(float)
    start[~ok] = np.nan
    end[~ok] = np.nan
    return start, end


def attach_forward_returns(
    panel: pd.DataFrame,
    prices: pd.DataFrame,
    open_days: list[int],
    *,
    ts_code_col: str = "ts_code",
    cutoff_col: str = "cutoff_ymd",
    horizons: dict[str, int] | None = None,
    index: pd.DataFrame | None = None,
) -> pd.DataFrame:
    hz = horizons or {"1m": 21, "3m": 63, "6m": 126}
    out = panel.copy()
    cutoffs = out[cutoff_col].astype(int).to_numpy()
    px = prices[["ts_code", "trade_date", "close_hfq"]].copy()
    px["trade_date"] = pd.to_numeric(px["trade_date"], errors="coerce").astype(int)
    px["ts_code"] = px["ts_code"].astype(str)
    px = px.drop_duplicates(subset=["ts_code", "trade_date"], keep="last")

    idx_close: pd.Series | None = None
    if index is not None:
        idx_close = index.sort_values("trade_date").set_index("trade_date")["close"]

    for label, sessions in hz.items():
        start_ymd, end_ymd = _horizon_session_dates(open_days, cutoffs, sessions)
        work = out[[ts_code_col]].copy()
        work["_start"] = start_ymd
        work["_end"] = end_ymd
        p0 = px.rename(columns={"trade_date": "_start", "close_hfq": "_p0"})
        p1 = px.rename(columns={"trade_date": "_end", "close_hfq": "_p1"})
        work = work.merge(p0[[ts_code_col, "_start", "_p0"]], on=[ts_code_col, "_start"], how="left")
        work = work.merge(p1[[ts_code_col, "_end", "_p1"]], on=[ts_code_col, "_end"], how="left")
        v0 = work["_p0"].astype(float)
        v1 = work["_p1"].astype(float)
        out[f"ret_fwd_{label}"] = np.where((v0 > 0) & v1.notna(), v1 / v0 - 1.0, np.nan)

        if idx_close is not None:
            idx_ret = np.full(len(cutoffs), np.nan, dtype=float)
            for cutoff in np.unique(cutoffs):
                mask = cutoffs == cutoff
                s, e = _horizon_session_dates(open_days, np.array([cutoff]), sessions)
                if np.isnan(s[0]) or np.isnan(e[0]):
                    continue
                si, ei = int(s[0]), int(e[0])
                if si in idx_close.index and ei in idx_close.index:
                    c0, c1 = float(idx_close.loc[si]), float(idx_close.loc[ei])
                    if c0 > 0:
                        idx_ret[mask] = c1 / c0 - 1.0
            out[f"ret_idx_fwd_{label}"] = idx_ret
            out[f"ret_fwd_{label}_excess"] = out[f"ret_fwd_{label}"] - out[f"ret_idx_fwd_{label}"]
    return out
