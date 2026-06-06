"""Portfolio sort / long-short backtest on narrative_gap (HS300 PIT sample)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from interactive_factor.config import ARTIFACTS_DIR
from interactive_factor.market.hs300_io import scode_to_ts_code
from interactive_factor.market.returns import (
    attach_forward_returns,
    load_daily_hfq,
    load_index_daily,
    load_trade_cal,
)
from interactive_factor.market.trade_filters import attach_formation_tradable


def _quintile_labels(values: pd.Series) -> pd.Series:
    ranked = values.rank(method="first")
    return pd.qcut(ranked, 5, labels=[1, 2, 3, 4, 5])


def _ls_summary(ls_df: pd.DataFrame, ret_cols: list[str], *, prefix: str = "") -> dict:
    summary: dict = {}
    pfx = f"{prefix}_" if prefix else ""
    summary[f"{pfx}n_events"] = int(ls_df["anatime"].nunique()) if not ls_df.empty else 0
    for rc in ret_cols:
        part = ls_df.loc[ls_df["ret_col"] == rc]
        if part.empty:
            continue
        summary[f"{pfx}{rc}_ls_ew_mean"] = float(part["ls_ew"].mean())
        std = part["ls_ew"].std(ddof=1)
        summary[f"{pfx}{rc}_ls_ew_t"] = (
            float(part["ls_ew"].mean() / (std / (len(part) ** 0.5))) if std and std > 0 else float("nan")
        )
        summary[f"{pfx}{rc}_ls_vw_mean"] = float(part["ls_vw"].mean())
    return summary


def _portfolio_ls_rows(
    df: pd.DataFrame,
    ret_cols: list[str],
    *,
    gap_col: str,
    use_excess: bool,
) -> pd.DataFrame:
    rows: list[dict] = []
    for anatime, grp in df.groupby("anatime"):
        sub = grp.dropna(subset=[gap_col]).copy()
        if len(sub) < 10:
            continue
        sub["q"] = _quintile_labels(sub[gap_col])
        for rc in ret_cols:
            use_rc = f"{rc}_excess" if use_excess and f"{rc}_excess" in sub.columns else rc
            valid = sub.dropna(subset=[use_rc])
            if valid.empty:
                continue
            ew = valid.groupby("q")[use_rc].mean()
            vw = valid.groupby("q").apply(
                lambda g: (g[use_rc] * g["hs300_weight"].fillna(0)).sum() / g["hs300_weight"].fillna(0).sum()
                if g["hs300_weight"].fillna(0).sum() > 0
                else g[use_rc].mean()
            )
            ls_ew = float(ew.get(5, float("nan")) - ew.get(1, float("nan")))
            ls_vw = float(vw.get(5, float("nan")) - vw.get(1, float("nan")))
            idx_col = rc.replace("ret_fwd_", "ret_idx_fwd_")
            idx_ret = float(valid[idx_col].iloc[0]) if idx_col in valid.columns else float("nan")
            rows.append(
                {
                    "anatime": str(anatime),
                    "ret_col": rc,
                    "n": int(len(valid)),
                    "ls_ew": ls_ew,
                    "ls_vw": ls_vw,
                    "q1_ew": float(ew.get(1, float("nan"))),
                    "q5_ew": float(ew.get(5, float("nan"))),
                    "idx_fwd": idx_ret,
                }
            )
    return pd.DataFrame(rows)


def run_portfolio_backtest(
    panel: pd.DataFrame | None = None,
    *,
    panel_path: Path | None = None,
    gap_col: str = "narrative_gap_interactive",
    out_dir: Path | None = None,
    apply_trade_filter: bool = True,
    report_excess: bool = True,
) -> dict:
    out_dir = out_dir or ARTIFACTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    if panel is None:
        panel_path = panel_path or (ARTIFACTS_DIR / "narrative_gap_hs300.parquet")
        panel = pd.read_parquet(panel_path)
    prices = load_daily_hfq()
    open_days = load_trade_cal()
    idx = load_index_daily()
    df = panel.copy()
    df["ts_code"] = df["scode"].map(scode_to_ts_code)
    df = attach_forward_returns(
        df, prices, open_days, ts_code_col="ts_code", cutoff_col="cutoff_ymd", index=idx
    )
    n_before = len(df)
    if apply_trade_filter:
        df = attach_formation_tradable(df, prices, open_days, ts_code_col="ts_code", cutoff_col="cutoff_ymd")
        df = df.loc[df["tradable_formation"]].copy()
    n_after = len(df)

    ret_cols = [c for c in df.columns if c.startswith("ret_fwd_") and "_excess" not in c and not c.startswith("ret_idx_")]
    if not ret_cols:
        raise ValueError("No forward return columns computed.")

    ls_raw = _portfolio_ls_rows(df, ret_cols, gap_col=gap_col, use_excess=False)
    ls_excess = _portfolio_ls_rows(df, ret_cols, gap_col=gap_col, use_excess=True) if report_excess else pd.DataFrame()

    summary: dict = {
        "n_panel_rows": n_before,
        "n_panel_rows_after_filter": n_after,
        "trade_filter": apply_trade_filter,
        "benchmark": "000300.SH",
    }
    summary.update(_ls_summary(ls_raw, ret_cols))
    if report_excess and not ls_excess.empty:
        for rc in ret_cols:
            part = ls_excess.loc[ls_excess["ret_col"] == rc]
            if part.empty:
                continue
            summary[f"{rc}_idx_fwd_mean"] = float(part["idx_fwd"].mean())
        summary.update(_ls_summary(ls_excess, ret_cols, prefix="excess"))
        summary["excess_note"] = (
            "Within each report date cutoff is shared; EW/VW Q5-Q1 on excess equals raw spread. "
            "Index forward returns are reported per event as idx_fwd_mean."
        )

    out_ls = ls_raw.copy()
    if report_excess and not ls_excess.empty:
        ex = ls_excess.copy()
        ex["ret_col"] = ex["ret_col"] + "_excess_spread"
        out_ls = pd.concat([out_ls, ex], ignore_index=True)

    out_ls.to_csv(out_dir / "backtest_portfolio_ls_by_event.csv", index=False, encoding="utf-8-sig")
    (out_dir / "backtest_portfolio_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary
