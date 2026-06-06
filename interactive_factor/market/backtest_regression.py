"""Panel regression: forward return ~ narrative_gap + controls (cluster by anatime)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from interactive_factor.config import ARTIFACTS_DIR, THESIS_MARKET_DIR
from interactive_factor.market.hs300_io import scode_to_ts_code
from interactive_factor.market.returns import (
    attach_forward_returns,
    load_daily_hfq,
    load_index_daily,
    load_trade_cal,
)
from interactive_factor.market.trade_filters import attach_formation_tradable


def _load_daily_basic() -> pd.DataFrame:
    fp = THESIS_MARKET_DIR / "daily_basic_hs300.parquet"
    if not fp.is_file():
        return pd.DataFrame()
    df = pd.read_parquet(fp)
    df["trade_date"] = pd.to_numeric(df["trade_date"], errors="coerce").astype(int)
    df["ts_code"] = df["ts_code"].astype(str)
    return df


def _controls_at_event(basic: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    if basic.empty:
        out = panel.copy()
        out["ln_mcap"] = np.nan
        out["bm"] = np.nan
        out["mom_6m"] = np.nan
        return out
    out = panel.copy()
    ln_mcap: list[float] = []
    bm: list[float] = []
    for row in out.itertuples(index=False):
        tc = str(getattr(row, "ts_code"))
        cutoff = int(getattr(row, "cutoff_ymd"))
        sub = basic.loc[(basic["ts_code"] == tc) & (basic["trade_date"] <= cutoff)].sort_values("trade_date")
        if sub.empty:
            ln_mcap.append(float("nan"))
            bm.append(float("nan"))
            continue
        last = sub.iloc[-1]
        mv = float(last.get("total_mv") or np.nan)
        pb = float(last.get("pb") or np.nan)
        ln_mcap.append(np.log(mv) if mv > 0 else float("nan"))
        bm.append(1.0 / pb if pb and pb > 0 else float("nan"))
    out["ln_mcap"] = ln_mcap
    out["bm"] = bm
    prices = load_daily_hfq()
    open_days = load_trade_cal()
    mom: list[float] = []
    for row in out.itertuples(index=False):
        tc = str(getattr(row, "ts_code"))
        cutoff = int(getattr(row, "cutoff_ymd"))
        sub = prices.loc[prices["ts_code"] == tc].sort_values("trade_date")
        past = sub.loc[sub["trade_date"] <= cutoff, "close_hfq"]
        if len(past) < 127:
            mom.append(float("nan"))
            continue
        mom.append(float(past.iloc[-1] / past.iloc[-126] - 1.0))
    out["mom_6m"] = mom
    return out


def run_regression_backtest(
    panel: pd.DataFrame | None = None,
    *,
    panel_path: Path | None = None,
    gap_col: str = "narrative_gap_interactive",
    ret_col: str = "ret_fwd_3m_excess",
    out_dir: Path | None = None,
    apply_trade_filter: bool = True,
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
    if apply_trade_filter:
        df = attach_formation_tradable(df, prices, open_days, ts_code_col="ts_code", cutoff_col="cutoff_ymd")
        df = df.loc[df["tradable_formation"]].copy()
    df = _controls_at_event(_load_daily_basic(), df)

    use = df.dropna(subset=[ret_col, gap_col]).copy()
    for c in ("ln_mcap", "bm", "mom_6m"):
        if c in use.columns:
            med = use[c].median()
            if pd.notna(med):
                use[c] = use[c].fillna(med)

    reg_cols = [gap_col]
    for c in ("ln_mcap", "bm", "mom_6m"):
        if c in use.columns and use[c].notna().sum() >= 10:
            reg_cols.append(c)

    y = use[ret_col].astype(float)
    X = sm.add_constant(use[reg_cols].astype(float))
    if len(use) < 30 or X.shape[1] < 2:
        summary = {
            "error": f"insufficient rows or controls for regression: n={len(use)}, cols={list(X.columns)}",
            "note": "Run `ifactor market-download --p1-only` for daily_basic controls.",
        }
        (out_dir / "backtest_regression_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return summary

    cluster = use["anatime"].astype(str)
    model = sm.OLS(y, X, missing="drop").fit(cov_type="cluster", cov_kwds={"groups": cluster})

    coef_table = pd.DataFrame(
        {
            "coef": model.params,
            "t": model.tvalues,
            "p": model.pvalues,
        }
    )
    coef_table.to_csv(out_dir / "backtest_regression_coefs.csv", encoding="utf-8-sig")

    summary = {
        "n_obs": int(model.nobs),
        "r2": float(model.rsquared),
        "ret_col": ret_col,
        "trade_filter": apply_trade_filter,
        "benchmark": "000300.SH",
        "gap_col": gap_col,
        "gap_coef": float(model.params.get(gap_col, float("nan"))),
        "gap_t": float(model.tvalues.get(gap_col, float("nan"))),
        "cluster": "anatime",
    }
    (out_dir / "backtest_regression_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary
