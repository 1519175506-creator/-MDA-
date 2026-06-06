#!/usr/bin/env python3
"""Run baseline and robustness backtests for thesis gap variables."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from interactive_factor.market.backtest_portfolio import run_portfolio_backtest
from interactive_factor.market.backtest_regression import run_regression_backtest


def _default_panel() -> Path:
    return Path("artifacts/narrative_gap_hs300_v2.parquet")


def _default_out_dir() -> Path:
    return Path("artifacts/thesis_backtests")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Batch run thesis backtests by gap variable.")
    p.add_argument("--panel", type=str, default=str(_default_panel()))
    p.add_argument("--out-dir", type=str, default=str(_default_out_dir()))
    p.add_argument(
        "--gap-cols",
        type=str,
        default="narrative_gap_interactive,gap_abnormal,gap_llm_optimism,gap_llm_forward,gap_llm_obfuscation",
        help="Comma-separated gap columns.",
    )
    p.add_argument("--ret-col", type=str, default="ret_fwd_3m_excess")
    p.add_argument("--no-trade-filter", action="store_true")
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    panel_path = Path(args.panel)
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    apply_trade_filter = not bool(args.no_trade_filter)

    panel = pd.read_parquet(panel_path)
    gap_cols = [c.strip() for c in str(args.gap_cols).split(",") if c.strip()]
    valid_gap_cols = [c for c in gap_cols if c in panel.columns]
    skipped_gap_cols = [c for c in gap_cols if c not in panel.columns]

    rows: list[dict] = []
    for gap_col in valid_gap_cols:
        sub_out = out_root / gap_col
        sub_out.mkdir(parents=True, exist_ok=True)

        port = run_portfolio_backtest(
            panel=panel,
            gap_col=gap_col,
            out_dir=sub_out,
            apply_trade_filter=apply_trade_filter,
            report_excess=True,
        )
        reg = run_regression_backtest(
            panel=panel,
            gap_col=gap_col,
            ret_col=str(args.ret_col),
            out_dir=sub_out,
            apply_trade_filter=apply_trade_filter,
        )
        row = {
            "gap_col": gap_col,
            "n_panel_rows_after_filter": port.get("n_panel_rows_after_filter"),
            "ret_col": str(args.ret_col),
            "gap_coef": reg.get("gap_coef"),
            "gap_t": reg.get("gap_t"),
            "r2": reg.get("r2"),
            "n_obs": reg.get("n_obs"),
            "ret_fwd_1m_excess_ls_ew_mean": port.get("excess_ret_fwd_1m_ls_ew_mean"),
            "ret_fwd_3m_excess_ls_ew_mean": port.get("excess_ret_fwd_3m_ls_ew_mean"),
            "ret_fwd_6m_excess_ls_ew_mean": port.get("excess_ret_fwd_6m_ls_ew_mean"),
            "ret_fwd_3m_excess_ls_ew_t": port.get("excess_ret_fwd_3m_ls_ew_t"),
            "status": "ok" if "error" not in reg else "reg_error",
        }
        rows.append(row)

    summary_df = pd.DataFrame(rows)
    summary_csv = out_root / "thesis_backtest_summary.csv"
    summary_df.to_csv(summary_csv, index=False, encoding="utf-8-sig")

    meta = {
        "panel": str(panel_path),
        "out_dir": str(out_root),
        "gap_cols_requested": gap_cols,
        "gap_cols_ran": valid_gap_cols,
        "gap_cols_skipped": skipped_gap_cols,
        "ret_col": str(args.ret_col),
        "trade_filter": apply_trade_filter,
        "summary_csv": str(summary_csv),
    }
    (out_root / "thesis_backtest_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
