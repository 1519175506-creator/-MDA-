#!/usr/bin/env python3
"""Build thesis table drafts from current artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def _read_json(path: Path) -> dict:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate thesis table drafts (CSV + Markdown).")
    p.add_argument("--artifacts", type=str, default="artifacts")
    p.add_argument("--backtest-summary", type=str, default="artifacts/thesis_backtests/thesis_backtest_summary.csv")
    p.add_argument("--out-dir", type=str, default="artifacts/thesis_tables")
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    art = Path(args.artifacts)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    route_a_qc = _read_json(art / "mda_route_a_qc.json")
    ab_qc = _read_json(art / "mda_qc_ab.json")
    merge_qc = _read_json(art / "mda_hs300_enriched_qc.json")
    bt_path = Path(args.backtest_summary)
    bt = pd.read_csv(bt_path) if bt_path.is_file() else pd.DataFrame()

    coverage_rows = []
    route_a_cov = merge_qc.get("route_a_nonnull_share") or merge_qc.get("qc", {}).get("route_a_nonnull_share", {})
    route_b_cov = merge_qc.get("route_b_nonnull_share") or merge_qc.get("qc", {}).get("route_b_nonnull_share", {})
    for k, v in (route_a_cov or {}).items():
        coverage_rows.append({"group": "route_a", "metric": k, "nonnull_share": float(v)})
    for k, v in (route_b_cov or {}).items():
        coverage_rows.append({"group": "route_b", "metric": k, "nonnull_share": float(v)})
    coverage_df = pd.DataFrame(coverage_rows)
    coverage_csv = out_dir / "table_data_coverage.csv"
    coverage_df.to_csv(coverage_csv, index=False, encoding="utf-8-sig")

    corr_path = art / "mda_llm_vs_a_corr.csv"
    corr_df = pd.read_csv(corr_path, index_col=0) if corr_path.is_file() else pd.DataFrame()
    corr_long = (
        corr_df.stack().rename("corr").reset_index().rename(columns={"level_0": "row", "level_1": "col"})
        if not corr_df.empty
        else pd.DataFrame(columns=["row", "col", "corr"])
    )
    corr_long_csv = out_dir / "table_corr_llm_vs_route_a_long.csv"
    corr_long.to_csv(corr_long_csv, index=False, encoding="utf-8-sig")

    bt_csv = out_dir / "table_backtest_main_and_robust.csv"
    bt.to_csv(bt_csv, index=False, encoding="utf-8-sig")

    md_lines = [
        "# Thesis Table Drafts",
        "",
        "## Table A. MD&A Feature Coverage",
        f"- Rows in enriched panel: {merge_qc.get('n_rows', merge_qc.get('rows', 'NA'))}",
        f"- Route A feature rows: {route_a_qc.get('n_rows', 'NA')}",
        f"- Coverage CSV: `{coverage_csv}`",
        "",
        "## Table B. LLM vs Route A Correlation",
        f"- Correlation CSV (long): `{corr_long_csv}`",
        f"- Key corr (optimism vs tone): {ab_qc.get('corr_llm_optimism_vs_mda_tone', 'NA')}",
        f"- Key corr (obfuscation vs fog): {ab_qc.get('corr_llm_obfuscation_vs_fog', 'NA')}",
        "",
        "## Table C. Main + Robust Backtests",
        f"- Backtest summary CSV: `{bt_csv}`",
        f"- Number of model specs: {int(len(bt)) if not bt.empty else 0}",
        "",
        "## Notes",
        "- Current LLM coverage is partial during API running; rerun this script after full labeling to refresh tables.",
        "- All outputs are draft-ready and can be pasted into thesis appendix/main text after formatting.",
        "",
    ]
    out_md = out_dir / "thesis_table_drafts.md"
    out_md.write_text("\n".join(md_lines), encoding="utf-8")

    summary = {
        "coverage_csv": str(coverage_csv),
        "corr_long_csv": str(corr_long_csv),
        "backtest_csv": str(bt_csv),
        "draft_md": str(out_md),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
