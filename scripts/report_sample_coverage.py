"""Report ann_period coverage and effective regression N for thesis sample window."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from interactive_factor.narrative.align import filter_anatime_years, normalize_scode

BASE_COLS = ["ln_mcap", "bm", "mom_6m"]
GAP_COLS = [
    "narrative_gap_interactive",
    "narrative_gap_guba",
    "gap_llm_optimism_x_interactive",
]
FULL_COLS = BASE_COLS + GAP_COLS
Y_COLS = ("Tail5", "Tail20", "JumpRV80")


def _exchange(scode: str) -> str:
    s = str(scode).zfill(6)
    if s.startswith(("6", "9")):
        return "SSE"
    if s.startswith(("0", "2", "3")):
        return "SZSE"
    return "OTHER"


def ann_coverage(scope: pd.DataFrame, ann: pd.DataFrame) -> pd.DataFrame:
    scope = scope.copy()
    scope["scode"] = scope["scode"].map(normalize_scode)
    scope["anatime"] = pd.to_datetime(scope["anatime"])
    scope["year"] = scope["anatime"].dt.year
    scope["exchange"] = scope["scode"].map(_exchange)
    scope["key"] = scope["scode"].astype(str) + "|" + scope["anatime"].astype(str)

    ann = ann.copy()
    ann["scode"] = ann["scode"].map(normalize_scode)
    ann["anatime"] = pd.to_datetime(ann["anatime"])
    ann_keys = set(ann["scode"].astype(str) + "|" + ann["anatime"].astype(str))
    scope["has_ann"] = scope["key"].isin(ann_keys)
    return scope


def _regression_n(panel: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for y in Y_COLS:
        if y not in panel.columns:
            continue
        for spec, cols in [
            ("main_logit_gap_llm_x_int", FULL_COLS),
            ("tail20_guba", BASE_COLS + ["narrative_gap_guba"]),
            ("tail20_abnormal", BASE_COLS + ["gap_abnormal"]),
        ]:
            use_cols = [c for c in cols if c in panel.columns]
            sub = panel[[y] + use_cols + ["anatime", "scode"]].dropna()
            rows.append({"spec": spec, "y": y, "n_obs": int(len(sub))})
    q60 = panel["interactive_n_questions"].quantile(0.60) if "interactive_n_questions" in panel.columns else np.nan
    if (
        pd.notna(q60)
        and "gap_llm_optimism_x_interactive" in panel.columns
        and "ret_fwd_3m_excess" in panel.columns
    ):
        hi = panel.loc[
            (panel["interactive_n_questions"] >= q60) & panel["gap_llm_optimism_x_interactive"].notna()
        ]
        sub = hi[["ret_fwd_3m_excess", "gap_llm_optimism_x_interactive"] + BASE_COLS + ["anatime"]].dropna()
        rows.append({"spec": "fwd3m_llm_x_int_hi_p60", "y": "ret_fwd_3m_excess", "n_obs": int(len(sub))})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--year-start", type=int, default=2017)
    ap.add_argument("--year-end", type=int, default=2024)
    ap.add_argument("--scope", default="artifacts/mda_hs300_scope_2015_2024.parquet")
    ap.add_argument("--ann-period", default="artifacts/ann_period_2017_2024.parquet")
    ap.add_argument(
        "--tail-panel",
        default="artifacts/thesis_teacher_concerns_2017_2024/panel_tail_jump.parquet",
    )
    ap.add_argument("--out-dir", default="artifacts/diagnostics")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    scope = filter_anatime_years(
        pd.read_parquet(args.scope),
        year_start=int(args.year_start),
        year_end=int(args.year_end),
    )
    ann_path = Path(args.ann_period)
    ann = pd.read_parquet(ann_path) if ann_path.is_file() else pd.DataFrame(columns=["scode", "anatime"])
    cov = ann_coverage(scope, ann)

    summary = {
        "year_start": int(args.year_start),
        "year_end": int(args.year_end),
        "scope_windows": int(len(cov)),
        "ann_period_windows": int(len(ann)),
        "ann_coverage": float(cov["has_ann"].mean()),
        "ann_covered": int(cov["has_ann"].sum()),
        "ann_missing": int((~cov["has_ann"]).sum()),
    }

    by_year = (
        cov.groupby("year")
        .agg(scope_n=("has_ann", "size"), covered=("has_ann", "sum"))
        .assign(missing=lambda x: x.scope_n - x.covered, coverage=lambda x: x.covered / x.scope_n)
    )
    by_ex = (
        cov.groupby("exchange")
        .agg(scope_n=("has_ann", "size"), covered=("has_ann", "sum"))
        .assign(missing=lambda x: x.scope_n - x.covered, coverage=lambda x: x.covered / x.scope_n)
    )
    by_ye = (
        cov.groupby(["year", "exchange"])
        .agg(scope_n=("has_ann", "size"), covered=("has_ann", "sum"))
        .assign(missing=lambda x: x.scope_n - x.covered, coverage=lambda x: x.covered / x.scope_n)
    )

    reg_n = pd.DataFrame()
    tail_path = Path(args.tail_panel)
    if tail_path.is_file():
        panel = filter_anatime_years(
            pd.read_parquet(tail_path),
            year_start=int(args.year_start),
            year_end=int(args.year_end),
        )
        summary["tail_panel_rows"] = int(len(panel))
        summary["tail_panel_stocks"] = int(panel["scode"].nunique())
        summary["tail_panel_anatime"] = int(panel["anatime"].nunique())
        reg_n = _regression_n(panel)
        reg_n.to_csv(out_dir / f"regression_n_{args.year_start}_{args.year_end}.csv", index=False, encoding="utf-8-sig")

    cov.loc[~cov["has_ann"], ["scode", "anatime", "year", "exchange"]].to_csv(
        out_dir / f"ann_period_missing_{args.year_start}_{args.year_end}.csv",
        index=False,
        encoding="utf-8-sig",
    )
    by_year.to_csv(out_dir / f"ann_coverage_by_year_{args.year_start}_{args.year_end}.csv", encoding="utf-8-sig")
    by_ex.to_csv(out_dir / f"ann_coverage_by_exchange_{args.year_start}_{args.year_end}.csv", encoding="utf-8-sig")
    by_ye.to_csv(out_dir / f"ann_coverage_by_year_exchange_{args.year_start}_{args.year_end}.csv", encoding="utf-8-sig")

    md_lines = [
        f"# 样本窗口 {args.year_start}–{args.year_end} 覆盖率与回归 N",
        "",
        "## ann_period 覆盖率",
        "",
        f"- MDA scope 窗口：**{summary['scope_windows']:,}**",
        f"- ann_period 已覆盖：**{summary['ann_covered']:,}**（{summary['ann_coverage']:.1%}）",
        f"- 缺失：**{summary['ann_missing']:,}**",
        "",
        "### 按年",
        "",
        by_year.to_string(),
        "",
        "### 按 Exchange",
        "",
        by_ex.to_string(),
        "",
        "### 年 × Exchange",
        "",
        by_ye.to_string(),
        "",
    ]
    if not reg_n.empty:
        md_lines += [
            "## 有效回归 N（tail_jump 面板，listwise dropna）",
            "",
            reg_n.to_string(index=False),
            "",
        ]
    md_path = out_dir / f"sample_coverage_{args.year_start}_{args.year_end}.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    (out_dir / f"sample_coverage_{args.year_start}_{args.year_end}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if not reg_n.empty:
        print("\nRegression N:\n", reg_n.to_string(index=False))


if __name__ == "__main__":
    main()
