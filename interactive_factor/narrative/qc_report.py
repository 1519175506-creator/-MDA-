"""QC summary and extreme-case export for narrative gap thesis section."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from interactive_factor.config import ARTIFACTS_DIR, MIN_QUESTIONS_PERIOD, NARRATIVE_WINDOW_DAYS
from interactive_factor.narrative.align import months_in_window, normalize_scode, window_bounds


def _gap_for_window(
    keys: pd.DataFrame,
    mda: pd.DataFrame,
    monthly: pd.DataFrame,
    *,
    window_days: int,
    min_questions: int,
) -> pd.Series:
    mp = monthly.copy()
    mp["scode"] = mp["scode"].map(normalize_scode)
    mp["year_month"] = mp["year_month"].astype(str)
    factor_col = "factor_c_basic_minus_spec_soft"
    mda_map = mda.set_index(["scode", "anatime"])["mda_tone"]
    gaps: list[float] = []
    idx: list[tuple] = []
    for rec in keys.itertuples(index=False):
        scode = normalize_scode(getattr(rec, "scode"))
        anatime = pd.Timestamp(getattr(rec, "anatime"))
        if scode is None:
            continue
        start, end = window_bounds(anatime, window_days=window_days)
        months = months_in_window(start, end)
        sub = mp.loc[(mp["scode"] == scode) & (mp["year_month"].isin(months))]
        n_q = float(sub["n_questions"].sum()) if not sub.empty else 0.0
        if n_q < min_questions:
            continue
        w = sub["n_questions"].astype(float)
        fc = sub[factor_col].astype(float)
        narrative = float((fc * w).sum() / w.sum()) if w.sum() > 0 else float("nan")
        tone = mda_map.get((scode, anatime))
        if tone is None or pd.isna(tone):
            continue
        gaps.append(float(narrative - tone))
        idx.append((scode, anatime))
    return pd.Series(gaps, index=pd.MultiIndex.from_tuples(idx, names=["scode", "anatime"]))


def build_narrative_qc_report(
    gap_panel: pd.DataFrame,
    mda_period: pd.DataFrame,
    *,
    monthly_panel: pd.DataFrame | None = None,
    out_dir: Path | None = None,
    top_n: int = 20,
    robustness_sample: int = 300,
) -> dict:
    out_dir = out_dir or ARTIFACTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    gap = gap_panel.copy()
    summary: dict = {
        "n_mda_rows": int(len(mda_period)),
        "n_gap_rows": int(len(gap)),
        "n_stocks": int(gap["scode"].nunique()) if "scode" in gap.columns and not gap.empty else 0,
    }
    if not gap.empty and "narrative_gap_interactive" in gap.columns:
        g = gap["narrative_gap_interactive"].dropna()
        summary["gap_interactive_mean"] = float(g.mean())
        summary["gap_interactive_std"] = float(g.std())
        summary["gap_interactive_p25"] = float(g.quantile(0.25))
        summary["gap_interactive_p75"] = float(g.quantile(0.75))

    if "guba_narrative" in gap.columns:
        summary["n_with_guba"] = int(gap["guba_narrative"].notna().sum())
    if "interactive_n_questions" in gap.columns:
        nq = gap["interactive_n_questions"].dropna()
        summary["n_questions_mean"] = float(nq.mean())
        summary["n_questions_median"] = float(nq.median())
    if "guba_post_count" in gap.columns:
        gc = gap["guba_post_count"].dropna()
        if len(gc):
            summary["guba_post_count_mean"] = float(gc.mean())

    summary["disclaimer"] = (
        "指标衡量 MD&A 与互动/股吧叙事背离，非财报造假认定；样本为 MD&A 与互动窗口交集，非全 A 股。"
    )

    (out_dir / "narrative_qc_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    if monthly_panel is not None and not gap.empty:
        keys = gap[["scode", "anatime"]].drop_duplicates()
        if len(keys) > robustness_sample:
            keys = keys.sample(n=robustness_sample, random_state=42)
        base = gap.set_index(["scode", "anatime"])["narrative_gap_interactive"]
        robust: dict[str, Any] = {
            "baseline_window_days": NARRATIVE_WINDOW_DAYS,
            "baseline_min_questions": MIN_QUESTIONS_PERIOD,
            "sample_size": int(len(keys)),
        }
        for w in (60, 120):
            alt = _gap_for_window(keys, mda_period, monthly_panel, window_days=w, min_questions=MIN_QUESTIONS_PERIOD)
            common = base.index.intersection(alt.index)
            if len(common) >= 10:
                robust[f"corr_gap_w{w}"] = float(base.loc[common].corr(alt.loc[common]))
        for mq in (3, 10):
            alt = _gap_for_window(
                keys,
                mda_period,
                monthly_panel,
                window_days=NARRATIVE_WINDOW_DAYS,
                min_questions=mq,
            )
            robust[f"n_pairs_min_questions_{mq}"] = int(len(alt))
        (out_dir / "narrative_robustness.json").write_text(
            json.dumps(robust, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        summary["robustness"] = robust

    if gap.empty or "narrative_gap_interactive" not in gap.columns:
        return summary

    cols = [
        c
        for c in (
            "scode",
            "anatime",
            "mda_tone",
            "interactive_narrative",
            "narrative_gap_interactive",
            "interactive_n_questions",
            "guba_narrative",
            "narrative_gap_guba",
            "mda_text_path",
        )
        if c in gap.columns
    ]
    sub = gap[cols].dropna(subset=["narrative_gap_interactive"])
    hi = sub.nlargest(top_n, "narrative_gap_interactive")
    lo = sub.nsmallest(top_n, "narrative_gap_interactive")
    hi.to_csv(out_dir / "narrative_gap_top_high.csv", index=False, encoding="utf-8-sig")
    lo.to_csv(out_dir / "narrative_gap_top_low.csv", index=False, encoding="utf-8-sig")

    cases: list[dict] = []
    for label, part in (("high_gap", hi.head(3)), ("low_gap", lo.head(3))):
        for row in part.itertuples(index=False):
            case: dict = {
                "case_type": label,
                "scode": getattr(row, "scode"),
                "anatime": str(getattr(row, "anatime")),
                "narrative_gap_interactive": float(getattr(row, "narrative_gap_interactive")),
            }
            tp = getattr(row, "mda_text_path", None)
            if tp and Path(str(tp)).is_file():
                text = Path(str(tp)).read_text(encoding="utf-8", errors="ignore")[:1500]
                case["mda_excerpt"] = text
            cases.append(case)
    (out_dir / "narrative_case_studies.json").write_text(
        json.dumps(cases, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary
