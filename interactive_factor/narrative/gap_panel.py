"""Merge MD&A, interactive, guba into narrative gap panel."""

from __future__ import annotations

import json
from pathlib import Path

import exchange_calendars as ec
import pandas as pd

from interactive_factor.config import ARTIFACTS_DIR
from interactive_factor.narrative.align import normalize_scode


def _score_0_10_to_centered(x: pd.Series) -> pd.Series:
    """Map 0-10 score to [-1, 1] for gap comparability."""
    v = pd.to_numeric(x, errors="coerce")
    return (v / 5.0) - 1.0


def _sim_0_1_to_centered(x: pd.Series) -> pd.Series:
    """Map similarity in [0,1] to [-1,1] for gap comparability."""
    v = pd.to_numeric(x, errors="coerce")
    return (v * 2.0) - 1.0


def _zscore(s: pd.Series) -> pd.Series:
    v = pd.to_numeric(s, errors="coerce")
    mu = v.mean()
    sd = v.std(ddof=0)
    if pd.isna(sd) or float(sd) == 0.0:
        return pd.Series(0.0, index=v.index, dtype="float64")
    return (v - mu) / sd


def _last_trading_day_ymd(anatime: pd.Timestamp, cal) -> int:
    end = pd.Timestamp(anatime).normalize()
    start = end.replace(day=1)
    sessions = cal.sessions_in_range(start, end)
    if len(sessions) == 0:
        return int(end.strftime("%Y%m%d"))
    d = sessions[-1]
    return int(pd.Timestamp(d).strftime("%Y%m%d"))


def build_narrative_gap_panel(
    mda_period: pd.DataFrame,
    interactive_period: pd.DataFrame,
    guba_period: pd.DataFrame | None = None,
    *,
    out_parquet: Path | None = None,
    out_xlsx: Path | None = None,
) -> pd.DataFrame:
    mda = mda_period.copy()
    mda["scode"] = mda["scode"].map(normalize_scode)
    mda["anatime"] = pd.to_datetime(mda["anatime"])
    ip = interactive_period.copy()
    ip["scode"] = ip["scode"].map(normalize_scode)
    ip["anatime"] = pd.to_datetime(ip["anatime"])

    panel = mda.merge(ip, on=["scode", "anatime"], how="inner", suffixes=("", "_ip"))
    if guba_period is not None and not guba_period.empty:
        gp = guba_period.copy()
        gp["scode"] = gp["scode"].map(normalize_scode)
        gp["anatime"] = pd.to_datetime(gp["anatime"])
        panel = panel.merge(gp, on=["scode", "anatime"], how="left", suffixes=("", "_guba"))

    panel["narrative_gap_interactive"] = panel["interactive_narrative"] - panel["mda_tone"]
    if "mda_tone_abnormal" in panel.columns:
        panel["gap_abnormal"] = panel["interactive_narrative"] - panel["mda_tone_abnormal"]
    if "mda_llm_optimism" in panel.columns:
        panel["gap_llm_optimism"] = panel["interactive_narrative"] - _score_0_10_to_centered(panel["mda_llm_optimism"])
    if "mda_llm_forward" in panel.columns:
        panel["gap_llm_forward"] = panel["interactive_narrative"] - _score_0_10_to_centered(panel["mda_llm_forward"])
    if "mda_llm_obfuscation" in panel.columns:
        panel["gap_llm_obfuscation"] = panel["interactive_narrative"] - _score_0_10_to_centered(panel["mda_llm_obfuscation"])
    if "mda_sim_yoy" in panel.columns:
        panel["mda_sim_centered"] = _sim_0_1_to_centered(panel["mda_sim_yoy"])
        panel["gap_mda_sim"] = panel["interactive_narrative"] - panel["mda_sim_centered"]
    if "mda_novelty_yoy" in panel.columns:
        panel["mda_novelty_centered"] = _sim_0_1_to_centered(panel["mda_novelty_yoy"])
        panel["gap_mda_novelty"] = panel["interactive_narrative"] - panel["mda_novelty_centered"]
    if "mda_novelty_abn" in panel.columns:
        panel["gap_mda_novelty_abn"] = panel["interactive_narrative"] - pd.to_numeric(panel["mda_novelty_abn"], errors="coerce")
    if "gap_llm_optimism" in panel.columns and "mda_sim_yoy" in panel.columns:
        # Emphasize periods where current MD&A differs more from last year.
        panel["gap_llm_optimism_simadj"] = panel["gap_llm_optimism"] * (1.0 - pd.to_numeric(panel["mda_sim_yoy"], errors="coerce"))
    if "gap_llm_optimism" in panel.columns:
        panel["gap_llm_optimism_x_interactive"] = panel["gap_llm_optimism"] * pd.to_numeric(panel["interactive_narrative"], errors="coerce")
    if "gap_llm_optimism" in panel.columns and "mda_novelty_yoy" in panel.columns:
        panel["gap_llm_optimism_x_simnovel"] = panel["gap_llm_optimism"] * pd.to_numeric(panel["mda_novelty_yoy"], errors="coerce")
    if "guba_narrative" in panel.columns:
        panel["narrative_gap_guba"] = panel["guba_narrative"] - panel["mda_tone"]

    if "ann_llm_optimism" in panel.columns:
        panel["ann_narrative"] = _score_0_10_to_centered(panel["ann_llm_optimism"])
        panel["gap_interactive_vs_ann"] = panel["interactive_narrative"] - panel["ann_narrative"]
        if "mda_llm_optimism" in panel.columns:
            mda_anchor = _score_0_10_to_centered(panel["mda_llm_optimism"])
        else:
            mda_anchor = pd.to_numeric(panel["mda_tone"], errors="coerce")
        panel["gap_mda_vs_ann"] = mda_anchor - panel["ann_narrative"]
        if "gap_llm_optimism" in panel.columns:
            panel["gap_llm_optimism_vs_ann"] = panel["gap_llm_optimism"] - panel["ann_narrative"]
            panel["gap_llm_optimism_vs_ann_x_interactive"] = (
                panel["gap_llm_optimism_vs_ann"] * pd.to_numeric(panel["interactive_narrative"], errors="coerce")
            )
    else:
        mda_anchor = _score_0_10_to_centered(panel["mda_llm_optimism"]) if "mda_llm_optimism" in panel.columns else pd.to_numeric(
            panel.get("mda_tone"), errors="coerce"
        )

    # Announcement content/tone channels for direct regressions.
    risk_dims = []
    if "ann_llm_optimism_risk" in panel.columns:
        risk_dims.append(_score_0_10_to_centered(panel["ann_llm_optimism_risk"]))
    if "ann_llm_risk_under_disclosure" in panel.columns:
        risk_dims.append(_score_0_10_to_centered(panel["ann_llm_risk_under_disclosure"]))
    if "ann_llm_obfuscation_risk" in panel.columns:
        risk_dims.append(_score_0_10_to_centered(panel["ann_llm_obfuscation_risk"]))
    if risk_dims:
        risk_df = pd.concat(risk_dims, axis=1)
        panel["ann_tone_signal_raw"] = risk_df.mean(axis=1, skipna=True)
        panel["ann_tone_signal_z"] = _zscore(panel["ann_tone_signal_raw"])
        if "ann_event_type" in panel.columns:
            panel["ann_event_type"] = panel["ann_event_type"].astype(str).str.strip()
            panel["ann_report_year"] = pd.to_datetime(panel["anatime"], errors="coerce").dt.year
            panel["ann_tone_residual"] = (
                panel.groupby(["ann_event_type", "ann_report_year"], dropna=False)["ann_tone_signal_raw"]
                .transform(_zscore)
                .astype("float64")
            )
        else:
            panel["ann_tone_residual"] = panel["ann_tone_signal_z"]
        panel["ann_tone_signal_x_interactive"] = panel["ann_tone_signal_z"] * pd.to_numeric(
            panel["interactive_narrative"], errors="coerce"
        )
        panel["ann_tone_residual_x_interactive"] = panel["ann_tone_residual"] * pd.to_numeric(
            panel["interactive_narrative"], errors="coerce"
        )
        panel["gap_interactive_vs_ann_tone"] = pd.to_numeric(panel["interactive_narrative"], errors="coerce") - panel[
            "ann_tone_signal_z"
        ]
        panel["gap_mda_vs_ann_tone"] = pd.to_numeric(mda_anchor, errors="coerce") - panel["ann_tone_signal_z"]

    if "ann_event_polarity" in panel.columns:
        polarity = pd.to_numeric(panel["ann_event_polarity"], errors="coerce").clip(-1, 1)
        if "ann_event_materiality" in panel.columns:
            materiality = _score_0_10_to_centered(panel["ann_event_materiality"])
        else:
            materiality = pd.Series(1.0, index=panel.index, dtype="float64")
        panel["ann_content_signal"] = polarity * materiality
        panel["ann_content_signal_x_interactive"] = panel["ann_content_signal"] * pd.to_numeric(
            panel["interactive_narrative"], errors="coerce"
        )

    cal = ec.get_calendar("XSHG")
    panel["cutoff_ymd"] = [
        _last_trading_day_ymd(t, cal) for t in panel["anatime"]
    ]

    export = panel.rename(
        columns={
            "scode": "stock_code",
            "cutoff_ymd": "截止日",
            "interactive_n_questions": "n_questions",
            "interactive_narrative": "factor_c_basic_minus_spec_soft",
            "mda_tone": "mda_tone",
            "narrative_gap_interactive": "narrative_gap_interactive",
        }
    )

    if out_parquet is None:
        out_parquet = ARTIFACTS_DIR / "narrative_gap_panel.parquet"
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(out_parquet, index=False)

    if out_xlsx is None:
        out_xlsx = ARTIFACTS_DIR / "narrative_gap_panel.xlsx"
    xcols = [
        "stock_code",
        "截止日",
        "n_questions",
        "mda_tone",
        "factor_c_basic_minus_spec_soft",
        "narrative_gap_interactive",
    ]
    for col in (
        "gap_abnormal",
        "gap_llm_optimism",
        "gap_llm_forward",
        "gap_llm_obfuscation",
        "gap_mda_sim",
        "gap_mda_novelty",
        "gap_mda_novelty_abn",
        "gap_llm_optimism_simadj",
        "gap_llm_optimism_x_interactive",
        "gap_llm_optimism_x_simnovel",
        "ann_narrative",
        "gap_interactive_vs_ann",
        "gap_mda_vs_ann",
        "gap_llm_optimism_vs_ann",
        "gap_llm_optimism_vs_ann_x_interactive",
        "ann_content_signal",
        "ann_content_signal_x_interactive",
        "ann_tone_signal_raw",
        "ann_tone_signal_z",
        "ann_tone_residual",
        "ann_tone_signal_x_interactive",
        "ann_tone_residual_x_interactive",
        "gap_interactive_vs_ann_tone",
        "gap_mda_vs_ann_tone",
    ):
        if col in export.columns:
            xcols.append(col)
    if "guba_narrative" in export.columns:
        xcols.extend(["guba_narrative", "narrative_gap_guba", "guba_post_count"])
    for col in ("ann_count", "ann_narrative", "gap_interactive_vs_ann", "gap_mda_vs_ann", "gap_llm_optimism_vs_ann"):
        if col in export.columns:
            xcols.append(col)
    xdf = export[[c for c in xcols if c in export.columns]]
    xdf.to_excel(out_xlsx, index=False)

    spec_path = ARTIFACTS_DIR / "narrative_alignment_spec.json"
    from interactive_factor.narrative.align import alignment_spec_dict

    spec_path.write_text(
        json.dumps(alignment_spec_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return panel
