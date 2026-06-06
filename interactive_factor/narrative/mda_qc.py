"""QC outputs for MD&A A+B enriched panel."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from interactive_factor.config import ARTIFACTS_DIR


def build_mda_ab_qc(
    enriched_df: pd.DataFrame | None = None,
    *,
    enriched_path: Path | None = None,
    out_json: Path | None = None,
    out_corr_csv: Path | None = None,
    out_note_md: Path | None = None,
) -> dict:
    if enriched_df is None:
        enriched_path = enriched_path or (ARTIFACTS_DIR / "mda_hs300_enriched.parquet")
        enriched_df = pd.read_parquet(enriched_path)
    df = enriched_df.copy()
    numeric_cols = [
        c
        for c in (
            "mda_tone",
            "mda_tone_abnormal",
            "fog_index",
            "mda_sim_tfidf_yoy",
            "mda_sim_embed_yoy",
            "mda_sim_blend_yoy",
            "mda_sim_yoy",
            "mda_novelty_yoy",
            "mda_novelty_abn",
            "mda_llm_optimism",
            "mda_llm_risk",
            "mda_llm_obfuscation",
            "mda_llm_emotional_avoidance",
            "mda_llm_forward",
        )
        if c in df.columns
    ]
    corr = df[numeric_cols].apply(pd.to_numeric, errors="coerce").corr() if numeric_cols else pd.DataFrame()

    if out_corr_csv is None:
        out_corr_csv = ARTIFACTS_DIR / "mda_ab_corr_matrix.csv"
    out_corr_csv.parent.mkdir(parents=True, exist_ok=True)
    if not corr.empty:
        corr.to_csv(out_corr_csv, encoding="utf-8-sig")

    qc = {
        "n_rows": int(len(df)),
        "n_stocks": int(df["scode"].nunique()) if "scode" in df.columns and not df.empty else 0,
        "missing_share": {c: float(df[c].isna().mean()) for c in numeric_cols},
        "corr_csv": str(out_corr_csv),
    }
    if "mda_llm_optimism" in df.columns and "mda_tone" in df.columns:
        v = pd.to_numeric(df["mda_llm_optimism"], errors="coerce").corr(pd.to_numeric(df["mda_tone"], errors="coerce"))
        qc["corr_llm_optimism_vs_mda_tone"] = float(v) if pd.notna(v) else float("nan")
    if "mda_llm_obfuscation" in df.columns and "fog_index" in df.columns:
        v = pd.to_numeric(df["mda_llm_obfuscation"], errors="coerce").corr(pd.to_numeric(df["fog_index"], errors="coerce"))
        qc["corr_llm_obfuscation_vs_fog"] = float(v) if pd.notna(v) else float("nan")

    if out_json is None:
        out_json = ARTIFACTS_DIR / "mda_ab_qc_summary.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(qc, ensure_ascii=False, indent=2), encoding="utf-8")

    if out_note_md is None:
        out_note_md = ARTIFACTS_DIR / "mda_ab_qc_note.md"
    lines = [
        "# MD&A A+B QC Note",
        "",
        f"- Rows: {qc['n_rows']}",
        f"- Stocks: {qc['n_stocks']}",
        f"- Corr matrix: `{out_corr_csv}`",
        "",
        "## Key Correlations",
        f"- mda_llm_optimism vs mda_tone: {qc.get('corr_llm_optimism_vs_mda_tone', float('nan'))}",
        f"- mda_llm_obfuscation vs fog_index: {qc.get('corr_llm_obfuscation_vs_fog', float('nan'))}",
    ]
    out_note_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    qc["note_md"] = str(out_note_md)
    return qc
