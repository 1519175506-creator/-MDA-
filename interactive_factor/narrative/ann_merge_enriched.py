"""Merge announcement period LLM scores into MD&A enriched panel."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from interactive_factor.config import ARTIFACTS_DIR
from interactive_factor.narrative.ann_llm_labeling import labels_jsonl_to_df


def merge_ann_enriched(
    *,
    mda_enriched_path: Path | None = None,
    ann_period_path: Path | None = None,
    llm_jsonl_path: Path | None = None,
    out_parquet: Path | None = None,
    out_qc_json: Path | None = None,
) -> tuple[pd.DataFrame, dict]:
    mda_enriched_path = mda_enriched_path or (ARTIFACTS_DIR / "mda_hs300_enriched.parquet")
    ann_period_path = ann_period_path or (ARTIFACTS_DIR / "ann_period.parquet")
    llm_jsonl_path = llm_jsonl_path or (ARTIFACTS_DIR / "labels_ann_llm.jsonl")

    out = pd.read_parquet(mda_enriched_path)
    out["anatime"] = pd.to_datetime(out["anatime"], errors="coerce")

    if ann_period_path.is_file():
        ap = pd.read_parquet(ann_period_path)
        ap["anatime"] = pd.to_datetime(ap["anatime"], errors="coerce")
        keep = [
            c
            for c in (
                "scode",
                "anatime",
                "ann_count",
                "ann_char_total",
                "ann_ids",
                "ann_text_truncated",
            )
            if c in ap.columns
        ]
        ap = ap[keep].drop_duplicates(subset=["scode", "anatime"], keep="last")
        out = out.merge(ap, on=["scode", "anatime"], how="left")

    if llm_jsonl_path.is_file():
        llm = labels_jsonl_to_df(llm_jsonl_path)
        if not llm.empty:
            keep = [
                c
                for c in (
                    "scode",
                    "anatime",
                    "event_type",
                    "event_polarity_prior",
                    "event_materiality",
                    "confidence",
                    "optimism",
                    "risk_disclosure",
                    "obfuscation",
                    "emotional_avoidance",
                    "forward_looking",
                    "optimism_risk",
                    "risk_under_disclosure",
                    "obfuscation_risk",
                    "ann_text_truncated",
                    "model",
                    "prompt_version",
                )
                if c in llm.columns
            ]
            llm = llm[keep].drop_duplicates(subset=["scode", "anatime"], keep="last").copy()
            llm = llm.rename(
                columns={
                    "optimism": "ann_llm_optimism",
                    "risk_disclosure": "ann_llm_risk",
                    "obfuscation": "ann_llm_obfuscation",
                    "emotional_avoidance": "ann_llm_emotional_avoidance",
                    "forward_looking": "ann_llm_forward",
                    "event_type": "ann_event_type",
                    "event_polarity_prior": "ann_event_polarity",
                    "event_materiality": "ann_event_materiality",
                    "confidence": "ann_llm_confidence",
                    "optimism_risk": "ann_llm_optimism_risk",
                    "risk_under_disclosure": "ann_llm_risk_under_disclosure",
                    "obfuscation_risk": "ann_llm_obfuscation_risk",
                    "ann_text_truncated": "ann_llm_truncated",
                    "model": "ann_llm_model",
                    "prompt_version": "ann_llm_prompt_version",
                }
            )
            out = out.merge(llm, on=["scode", "anatime"], how="left")

    if out_parquet is None:
        out_parquet = ARTIFACTS_DIR / "mda_hs300_enriched_with_ann.parquet"
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_parquet, index=False)

    ann_cols = [c for c in out.columns if c.startswith("ann_")]
    qc = {
        "n_rows": int(len(out)),
        "n_stocks": int(out["scode"].nunique()) if not out.empty else 0,
        "ann_nonnull_share": {c: float(out[c].notna().mean()) for c in ann_cols},
        "out_parquet": str(out_parquet),
    }
    if out_qc_json is None:
        out_qc_json = ARTIFACTS_DIR / "mda_hs300_enriched_with_ann_qc.json"
    out_qc_json.parent.mkdir(parents=True, exist_ok=True)
    out_qc_json.write_text(json.dumps(qc, ensure_ascii=False, indent=2), encoding="utf-8")
    return out, qc
