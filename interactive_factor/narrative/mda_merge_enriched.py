"""Merge MD&A scope + route A + route B features."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from interactive_factor.config import ARTIFACTS_DIR
from interactive_factor.narrative.mda_llm_labeling import labels_jsonl_to_df


def merge_mda_enriched(
    *,
    scope_path: Path | None = None,
    route_a_path: Path | None = None,
    llm_jsonl_path: Path | None = None,
    out_parquet: Path | None = None,
    out_qc_json: Path | None = None,
) -> tuple[pd.DataFrame, dict]:
    scope_path = scope_path or (ARTIFACTS_DIR / "mda_hs300_scope.parquet")
    route_a_path = route_a_path or (ARTIFACTS_DIR / "mda_route_a_features.parquet")
    llm_jsonl_path = llm_jsonl_path or (ARTIFACTS_DIR / "labels_mda_llm.jsonl")
    scope = pd.read_parquet(scope_path)
    scope["anatime"] = pd.to_datetime(scope["anatime"], errors="coerce")
    scope = scope.dropna(subset=["scode", "anatime"]).copy()
    out = scope.copy()

    if route_a_path.is_file():
        ra = pd.read_parquet(route_a_path)
        ra["anatime"] = pd.to_datetime(ra["anatime"], errors="coerce")
        out = out.merge(
            ra.drop_duplicates(subset=["scode", "anatime"], keep="last"),
            on=["scode", "anatime"],
            how="left",
            suffixes=("", "_a"),
        )

    if llm_jsonl_path.is_file():
        llm = labels_jsonl_to_df(llm_jsonl_path)
        if not llm.empty:
            keep = [
                c
                for c in (
                    "scode",
                    "anatime",
                    "optimism",
                    "risk_disclosure",
                    "obfuscation",
                    "emotional_avoidance",
                    "forward_looking",
                    "truncated",
                    "model",
                )
                if c in llm.columns
            ]
            llm = llm[keep].drop_duplicates(subset=["scode", "anatime"], keep="last").copy()
            llm = llm.rename(
                columns={
                    "optimism": "mda_llm_optimism",
                    "risk_disclosure": "mda_llm_risk",
                    "obfuscation": "mda_llm_obfuscation",
                    "emotional_avoidance": "mda_llm_emotional_avoidance",
                    "forward_looking": "mda_llm_forward",
                    "truncated": "mda_llm_truncated",
                    "model": "mda_llm_model",
                }
            )
            out = out.merge(llm, on=["scode", "anatime"], how="left")

    if out_parquet is None:
        out_parquet = ARTIFACTS_DIR / "mda_hs300_enriched.parquet"
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_parquet, index=False)

    llm_cols = [c for c in out.columns if c.startswith("mda_llm_")]
    qc = {
        "n_rows": int(len(out)),
        "n_stocks": int(out["scode"].nunique()) if not out.empty else 0,
        "route_a_nonnull_share": {
            c: float(out[c].notna().mean())
            for c in (
                "mda_tone_abnormal",
                "fog_index",
                "mda_sim_tfidf_yoy",
                "mda_sim_embed_yoy",
                "mda_sim_blend_yoy",
                "mda_sim_yoy",
                "mda_novelty_yoy",
                "mda_novelty_abn",
            )
            if c in out.columns
        },
        "route_b_nonnull_share": {c: float(out[c].notna().mean()) for c in llm_cols},
        "out_parquet": str(out_parquet),
    }
    if out_qc_json is None:
        out_qc_json = ARTIFACTS_DIR / "mda_hs300_enriched_qc.json"
    out_qc_json.parent.mkdir(parents=True, exist_ok=True)
    out_qc_json.write_text(json.dumps(qc, ensure_ascii=False, indent=2), encoding="utf-8")
    return out, qc
