#!/usr/bin/env bash
# Announcement narrative pipeline (run after PDF->txt + index rebuild completes).
# Steps 1-2 are offline; step 3 needs DeepSeek API; steps 4-6 reuse existing gap/backtest CLI.
set -euo pipefail

cd "/Users/dori/Documents/毕业论文/interactive_factor"

export NARRATIVE_YEAR_START="${NARRATIVE_YEAR_START:-2017}"
export NARRATIVE_YEAR_END="${NARRATIVE_YEAR_END:-2024}"

ART="artifacts"
MDA="${MDA:-${ART}/mda_hs300_enriched_2015_2024.parquet}"
INTERACTIVE="${INTERACTIVE:-${ART}/interactive_period_2015_2024.parquet}"
GUBA="${GUBA:-${ART}/guba_period_hs300_2015_2024.parquet}"
GAP_OUT="${GAP_OUT:-${ART}/narrative_gap_panel_2015_2024_with_ann.parquet}"
HS300_OUT="${HS300_OUT:-${ART}/narrative_gap_hs300_2015_2024_with_ann.parquet}"
MDA_WITH_ANN="${MDA_WITH_ANN:-${ART}/mda_hs300_enriched_with_ann.parquet}"
ANN_PERIOD="${ANN_PERIOD:-${ART}/ann_period_${NARRATIVE_YEAR_START}_${NARRATIVE_YEAR_END}.parquet}"
LOG_DIR="${LOG_DIR:-${ART}/diagnostics}"

echo "[A0/6] Rebuild announcement txt index (offline; skip if OCR still running)"
if [[ "${SKIP_INDEX_REBUILD:-0}" != "1" ]]; then
  python3 "/Users/dori/Documents/毕业论文/选题/scripts/batch_pdf_to_txt.py" --build-index-only
fi

echo "[A1/6] Build announcement catalog from txt index"
python3 -m interactive_factor.cli ann-build-catalog \
  --out "${ART}/ann_catalog.parquet" \
  --qc-out "${ART}/ann_catalog_qc.json"

echo "[A2/6] Aggregate announcements into MD&A windows (${NARRATIVE_YEAR_START}-${NARRATIVE_YEAR_END})"
python3 -m interactive_factor.cli ann-build-period \
  --mda "${MDA}" \
  --catalog "${ART}/ann_catalog.parquet" \
  --window-days "${ANN_WINDOW_DAYS:-90}" \
  --min-announcements "${MIN_ANNOUNCEMENTS_PERIOD:-1}" \
  --max-docs "${ANN_MAX_DOCS_PER_WINDOW:-20}" \
  --year-start "${NARRATIVE_YEAR_START}" \
  --year-end "${NARRATIVE_YEAR_END}" \
  --out "${ANN_PERIOD}"

if [[ "${SKIP_ANN_LLM:-0}" == "1" ]]; then
  echo "[A3/6] SKIP ann-label-llm (SKIP_ANN_LLM=1)"
else
  echo "[A3/6] LLM label announcement windows (needs DEEPSEEK_API_KEY)"
  python3 -m interactive_factor.cli ann-label-llm \
    --scope "${ANN_PERIOD}" \
    --out "${ART}/labels_ann_llm.jsonl" \
    --workers "${ANN_LLM_WORKERS:-0}" \
    --max-rows "${ANN_LLM_MAX_ROWS:-0}"
fi

echo "[A4/6] Merge announcement scores into MD&A enriched panel"
python3 -m interactive_factor.cli ann-merge-enriched \
  --mda "${MDA}" \
  --ann-period "${ANN_PERIOD}" \
  --llm-jsonl "${ART}/labels_ann_llm.jsonl" \
  --out "${MDA_WITH_ANN}" \
  --qc-out "${ART}/mda_hs300_enriched_with_ann_qc.json"

echo "[A5/6] Rebuild narrative gap panel with announcement channel"
python3 -m interactive_factor.cli narrative-merge-guba \
  --mda "${MDA_WITH_ANN}" \
  --interactive "${INTERACTIVE}" \
  --guba "${GUBA}" \
  --monthly-panel "${ART}/monthly_factor_panel.parquet" \
  --out "${GAP_OUT}" \
  --out-xlsx "${ART}/narrative_gap_panel_2015_2024_with_ann.xlsx" \
  --hs300-out "${HS300_OUT}"

echo "[A6/6] Optional backtests (set SKIP_BACKTEST=1 to skip)"
if [[ "${SKIP_BACKTEST:-0}" != "1" ]]; then
  python3 -m interactive_factor.cli backtest-narrative \
    --panel "${HS300_OUT}" \
    --gap-col "gap_llm_optimism_vs_ann_x_interactive" \
    --ret-col "ret_fwd_3m_excess" || true
  python3 -m interactive_factor.cli backtest-narrative \
    --panel "${HS300_OUT}" \
    --gap-col "gap_mda_vs_ann" \
    --ret-col "ret_fwd_3m_excess" || true
fi

python3 - <<'PY'
import pandas as pd
p = pd.read_parquet("artifacts/narrative_gap_hs300_2015_2024_with_ann.parquet")
cols = [c for c in p.columns if "ann" in c or "gap_" in c]
print({"rows": len(p), "ann_cols_present": [c for c in cols if c in p.columns][:12]})
print(p[[c for c in ("ann_count", "ann_narrative", "gap_mda_vs_ann", "gap_interactive_vs_ann") if c in p.columns]].notna().mean())
PY

echo "ANN PIPELINE DONE"
