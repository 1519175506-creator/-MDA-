#!/usr/bin/env bash
set -euo pipefail

cd "/Users/dori/Documents/毕业论文/interactive_factor"

export NARRATIVE_YEAR_START=2015
export NARRATIVE_YEAR_END=2024
export HF_HUB_OFFLINE=1
export HF_LOCAL_FILES_ONLY=1
export TRANSFORMERS_OFFLINE=1

ART="artifacts"

echo "[L1/4] Resume guba with LoRA (checkpoint-aware)"
python3 -m interactive_factor.cli guba-build \
  --scope hs300 \
  --mda "${ART}/mda_hs300_enriched_2015_2024.parquet" \
  --interactive "${ART}/interactive_period_2015_2024.parquet" \
  --model-dir "${ART}/model_lora_v2" \
  --window-days 90 \
  --guba-max-posts 500 \
  --flush-every 1 \
  --out "${ART}/guba_period_hs300_2015_2024.parquet"

echo "[L2/4] Merge narrative gap panel"
python3 -m interactive_factor.cli narrative-merge-guba \
  --mda "${ART}/mda_hs300_enriched_2015_2024.parquet" \
  --interactive "${ART}/interactive_period_2015_2024.parquet" \
  --guba "${ART}/guba_period_hs300_2015_2024.parquet" \
  --monthly-panel "${ART}/monthly_factor_panel.parquet" \
  --out "${ART}/narrative_gap_panel_2015_2024.parquet" \
  --out-xlsx "${ART}/narrative_gap_panel_2015_2024.xlsx"

echo "[L3/4] PIT filter + backtests"
python3 -m interactive_factor.cli filter-hs300 \
  --gap "${ART}/narrative_gap_panel_2015_2024.parquet" \
  --out "${ART}/narrative_gap_hs300_2015_2024.parquet"

python3 -m interactive_factor.cli backtest-narrative \
  --panel "${ART}/narrative_gap_hs300_2015_2024.parquet" \
  --gap-col "gap_llm_optimism_x_interactive" \
  --ret-col "ret_fwd_3m_excess"

python3 -m interactive_factor.cli backtest-narrative \
  --panel "${ART}/narrative_gap_hs300_2015_2024.parquet" \
  --gap-col "gap_abnormal" \
  --ret-col "ret_fwd_3m_excess"

echo "[L4/4] Final coverage"
python3 - <<'PY'
import pandas as pd
p = pd.read_parquet("artifacts/narrative_gap_hs300_2015_2024.parquet")
y = (pd.to_numeric(p["cutoff_ymd"], errors="coerce") // 10000).dropna().astype(int)
print({"rows": int(len(p)), "year_min": int(y.min()), "year_max": int(y.max())})
print(y.value_counts().sort_index().to_dict())
PY

echo "LORA RESUME DONE"
