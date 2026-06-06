#!/usr/bin/env bash
set -euo pipefail

cd "/Users/dori/Documents/毕业论文/interactive_factor"

export NARRATIVE_YEAR_START=2015
export NARRATIVE_YEAR_END=2024
export MARKET_START_DATE=20150101
export MARKET_END_DATE=20241231

echo "[R1/7] Resume fundamentals download (retryable)"
for round in 1 2 3; do
  echo "  - mda-download-fundamentals round ${round}"
  set +e
  python3 -m interactive_factor.cli mda-download-fundamentals --force
  rc=$?
  set -e
  if [[ "${rc}" -eq 0 ]]; then
    echo "  - mda-download-fundamentals completed."
    break
  fi
  echo "  - mda-download-fundamentals rc=${rc}; retry in 10s"
  sleep 10
done

echo "[R2/7] Build route-a features"
python3 -m interactive_factor.cli mda-enrich-a \
  --scope "artifacts/mda_hs300_scope_2015_2024.parquet" \
  --out "artifacts/mda_route_a_features_2015_2024.parquet" \
  --qc-out "artifacts/mda_route_a_qc_2015_2024.json"

echo "[R3/7] LLM labeling (resumable rounds)"
for round in 1 2 3 4 5 6; do
  echo "  - mda-label-llm round ${round}"
  set +e
  python3 -m interactive_factor.cli mda-label-llm \
    --scope "artifacts/mda_hs300_scope_2015_2024.parquet" \
    --out "artifacts/labels_mda_llm_2015_2024.jsonl" \
    --workers 2 \
    --retries 8 \
    --request-timeout-sec 120 \
    --heartbeat-sec 20 \
    --max-stall-sec 900
  rc=$?
  set -e
  if [[ "${rc}" -eq 0 ]]; then
    echo "  - mda-label-llm completed."
    break
  fi
  echo "  - mda-label-llm rc=${rc}; retry in 10s"
  sleep 10
done

echo "[R4/7] Merge enriched MDA"
python3 -m interactive_factor.cli mda-merge-enriched \
  --scope "artifacts/mda_hs300_scope_2015_2024.parquet" \
  --route-a "artifacts/mda_route_a_features_2015_2024.parquet" \
  --llm-jsonl "artifacts/labels_mda_llm_2015_2024.jsonl" \
  --out "artifacts/mda_hs300_enriched_2015_2024.parquet" \
  --qc-out "artifacts/mda_hs300_enriched_2015_2024_qc.json"

echo "[R5/7] Rebuild narrative panel"
python3 -m interactive_factor.cli narrative-build \
  --mda "artifacts/mda_hs300_enriched_2015_2024.parquet" \
  --monthly-panel "artifacts/monthly_factor_panel.parquet" \
  --year-start 2015 \
  --year-end 2024 \
  --window-days 90 \
  --min-questions 5 \
  --guba-scope hs300 \
  --guba-max-posts 500 \
  --guba-out "artifacts/guba_period_hs300_2015_2024.parquet" \
  --interactive-out "artifacts/interactive_period_2015_2024.parquet" \
  --out "artifacts/narrative_gap_panel_2015_2024.parquet" \
  --out-xlsx "artifacts/narrative_gap_panel_2015_2024.xlsx"

echo "[R6/7] PIT filter and backtests"
python3 -m interactive_factor.cli filter-hs300 \
  --gap "artifacts/narrative_gap_panel_2015_2024.parquet" \
  --out "artifacts/narrative_gap_hs300_2015_2024.parquet"

python3 -m interactive_factor.cli backtest-narrative \
  --panel "artifacts/narrative_gap_hs300_2015_2024.parquet" \
  --gap-col "gap_llm_optimism_x_interactive" \
  --ret-col "ret_fwd_3m_excess"

python3 -m interactive_factor.cli backtest-narrative \
  --panel "artifacts/narrative_gap_hs300_2015_2024.parquet" \
  --gap-col "gap_abnormal" \
  --ret-col "ret_fwd_3m_excess"

echo "[R7/7] Final coverage"
python3 - <<'PY'
import pandas as pd
p = pd.read_parquet("artifacts/narrative_gap_hs300_2015_2024.parquet")
y = (pd.to_numeric(p["cutoff_ymd"], errors="coerce") // 10000).dropna().astype(int)
print({"rows": int(len(p)), "year_min": int(y.min()), "year_max": int(y.max())})
print(y.value_counts().sort_index().to_dict())
PY

echo "RESUME DONE"
