#!/usr/bin/env bash
# Rebuild monthly + narrative panels after SSE infer and merge-predictions.
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"

ART="${INTERACTIVE_ARTIFACTS_DIR:-artifacts}"
SZSE="${ART}/full_predictions.parquet"
SSE="${ART}/sse_predictions_hs300.parquet"
MERGED="${ART}/merged_predictions.parquet"

if [[ ! -f "$SSE" ]]; then
  echo "Missing $SSE — run first:"
  echo "  ifactor infer --source sse --exchange-scope hs300_sh --model-dir artifacts/model_lora --out $SSE"
  exit 1
fi

ifactor merge-predictions --szse-predictions "$SZSE" --sse-predictions "$SSE" --out "$MERGED"
ifactor panel --predictions "$MERGED" --out "${ART}/monthly_factor_panel.parquet"
ifactor narrative-build --monthly-panel "${ART}/monthly_factor_panel.parquet" --skip-guba
ifactor filter-hs300
ifactor backtest-narrative

echo "Done. See ${ART}/narrative_gap_hs300.parquet and backtest summaries."
