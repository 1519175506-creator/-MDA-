#!/usr/bin/env bash
# Wait for market/guba/SSE crawls, then run daily_basic (if needed), guba-build, SSE infer, merge.
#
# Usage:
#   bash scripts/watch_2025_aux_pipeline.sh
#
# Env:
#   MARKET_END_DATE=20260531
#   SKIP_MARKET_WAIT=1        # if market extend already done
#   SKIP_DAILY_BASIC=1
#   MODEL_DIR=artifacts/model_lora_v2

set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p artifacts/logs

if [[ -f .venv/bin/activate ]]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export HF_LOCAL_FILES_ONLY="${HF_LOCAL_FILES_ONLY:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

LOG="artifacts/logs/watch_2025_aux_pipeline.log"
MARKET_END="${MARKET_END_DATE:-20260531}"
MODEL="${MODEL_DIR:-artifacts/model_lora_v2}"
ART="artifacts"
SSE_OUT="${ART}/sse_predictions_hs300.parquet"
SZSE_OUT="${ART}/full_predictions.parquet"
MERGED="${ART}/merged_predictions.parquet"

log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

wait_for_pattern() {
  local pattern="$1"
  local label="$2"
  while pgrep -f "$pattern" >/dev/null 2>&1; do
    log "$label still running; sleep 90s"
    sleep 90
  done
  log "$label finished (no matching process)"
}

log "=== watch_2025_aux_pipeline start ==="

if [[ "${SKIP_MARKET_WAIT:-0}" != "1" ]]; then
  wait_for_pattern "extend_market_to_2025.py --end-date ${MARKET_END}" "market extend"
fi

if [[ "${SKIP_DAILY_BASIC:-0}" != "1" ]]; then
  log "=== extend daily_basic (Size/BM) through ${MARKET_END} ==="
  python3 scripts/extend_market_to_2025.py --end-date "${MARKET_END}" --only-daily-basic \
    2>&1 | tee -a "${LOG}"
fi

# Guba crawl and SSE crawl may finish in either order; wait for both.
wait_for_pattern "crawl_guba_missing_hs300.py crawl.*crawl_guba_2025_state" "guba crawl" &
GUBA_WAIT=$!
wait_for_pattern "crawl_sse_e互动.py --mode merge.*crawl_targets_hs300_sse" "SSE merge crawl" &
SSE_WAIT=$!
wait "$GUBA_WAIT"
wait "$SSE_WAIT"

log "=== guba-build (HS300 scope) ==="
python3 -m interactive_factor.cli guba-build --scope hs300 --resume \
  --model-dir "${MODEL}" 2>&1 | tee -a "${LOG}"

log "=== narrative-merge-guba ==="
python3 -m interactive_factor.cli narrative-merge-guba 2>&1 | tee -a "${LOG}"

log "=== SSE infer (resume) ==="
python3 -m interactive_factor.cli infer --source sse \
  --exchange-scope hs300_sh \
  --model-dir "${MODEL}" \
  --out "${SSE_OUT}" \
  --resume 2>&1 | tee -a "${LOG}"

log "=== merge-predictions ==="
python3 -m interactive_factor.cli merge-predictions \
  --szse-predictions "${SZSE_OUT}" \
  --sse-predictions "${SSE_OUT}" \
  --out "${MERGED}" 2>&1 | tee -a "${LOG}"

log "=== QC snapshot ==="
python3 - <<'PY' | tee -a "${LOG}"
import json
import pandas as pd
from pathlib import Path
from interactive_factor.config import THESIS_MARKET_DIR, ARTIFACTS_DIR

out = {}
for name in ("daily_hfq_hs300.parquet", "daily_basic_hs300.parquet"):
    p = THESIS_MARKET_DIR / name
    if p.is_file():
        df = pd.read_parquet(p, columns=["trade_date"])
        out[name] = int(df["trade_date"].max())

gp = ARTIFACTS_DIR / "guba_period_hs300.parquet"
if gp.is_file():
    g = pd.read_parquet(gp, columns=["anatime"])
    out["guba_period_max_anatime"] = str(g["anatime"].max())

sse = ARTIFACTS_DIR / "sse_predictions_hs300.parquet"
if sse.is_file():
    s = pd.read_parquet(sse, columns=["qtm"])
    out["sse_predictions_rows"] = len(s)
    out["sse_predictions_max_qtm"] = str(pd.to_datetime(s["qtm"]).max())

print(json.dumps(out, ensure_ascii=False, indent=2))
PY

log "=== watch_2025_aux_pipeline DONE ==="
