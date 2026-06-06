#!/usr/bin/env bash
# Overnight: guba crawl -> guba-build -> narrative-merge -> filter-hs300 -> backtest
# Safe to re-run; logs under artifacts/logs/overnight_<timestamp>.log
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck disable=SC1091
source .venv/bin/activate

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export HF_LOCAL_FILES_ONLY="${HF_LOCAL_FILES_ONLY:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

LOG_DIR="artifacts/logs"
mkdir -p "$LOG_DIR"
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="${LOG_DIR}/overnight_${STAMP}.log"
STATUS="${LOG_DIR}/overnight_status.json"

exec > >(tee -a "$LOG") 2>&1

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

write_status() {
  local phase="$1"
  local detail="${2:-}"
  python3 - <<PY
import json
from pathlib import Path
from datetime import datetime, timezone
p = Path("${STATUS}")
data = {"phase": "${phase}", "detail": """${detail}""", "updated_at": datetime.now(timezone.utc).isoformat(), "log": "${LOG}"}
p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
PY
}

ART="artifacts"
PY=".venv/bin/python"
IF="ifactor"

log "Overnight pipeline started. Log: ${LOG}"

write_status "phase0_sse" "merge + panel + narrative (skip guba)"

log "=== Phase 0: SSE / merged predictions (idempotent) ==="
if [[ -f "${ART}/sse_predictions_hs300.parquet" ]]; then
  ${IF} merge-predictions || log "WARN: merge-predictions failed"
  ${IF} panel --predictions "${ART}/merged_predictions.parquet" || log "WARN: panel failed"
  ${IF} narrative-build --monthly-panel "${ART}/monthly_factor_panel.parquet" --skip-guba || log "WARN: narrative-build failed"
else
  log "SKIP phase0: no ${ART}/sse_predictions_hs300.parquet"
fi

write_status "wait_guba_build" "waiting for any running guba-build to finish"

log "=== Wait: existing guba-build (do not interrupt) ==="
while pgrep -f "ifactor guba-build" >/dev/null 2>&1; do
  log "guba-build still running ($(pgrep -f 'ifactor guba-build' | wc -l | tr -d ' ') proc), sleep 120s"
  sleep 120
done
log "guba-build idle."

write_status "phase1_guba_crawl" "crawl missing HS300 guba CSVs"

log "=== Phase 1: Guba crawl (resume, 2020+, max 200 pages/stock) ==="
${PY} scripts/crawl_guba_missing_hs300.py crawl \
  --resume \
  --start-date 2020-01-01 \
  --max-pages 200

write_status "phase2_guba_build" "LoRA guba_period_hs300"

log "=== Phase 2: Guba build (HS300 scope, resume) ==="
${IF} guba-build --scope hs300 --out "${ART}/guba_period_hs300.parquet"

write_status "phase3_narrative_merge" "merge guba into narrative_gap"

log "=== Phase 3: Narrative merge guba ==="
${IF} narrative-merge-guba

write_status "phase4_filter_backtest" "HS300 panel + backtest"

log "=== Phase 4: filter-hs300 ==="
${IF} filter-hs300

log "=== Phase 5: backtest-narrative ==="
${IF} backtest-narrative

write_status "done" "all phases finished"

log "=== Overnight pipeline DONE ==="
log "See: ${ART}/narrative_gap_hs300.parquet"
log "See: ${ART}/backtest_portfolio_summary.json"
log "See: ${ART}/guba_period_hs300.parquet"
