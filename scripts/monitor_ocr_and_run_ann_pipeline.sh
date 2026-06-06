#!/usr/bin/env bash
# Wait for OCR (--ocr-only-empty) to finish, then run ann pipeline + coverage report.
set -euo pipefail

ROOT="/Users/dori/Documents/毕业论文/interactive_factor"
SCRIPTS="/Users/dori/Documents/毕业论文/选题/scripts"
LOG_DIR="${ROOT}/artifacts/diagnostics"
mkdir -p "${LOG_DIR}"
MONITOR_LOG="${LOG_DIR}/ocr_monitor.log"
PIPELINE_LOG="${LOG_DIR}/ocr_post_pipeline.log"

OCR_PID="${1:-}"
POLL_SEC="${POLL_SEC:-60}"
STABLE_ROUNDS="${STABLE_ROUNDS:-3}"

log() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "${MONITOR_LOG}"
}

ocr_pending() {
  cd "${SCRIPTS}"
  python3 batch_pdf_to_txt.py --dry-run --ocr-only-empty 2>/dev/null \
    | sed -n 's/.*jobs=\([0-9]*\).*/\1/p' | head -1
}

find_ocr_pid() {
  pgrep -f "batch_pdf_to_txt.py --ocr-only-empty" 2>/dev/null | head -1 || true
}

log "=== OCR monitor started ==="
if [[ -z "${OCR_PID}" ]]; then
  OCR_PID="$(find_ocr_pid)"
fi
if [[ -n "${OCR_PID}" ]]; then
  log "Watching OCR PID=${OCR_PID}"
  while kill -0 "${OCR_PID}" 2>/dev/null; do
    pending="$(ocr_pending || echo "?")"
    log "OCR running (PID=${OCR_PID}), pending=${pending}"
    sleep "${POLL_SEC}"
  done
  log "OCR process ${OCR_PID} exited"
else
  log "No OCR PID found; checking pending queue only"
fi

prev_pending=""
stable=0
while true; do
  pending="$(ocr_pending || echo "999999")"
  log "OCR pending jobs=${pending}"
  if [[ "${pending}" == "0" ]]; then
    log "OCR queue empty"
    break
  fi
  if [[ "${pending}" == "${prev_pending}" ]]; then
    stable=$((stable + 1))
  else
    stable=0
  fi
  prev_pending="${pending}"
  if [[ "${stable}" -ge "${STABLE_ROUNDS}" ]]; then
    log "Pending stuck at ${pending} for ${STABLE_ROUNDS} rounds; continuing pipeline anyway"
    break
  fi
  if pgrep -f "batch_pdf_to_txt.py --ocr-only-empty" >/dev/null 2>&1; then
    sleep "${POLL_SEC}"
    continue
  fi
  log "No OCR worker running but pending=${pending}; continuing pipeline with current txt"
  break
done

log "=== Starting post-OCR ann pipeline ==="
{
  cd "${ROOT}"
  source .venv/bin/activate
  if [[ -f "${ROOT}/.env" ]]; then
    set -a
    # shellcheck disable=SC1091
    source "${ROOT}/.env"
    set +a
  fi
  export NARRATIVE_YEAR_START="${NARRATIVE_YEAR_START:-2017}"
  export NARRATIVE_YEAR_END="${NARRATIVE_YEAR_END:-2024}"
  export SKIP_BACKTEST="${SKIP_BACKTEST:-1}"
  if [[ -z "${DEEPSEEK_API_KEY:-}" ]]; then
    export SKIP_ANN_LLM=1
    log "DEEPSEEK_API_KEY unset -> SKIP_ANN_LLM=1 (steps A3 merge uses existing jsonl if any)"
  else
    log "DEEPSEEK_API_KEY found (len=${#DEEPSEEK_API_KEY}) -> will run ann-label-llm"
  fi
  bash scripts/run_ann_pipeline_2015_2024.sh
  python3 scripts/report_sample_coverage.py \
    --ann-period "artifacts/ann_period_${NARRATIVE_YEAR_START}_${NARRATIVE_YEAR_END}.parquet" \
    --out-dir artifacts/diagnostics
} >> "${PIPELINE_LOG}" 2>&1

log "=== Post-OCR pipeline finished (see ${PIPELINE_LOG}) ==="
tail -20 "${PIPELINE_LOG}" | tee -a "${MONITOR_LOG}"
