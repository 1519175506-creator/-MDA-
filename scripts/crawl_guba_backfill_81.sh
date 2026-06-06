#!/usr/bin/env bash
# Historical guba backfill for 81 HS300 scodes (report windows 2020-2024 need posts before 2020).
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate

mkdir -p artifacts/logs
LOG="artifacts/logs/crawl_guba_backfill_81.log"

echo "[$(date)] backfill start" | tee -a "$LOG"

# Paginate until oldest post on page < 2020-01-01 (HS300 report windows are 2020-2024).
# Hot stocks (e.g. 000100) may need 2000+ pages (~1-2h each); run in background.
# First run: FORCE=1 bash scripts/crawl_guba_backfill_81.sh
# After disconnect/sleep: bash scripts/crawl_guba_backfill_81.sh  (skips done via --resume)
CRAWL_EXTRA=()
if [[ "${FORCE:-0}" == "1" ]]; then
  CRAWL_EXTRA+=(--force)
else
  CRAWL_EXTRA+=(--resume)
fi
python scripts/crawl_guba_missing_hs300.py crawl \
  --codes-file artifacts/crawl_targets_guba_backfill_81.txt \
  --start-date 2020-01-01 \
  --page-size 80 \
  --max-pages 0 \
  "${CRAWL_EXTRA[@]}" \
  --state artifacts/crawl_guba_backfill_state.json \
  --flush-state-every 10 \
  2>&1 | tee -a "$LOG" || true

echo "[$(date)] guba-build" | tee -a "$LOG"
ifactor guba-build --scope hs300 --out artifacts/guba_period_hs300.parquet \
  2>&1 | tee -a "$LOG"

echo "[$(date)] narrative-merge-guba" | tee -a "$LOG"
ifactor narrative-merge-guba 2>&1 | tee -a "$LOG"

echo "[$(date)] backfill done" | tee -a "$LOG"
