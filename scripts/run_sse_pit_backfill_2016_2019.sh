#!/usr/bin/env bash
# SSE 2016-2019 PIT backfill: crawl -> delete shards -> infer -> downstream -> QC
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"

ART="${INTERACTIVE_ARTIFACTS_DIR:-artifacts}"
LOG_DIR="选题/data/logs"
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/sse_pit_backfill_2016_2019.log"
CODES="${ART}/sse_backfill_pit_2016_2019_codes.txt"
MODEL="${ART}/model_lora_v2"
SSE_OUT="${ART}/sse_predictions_hs300.parquet"
SHARD_DIR="${ART}/sse_predictions_hs300_by_scode"

log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

log "=== Step 0: refresh PIT audit (preserve baseline) ==="
python scripts/export_pit_sse_missing_audit.py | tee -a "$LOG"

if [[ ! -f "$CODES" ]]; then
  echo "Missing codes file: $CODES" >&2
  exit 1
fi

log "=== Step 1: crawl SSE e互动 (211 stocks) ==="
python scripts/crawl_sse_e互动.py \
  --codes-file "$CODES" \
  --mode merge \
  --failures-out "${ART}/sse_crawl_pit_2016_2019_failures.json" \
  2>&1 | tee -a "$LOG"

log "=== Step 2: delete shards for re-infer targets ==="
python - <<PY
from pathlib import Path
codes = Path("$CODES").read_text(encoding="utf-8").splitlines()
codes = [c.strip() for c in codes if c.strip()]
shard_dir = Path("$SHARD_DIR")
removed = 0
for c in codes:
    p = shard_dir / f"{c}.parquet"
    if p.is_file():
        p.unlink()
        removed += 1
print(f"removed {removed} shard files from {shard_dir}")
PY

log "=== Step 3: SSE infer (codes-file, no hs300_sh filter) ==="
ifactor infer \
  --source sse \
  --codes-file "$CODES" \
  --resume \
  --model-dir "$MODEL" \
  --out "$SSE_OUT" \
  2>&1 | tee -a "$LOG"

log "=== Step 4: merge-predictions ==="
ifactor merge-predictions \
  --szse-predictions "${ART}/full_predictions.parquet" \
  --sse-predictions "$SSE_OUT" \
  --out "${ART}/merged_predictions.parquet" \
  2>&1 | tee -a "$LOG"

log "=== Step 5: panel ==="
ifactor panel \
  --predictions "${ART}/merged_predictions.parquet" \
  --out "${ART}/monthly_factor_panel.parquet" \
  2>&1 | tee -a "$LOG"

log "=== Step 6: narrative-build ==="
ifactor narrative-build \
  --mda "${ART}/mda_hs300_enriched_2015_2024.parquet" \
  --monthly-panel "${ART}/monthly_factor_panel.parquet" \
  --year-start 2015 \
  --year-end 2024 \
  --window-days 90 \
  --min-questions 5 \
  --skip-guba \
  --interactive-out "${ART}/interactive_period_2015_2024.parquet" \
  --out "${ART}/narrative_gap_panel_2015_2024.parquet" \
  --out-xlsx "${ART}/narrative_gap_panel_2015_2024.xlsx" \
  2>&1 | tee -a "$LOG"

log "=== Step 7: narrative-merge-guba ==="
if [[ -f "${ART}/guba_period_hs300_2015_2024.parquet" ]]; then
  ifactor narrative-merge-guba \
    --mda "${ART}/mda_hs300_enriched_2015_2024.parquet" \
    --interactive "${ART}/interactive_period_2015_2024.parquet" \
    --guba "${ART}/guba_period_hs300_2015_2024.parquet" \
    --monthly-panel "${ART}/monthly_factor_panel.parquet" \
    --out "${ART}/narrative_gap_panel_2015_2024.parquet" \
    --out-xlsx "${ART}/narrative_gap_panel_2015_2024.xlsx" \
    --hs300-out "${ART}/narrative_gap_hs300_2015_2024.parquet" \
    2>&1 | tee -a "$LOG"
else
  log "skip narrative-merge-guba (guba parquet missing)"
fi

log "=== Step 8: after QC ==="
python scripts/export_pit_sse_missing_audit.py > /dev/null
python scripts/sse_pit_backfill_qc.py 2>&1 | tee -a "$LOG"

log "=== SSE PIT backfill finished ==="
