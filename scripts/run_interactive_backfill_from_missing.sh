#!/usr/bin/env bash
# Targeted interactive backfill pipeline from missing scope windows.
#
# What it does:
#  1) Build per-stock backfill targets from missing windows CSV
#  2) Crawl SSE e互动 for missing SH stocks (akshare)
#  3) Re-score SSE corpus incrementally
#  4) Rebuild monthly panel + interactive_period + narrative gap
#
# Notes:
#  - SZSE missing stocks are exported to artifacts/interactive_backfill_szse_codes.txt
#    for manual/semiauto collection, then you can re-run the same rebuild part.
#  - This script is intentionally conservative and resumable.

set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate

ART="${INTERACTIVE_ARTIFACTS_DIR:-artifacts}"
MISSING_CSV="${ART}/interactive_missing_windows_vs_scope_2015_2024.csv"

if [[ ! -f "$MISSING_CSV" ]]; then
  echo "Missing: $MISSING_CSV"
  echo "Generate first (already done in your case):"
  echo "  python3 - <<'PY'"
  echo "  # build scope-interactive missing keys CSV"
  echo "  PY"
  exit 1
fi

echo "[1/7] Build backfill target lists from missing windows..."
python scripts/prepare_interactive_backfill_targets.py \
  --missing-csv "$MISSING_CSV" \
  --out-dir "$ART"

echo "[2/7] Crawl SSE e互动 for missing SH stocks..."
python scripts/crawl_sse_e互动.py \
  --codes-file "${ART}/interactive_backfill_sse_codes.txt" \
  --mode merge

echo "[3/7] Re-score SSE corpus (resume)..."
ifactor infer \
  --source sse \
  --exchange-scope hs300_sh \
  --resume \
  --model-dir "${ART}/model_lora" \
  --out "${ART}/sse_predictions_hs300.parquet"

echo "[4/7] Merge predictions (SZSE + SSE)..."
ifactor merge-predictions \
  --szse-predictions "${ART}/full_predictions.parquet" \
  --sse-predictions "${ART}/sse_predictions_hs300.parquet" \
  --out "${ART}/merged_predictions.parquet"

echo "[5/7] Rebuild monthly factor panel..."
ifactor panel \
  --predictions "${ART}/merged_predictions.parquet" \
  --out "${ART}/monthly_factor_panel.parquet"

echo "[6/7] Rebuild interactive_period (2015-2024, skip guba)..."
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
  --out-xlsx "${ART}/narrative_gap_panel_2015_2024.xlsx"

echo "[7/7] Re-merge with latest guba and refresh hs300 panel..."
ifactor narrative-merge-guba \
  --mda "${ART}/mda_hs300_enriched_2015_2024.parquet" \
  --interactive "${ART}/interactive_period_2015_2024.parquet" \
  --guba "${ART}/guba_period_hs300_2015_2024.parquet" \
  --monthly-panel "${ART}/monthly_factor_panel.parquet" \
  --out "${ART}/narrative_gap_panel_2015_2024.parquet" \
  --out-xlsx "${ART}/narrative_gap_panel_2015_2024.xlsx" \
  --hs300-out "${ART}/narrative_gap_hs300_2015_2024.parquet"

echo "Done."
echo "  SSE targets: ${ART}/interactive_backfill_sse_codes.txt"
echo "  SZSE targets: ${ART}/interactive_backfill_szse_codes.txt (manual/semiauto collection needed)"
echo "  Updated panel: ${ART}/interactive_period_2015_2024.parquet"

