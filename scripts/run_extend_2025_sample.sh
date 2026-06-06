#!/usr/bin/env bash
# Extend narrative + Tail sample through 2025 report periods (HS300 PIT).
# Prerequisites:
#   - CSMAR 2025 MD&A under MDA_DATA_DIR/2025/ (xlsx + optional 文本/)
#   - Guba CSVs updated through 2025 windows (per-stock *.csv)
#   - TuShare token for market extension
#
# Usage:
#   bash scripts/run_extend_2025_sample.sh audit          # readiness only
#   bash scripts/run_extend_2025_sample.sh market         # extend行情至 2026-06
#   bash scripts/run_extend_2025_sample.sh full           # end-to-end (needs MDA 2025)

set -euo pipefail
cd "$(dirname "$0")/.."
ART="artifacts"
MODE="${1:-audit}"

export NARRATIVE_YEAR_START="${NARRATIVE_YEAR_START:-2017}"
export NARRATIVE_YEAR_END="${NARRATIVE_YEAR_END:-2025}"
export MARKET_END_DATE="${MARKET_END_DATE:-20260630}"

SCOPE="${ART}/mda_hs300_scope_${NARRATIVE_YEAR_START}_${NARRATIVE_YEAR_END}.parquet"
ENRICHED="${ART}/mda_hs300_enriched_${NARRATIVE_YEAR_START}_${NARRATIVE_YEAR_END}.parquet"
GAP="${ART}/narrative_gap_panel_${NARRATIVE_YEAR_START}_${NARRATIVE_YEAR_END}.parquet"
HS300_GAP="${ART}/narrative_gap_hs300_${NARRATIVE_YEAR_START}_${NARRATIVE_YEAR_END}.parquet"
GUBA="${ART}/guba_period_hs300_${NARRATIVE_YEAR_START}_${NARRATIVE_YEAR_END}.parquet"
INTER="${ART}/interactive_period_${NARRATIVE_YEAR_START}_${NARRATIVE_YEAR_END}.parquet"
OUT_DIR="${ART}/thesis_teacher_concerns_${NARRATIVE_YEAR_START}_${NARRATIVE_YEAR_END}"

log() { echo "[extend-2025] $*"; }

run_audit() {
  log "=== Audit ==="
  python3 scripts/audit_sample_extend_2025.py \
    --scope "${ART}/mda_hs300_scope_2015_2024.parquet" \
    --out "${ART}/diagnostics/sample_extend_2025_audit.json"
}

run_market() {
  log "=== Extend market through ${MARKET_END_DATE} ==="
  python3 scripts/extend_market_to_2025.py --end-date "${MARKET_END_DATE}"
}

require_mda_2025() {
  python3 - <<'PY'
from interactive_factor.config import MDA_DATA_DIR
from interactive_factor.narrative.mda_io import _mda_xlsx_path, load_mda_year
root = MDA_DATA_DIR
xp = _mda_xlsx_path(root, 2025)
if xp is None:
    raise SystemExit(
        f"MD&A 2025 xlsx not found under {root}/2025/. "
        "Download CSMAR 2025 MD&A first, then re-run."
    )
n = len(load_mda_year(root, 2025))
print(f"MD&A 2025 rows: {n}")
if n == 0:
    raise SystemExit("MD&A 2025 xlsx empty")
PY
}

run_full() {
  require_mda_2025
  run_market

  log "=== Rebuild mda_period (through ${NARRATIVE_YEAR_END}) ==="
  python3 - <<PY
from pathlib import Path
from interactive_factor.narrative.mda_io import build_mda_period_panel
build_mda_period_panel(
    year_start=2015,
    year_end=int("${NARRATIVE_YEAR_END}"),
    out_parquet=Path("${ART}/mda_period.parquet"),
)
print("mda_period rebuilt")
PY

  log "=== HS300 PIT scope ${NARRATIVE_YEAR_START}-${NARRATIVE_YEAR_END} ==="
  python3 -m interactive_factor.cli mda-hs300-scope \
    --year-start "${NARRATIVE_YEAR_START}" \
    --year-end "${NARRATIVE_YEAR_END}" \
    --out "${SCOPE}" \
    --qc-out "${ART}/mda_hs300_scope_${NARRATIVE_YEAR_START}_${NARRATIVE_YEAR_END}_qc.json"

  log "=== Route-A + LLM merge (reuse existing labels if present) ==="
  python3 -m interactive_factor.cli mda-enrich-a \
    --scope "${SCOPE}" \
    --out "${ART}/mda_route_a_features_${NARRATIVE_YEAR_START}_${NARRATIVE_YEAR_END}.parquet"

  LLM_JSONL="${ART}/labels_mda_llm_${NARRATIVE_YEAR_START}_${NARRATIVE_YEAR_END}.jsonl"
  if [[ ! -f "${LLM_JSONL}" && -f "${ART}/labels_mda_llm_2015_2024.jsonl" ]]; then
    log "Copying existing LLM labels as base (will label new 2025 rows separately if needed)"
    cp "${ART}/labels_mda_llm_2015_2024.jsonl" "${LLM_JSONL}"
  fi
  if [[ -f "${LLM_JSONL}" ]]; then
    python3 -m interactive_factor.cli mda-label-llm \
      --scope "${SCOPE}" \
      --out "${LLM_JSONL}" \
      --workers 2 --retries 8 || true
  fi

  python3 -m interactive_factor.cli mda-merge-enriched \
    --scope "${SCOPE}" \
    --route-a "${ART}/mda_route_a_features_${NARRATIVE_YEAR_START}_${NARRATIVE_YEAR_END}.parquet" \
    --llm-jsonl "${LLM_JSONL}" \
    --out "${ENRICHED}" \
    --qc-out "${ART}/mda_hs300_enriched_${NARRATIVE_YEAR_START}_${NARRATIVE_YEAR_END}_qc.json"

  log "=== Narrative panels + guba (resume) ==="
  python3 -m interactive_factor.cli narrative-build \
    --mda "${ENRICHED}" \
    --monthly-panel "${ART}/monthly_factor_panel.parquet" \
    --year-start "${NARRATIVE_YEAR_START}" \
    --year-end "${NARRATIVE_YEAR_END}" \
    --window-days 90 \
    --min-questions 5 \
    --guba-scope hs300 \
    --guba-max-posts 500 \
    --guba-out "${GUBA}" \
    --interactive-out "${INTER}" \
    --out "${GAP}" \
    --out-xlsx "${GAP%.parquet}.xlsx"

  python3 -m interactive_factor.cli filter-hs300 \
    --gap "${GAP}" \
    --out "${HS300_GAP}"

  mkdir -p "${OUT_DIR}"
  log "=== Tail panel + main specs ==="
  python3 scripts/run_tail_jump_main_regression.py \
    --panel "${HS300_GAP}" \
    --out-dir "${OUT_DIR}" \
    --year-start "${NARRATIVE_YEAR_START}" \
    --year-end "${NARRATIVE_YEAR_END}"

  python3 scripts/run_recommended_main_specs.py \
    --panel "${OUT_DIR}/panel_tail_jump.parquet" \
    --out-dir "${OUT_DIR}" \
    --year-start "${NARRATIVE_YEAR_START}" \
    --year-end "${NARRATIVE_YEAR_END}"

  python3 scripts/report_sample_coverage.py \
    --panel "${OUT_DIR}/panel_tail_jump.parquet" \
    --year-start "${NARRATIVE_YEAR_START}" \
    --year-end "${NARRATIVE_YEAR_END}" \
    --out-dir "${ART}/diagnostics"

  log "=== DONE → ${OUT_DIR} ==="
}

case "${MODE}" in
  audit) run_audit ;;
  market) run_market ;;
  full) run_full ;;
  *)
    echo "Usage: $0 {audit|market|full}"
    exit 1
    ;;
esac
