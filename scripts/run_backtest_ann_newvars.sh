#!/usr/bin/env bash
set -euo pipefail

cd "/Users/dori/Documents/毕业论文/interactive_factor"

ART="artifacts"
PANEL="${PANEL:-$ART/narrative_gap_hs300_2015_2024_with_ann.parquet}"
RET_COL="${RET_COL:-ret_fwd_3m_excess}"
OUT_DIR="${OUT_DIR:-$ART/backtests_ann_newvars}"

if [[ ! -f "$PANEL" ]]; then
  echo "error: panel not found: $PANEL"
  echo "hint: run ann pipeline + filter-hs300 first"
  exit 1
fi

mkdir -p "$OUT_DIR"
SUMMARY_CSV="$OUT_DIR/summary.csv"
echo "spec,gap_col,trade_filter,n_obs,r2,gap_coef,gap_t,ret_col" > "$SUMMARY_CSV"

run_spec() {
  local spec_name="$1"
  local gap_col="$2"
  local trade_flag="$3" # on|off
  local extra_args=()
  if [[ "$trade_flag" == "off" ]]; then
    extra_args+=(--no-trade-filter)
  fi

  echo "=== running: $spec_name | gap_col=$gap_col | trade_filter=$trade_flag ==="
  python3 -m interactive_factor.cli backtest-narrative \
    --panel "$PANEL" \
    --gap-col "$gap_col" \
    --ret-col "$RET_COL" \
    "${extra_args[@]}"

  cp "$ART/backtest_regression_summary.json" "$OUT_DIR/${spec_name}_regression_summary.json"
  cp "$ART/backtest_regression_coefs.csv" "$OUT_DIR/${spec_name}_regression_coefs.csv"
  cp "$ART/backtest_portfolio_summary.json" "$OUT_DIR/${spec_name}_portfolio_summary.json"
  cp "$ART/backtest_portfolio_ls_by_event.csv" "$OUT_DIR/${spec_name}_portfolio_ls_by_event.csv"

  python3 - <<PY
import json
from pathlib import Path
p = Path("$OUT_DIR/${spec_name}_regression_summary.json")
obj = json.loads(p.read_text(encoding="utf-8"))
row = [
    "$spec_name",
    "$gap_col",
    str(obj.get("trade_filter")),
    str(obj.get("n_obs", "")),
    str(obj.get("r2", "")),
    str(obj.get("gap_coef", "")),
    str(obj.get("gap_t", "")),
    str(obj.get("ret_col", "")),
]
with Path("$SUMMARY_CSV").open("a", encoding="utf-8") as f:
    f.write(",".join(row) + "\\n")
PY
}

# ------------------------
# Main regressions
# ------------------------
run_spec "main_ann_tone_residual_x_interactive" "ann_tone_residual_x_interactive" "on"
run_spec "main_ann_content_signal_x_interactive" "ann_content_signal_x_interactive" "on"

# ------------------------
# Robustness
# ------------------------
run_spec "rb_ann_tone_signal_x_interactive" "ann_tone_signal_x_interactive" "on"
run_spec "rb_gap_interactive_vs_ann_tone" "gap_interactive_vs_ann_tone" "on"
run_spec "rb_gap_mda_vs_ann_tone" "gap_mda_vs_ann_tone" "on"
run_spec "rb_ann_tone_residual_level" "ann_tone_residual" "on"
run_spec "rb_ann_content_signal_level" "ann_content_signal" "on"
run_spec "rb_main_no_trade_filter" "ann_tone_residual_x_interactive" "off"

echo "done. outputs in: $OUT_DIR"
echo "summary table: $SUMMARY_CSV"
