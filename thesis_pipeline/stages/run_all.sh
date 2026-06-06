#!/usr/bin/env bash
# Run thesis pipeline stages 01-07 in order (skip FinBERT train if SKIP_TRAIN=1)
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"

run() { echo "========== $1 =========="; bash "$1"; }

run "${DIR}/01_data_prepare.sh"
run "${DIR}/02_finbert_train_infer.sh"
run "${DIR}/03_period_panels.sh"
run "${DIR}/04_narrative_merge.sh"
run "${DIR}/05_tail_regression.sh"
run "${DIR}/06_main_specs_export.sh"
run "${DIR}/07_sample_coverage.sh"

echo "========== thesis pipeline stages 01-07 DONE =========="
