#!/usr/bin/env bash
# Stage 5: Tail/Jump labels + main Logit regressions
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
[[ -f .venv/bin/activate ]] && source .venv/bin/activate

echo "[stage 05] run_tail_jump_main_regression.py"
python3 scripts/run_tail_jump_main_regression.py "$@"
