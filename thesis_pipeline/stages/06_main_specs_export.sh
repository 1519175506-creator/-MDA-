#!/usr/bin/env bash
# Stage 6: export recommended main specs (H1, H1', H3)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
[[ -f .venv/bin/activate ]] && source .venv/bin/activate

echo "[stage 06] run_recommended_main_specs.py"
python3 scripts/run_recommended_main_specs.py "$@"
