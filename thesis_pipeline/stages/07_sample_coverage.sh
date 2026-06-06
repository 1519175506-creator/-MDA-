#!/usr/bin/env bash
# Stage 7: sample coverage funnel report
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
[[ -f .venv/bin/activate ]] && source .venv/bin/activate

echo "[stage 07] report_sample_coverage.py"
python3 scripts/report_sample_coverage.py "$@"
