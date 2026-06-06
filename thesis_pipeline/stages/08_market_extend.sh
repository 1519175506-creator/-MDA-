#!/usr/bin/env bash
# Stage 8: extend TuShare market data (optional 2025+ sample)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
[[ -f .venv/bin/activate ]] && source .venv/bin/activate

END="${MARKET_END_DATE:-20260531}"
echo "[stage 08] extend_market_to_2025.py --end-date ${END}"
python3 scripts/extend_market_to_2025.py --end-date "${END}" "$@"
