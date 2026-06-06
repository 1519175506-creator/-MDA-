#!/usr/bin/env bash
# Stage 4: merge narrative gaps (incl. guba channel)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
[[ -f .venv/bin/activate ]] && source .venv/bin/activate

echo "[stage 04] narrative-merge-guba"
python3 -m interactive_factor.cli narrative-merge-guba

echo "[stage 04] wrote narrative_gap_hs300.parquet (see artifacts/)"
