#!/usr/bin/env bash
# Stage 1: data stats / prepare
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
[[ -f .venv/bin/activate ]] && source .venv/bin/activate
echo "[stage 01] ifactor prepare"
python3 -m interactive_factor.cli prepare "$@"
