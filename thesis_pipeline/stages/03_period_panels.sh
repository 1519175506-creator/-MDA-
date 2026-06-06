#!/usr/bin/env bash
# Stage 3: report-period panels (MD&A scope assumed built; guba + ann)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
[[ -f .venv/bin/activate ]] && source .venv/bin/activate
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"

MODEL="${MODEL_DIR:-artifacts/model_lora_v2}"

echo "[stage 03] guba-build --scope hs300"
python3 -m interactive_factor.cli guba-build --scope hs300 --model-dir "${MODEL}" --resume

if [[ "${SKIP_ANN:-0}" != "1" ]]; then
  echo "[stage 03] ann-build-period (2017-2024 scope)"
  python3 -m interactive_factor.cli ann-build-period --year-start 2017 --year-end 2024
fi

echo "[stage 03] narrative-build (interactive + mda panels)"
python3 -m interactive_factor.cli narrative-build
