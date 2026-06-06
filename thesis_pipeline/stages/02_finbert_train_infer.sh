#!/usr/bin/env bash
# Stage 2: FinBERT label → train → infer (SZSE + merge path)
# Env: SKIP_TRAIN=1 to only infer; MAX_FILES=10 for smoke test
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
[[ -f .venv/bin/activate ]] && source .venv/bin/activate
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"

MODEL="${MODEL_DIR:-artifacts/model_lora_v2}"
MAX="${MAX_FILES:-0}"
MAX_ARG=()
[[ "${MAX}" != "0" ]] && MAX_ARG=(--max-files "${MAX}")

if [[ "${SKIP_LABEL:-0}" != "1" ]]; then
  echo "[stage 02] ifactor label"
  python3 -m interactive_factor.cli label
fi

if [[ "${SKIP_TRAIN:-0}" != "1" ]]; then
  echo "[stage 02] ifactor train --model-dir ${MODEL}"
  python3 -m interactive_factor.cli train --model-dir "${MODEL}"
fi

echo "[stage 02] ifactor infer (SZSE)"
python3 -m interactive_factor.cli infer --model-dir "${MODEL}" "${MAX_ARG[@]}" --resume

if [[ "${RUN_SSE:-1}" == "1" ]]; then
  echo "[stage 02] ifactor infer (SSE hs300_sh)"
  python3 -m interactive_factor.cli infer --source sse --exchange-scope hs300_sh \
    --model-dir "${MODEL}" --out artifacts/sse_predictions_hs300.parquet --resume "${MAX_ARG[@]}"
fi

echo "[stage 02] ifactor merge-predictions"
python3 -m interactive_factor.cli merge-predictions \
  --sse-predictions artifacts/sse_predictions_hs300.parquet
