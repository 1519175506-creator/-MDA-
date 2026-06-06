#!/usr/bin/env bash
# Stage 9: ann LLM labeling (after OCR) — optional extension
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
[[ -f .venv/bin/activate ]] && source .venv/bin/activate

MODE="${1:-label}"
shift || true

case "${MODE}" in
  label)
    echo "[stage 09] ifactor ann-label-llm"
    python3 -m interactive_factor.cli ann-label-llm "$@"
    ;;
  monitor)
    echo "[stage 09] monitor OCR then ann pipeline"
    bash scripts/monitor_ocr_and_run_ann_pipeline.sh "$@"
    ;;
  pipeline)
    echo "[stage 09] run_ann_pipeline_2015_2024.sh"
    bash scripts/run_ann_pipeline_2015_2024.sh "$@"
    ;;
  *)
    echo "Usage: $0 {label|monitor|pipeline} [args...]"
    exit 1
    ;;
esac
