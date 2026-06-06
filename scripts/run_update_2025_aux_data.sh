#!/usr/bin/env bash
# Update auxiliary data for 2025 sample extension:
#   1) Market through 2026-05 (TuShare)
#   2) Guba posts 2025-01-01 .. today for HS300 scope
#   3) SSE e互动 merge crawl for HS300 Shanghai listings
#
# Usage:
#   bash scripts/run_update_2025_aux_data.sh market
#   bash scripts/run_update_2025_aux_data.sh targets   # write code lists only
#   bash scripts/run_update_2025_aux_data.sh guba
#   bash scripts/run_update_2025_aux_data.sh sse
#   bash scripts/run_update_2025_aux_data.sh daily_basic
#   bash scripts/run_update_2025_aux_data.sh watch     # wait crawls + downstream

set -euo pipefail
cd "$(dirname "$0")/.."
ART="artifacts"
MODE="${1:-all}"
MARKET_END="${MARKET_END_DATE:-20260531}"
GUBA_START="${GUBA_START_DATE:-2025-01-01}"
GUBA_END="${GUBA_END_DATE:-$(date +%Y-%m-%d)}"

log() { echo "[update-2025-aux] $*"; }

write_targets() {
  log "=== Export HS300 crawl target lists ==="
  python3 - <<'PY'
from pathlib import Path
import pandas as pd
from interactive_factor.crawl.targets import load_hs300_scope_scodes, write_targets_txt

art = Path("artifacts")
all_codes = load_hs300_scope_scodes()
write_targets_txt(all_codes, art / "crawl_targets_hs300_all.txt")
sh_codes = sorted(c for c in all_codes if str(c).startswith(("6", "9")))
write_targets_txt(sh_codes, art / "crawl_targets_hs300_sse.txt")
print({"n_all": len(all_codes), "n_sse_sh": len(sh_codes)})
PY
}

run_market() {
  log "=== Extend market through ${MARKET_END} ==="
  python3 scripts/extend_market_to_2025.py --end-date "${MARKET_END}"
  python3 - <<PY
import pandas as pd
from interactive_factor.config import THESIS_MARKET_DIR
for name in ("daily_hfq_hs300.parquet", "daily_basic_hs300.parquet"):
    p = THESIS_MARKET_DIR / name
    if p.is_file():
        df = pd.read_parquet(p, columns=["trade_date"])
        print(name, "max trade_date:", int(df["trade_date"].max()))
PY
}

run_daily_basic() {
  log "=== Extend daily_basic (Size/BM) through ${MARKET_END} ==="
  python3 scripts/extend_market_to_2025.py --end-date "${MARKET_END}" --only-daily-basic
}

run_guba() {
  write_targets
  log "=== Guba crawl ${GUBA_START} .. ${GUBA_END} (HS300 scope, merge) ==="
  python3 scripts/crawl_guba_missing_hs300.py crawl \
    --codes-file "${ART}/crawl_targets_hs300_all.txt" \
    --start-date "${GUBA_START}" \
    --end-date "${GUBA_END}" \
    --state "${ART}/crawl_guba_2025_state.json" \
    --resume \
    --flush-state-every 5
}

run_sse() {
  write_targets
  log "=== SSE e互动 merge crawl (HS300 SH, akshare) ==="
  python3 scripts/crawl_sse_e互动.py \
    --mode merge \
    --codes-file "${ART}/crawl_targets_hs300_sse.txt" \
    --failures-out "${ART}/sse_crawl_2025_failures.json"
}

case "${MODE}" in
  targets) write_targets ;;
  market) run_market ;;
  daily_basic) run_daily_basic ;;
  guba) run_guba ;;
  sse) run_sse ;;
  watch)
    bash scripts/watch_2025_aux_pipeline.sh
    ;;
  all)
    run_market
    run_guba
    run_sse
    ;;
  *)
    echo "Usage: $0 {targets|market|daily_basic|guba|sse|watch|all}"
    exit 1
    ;;
esac

log "DONE (${MODE})"
