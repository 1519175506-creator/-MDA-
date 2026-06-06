#!/usr/bin/env bash
# Wait for C-line (2020-2024 SZSE infer) to finish, then:
#   1) splice B+C per-year parquets into full_predictions.parquet (2015-2024)
#   2) resume SSE infer (hs300_sh)
#   3) merge-predictions -> panel
#
# Single infer at a time: runs AFTER c_line bash exits.
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"

ART="${INTERACTIVE_ARTIFACTS_DIR:-artifacts}"
LOG="选题/data/logs/post_c_splice_sse_panel.log"
C_LOG="选题/data/logs/c_line_2020_2024.log"
SZSE_OUT="${ART}/full_predictions.parquet"
SSE_OUT="${ART}/sse_predictions_hs300.parquet"
MERGED="${ART}/merged_predictions.parquet"
PANEL="${ART}/monthly_factor_panel.parquet"
MODEL="artifacts/model_lora_v2"

log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

log "=== post-C pipeline waiting for C line ==="

c_years_ok() {
  for y in 2020 2021 2022 2023 2024; do
    p="${ART}/rebuild_split/per_year/c/full_predictions_szse_${y}.parquet"
    python -c "import pandas as pd; pd.read_parquet('$p')" 2>/dev/null || return 1
  done
  return 0
}

while true; do
  if grep -q "C line finished" "$C_LOG" 2>/dev/null && c_years_ok; then
    log "C line finished + all C parquets valid"
    break
  fi
  if pgrep -f "ifactor infer --source szse" >/dev/null 2>&1; then
    log "C-line infer still running; sleep 120s"
    sleep 120
    continue
  fi
  if c_years_ok && ! pgrep -f "b_line_2016_2019" >/dev/null 2>&1; then
    log "all C parquets valid and no szse infer (proceed)"
    break
  fi
  log "waiting for C line; sleep 120s"
  sleep 120
done

log "=== Step 1: splice SZSE 2015-2024 into full_predictions ==="
python - <<'PY'
import shutil
from datetime import datetime
from pathlib import Path

import pandas as pd

art = Path("artifacts")
years = list(range(2015, 2025))
out = art / "full_predictions.parquet"

def year_path(y: int) -> Path:
    if y <= 2019:
        return art / f"rebuild_split/per_year/b/full_predictions_szse_{y}.parquet"
    return art / f"rebuild_split/per_year/c/full_predictions_szse_{y}.parquet"

for y in years:
    p = year_path(y)
    if not p.exists():
        raise SystemExit(f"missing per-year parquet: {p}")
    pd.read_parquet(p)  # validate readable

if out.exists():
    bak = art / f"full_predictions.parquet.bak_{datetime.now().strftime('%Y%m%d_%H%M')}"
    shutil.copy2(out, bak)
    print(f"backup -> {bak}")

if out.exists():
    base = pd.read_parquet(out)
    base["qtm"] = pd.to_datetime(base["qtm"])
    base["_year"] = base["qtm"].dt.year
    keep = base[~base["_year"].isin(years)].drop(columns=["_year"])
else:
    keep = pd.DataFrame()

chunks = [keep] if len(keep) else []
for y in years:
    df = pd.read_parquet(year_path(y))
    chunks.append(df)
    print(f"  + {y}: {len(df):,} rows from {year_path(y).name}")

merged = pd.concat(chunks, ignore_index=True)
merged.to_parquet(out, index=False)
print(f"wrote {out} rows={len(merged):,}")
PY

log "=== Step 2: resume SSE infer (hs300_sh) ==="
ifactor infer --source sse \
  --exchange-scope hs300_sh \
  --model-dir "$MODEL" \
  --out "$SSE_OUT" \
  --resume 2>&1 | tee -a "$LOG"

log "=== Step 3: merge-predictions ==="
ifactor merge-predictions \
  --szse-predictions "$SZSE_OUT" \
  --sse-predictions "$SSE_OUT" \
  --out "$MERGED" 2>&1 | tee -a "$LOG"

log "=== Step 4: panel ==="
ifactor panel \
  --predictions "$MERGED" \
  --out "$PANEL" 2>&1 | tee -a "$LOG"

log "=== post-C pipeline DONE ==="
python - <<'PY'
import pandas as pd
from pathlib import Path
p = Path("artifacts/monthly_factor_panel.parquet")
df = pd.read_parquet(p)
df["year"] = df["year_month"].str[:4].astype(int)
sub = df[(df["year"] >= 2015) & (df["year"] <= 2024)]
print(f"panel rows 2015-2024: {len(sub):,}, stocks: {sub['scode'].nunique()}")
PY
