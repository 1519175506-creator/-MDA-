#!/usr/bin/env python3
"""Regenerate artifacts/charts for「全无效」股票–月：embed JSON + 汇报用 PNG."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_mpl_dir = _ROOT / ".mpl_config"
_mpl_dir.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_mpl_dir))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from interactive_factor.config import LABEL2ID  # noqa: E402


def main() -> None:
    pred_path = _ROOT / "artifacts" / "full_predictions.parquet"
    out_dir = _ROOT / "artifacts" / "charts"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "all_invalid_by_month.embed.json"
    out_png = out_dir / "all_invalid_stock_months_by_month.png"

    inv_id = int(LABEL2ID["无效"])
    pred = pd.read_parquet(pred_path)
    pred["qtm"] = pd.to_datetime(pred["qtm"])
    pred["year_month"] = pred["qtm"].dt.to_period("M").astype(str)
    all_inv = pred.groupby(["scode", "year_month"])["pred_id"].apply(lambda s: (s == inv_id).all())
    inv_pairs = all_inv[all_inv].reset_index()[["scode", "year_month"]]
    by_ym = inv_pairs.groupby("year_month").size().sort_index()
    cats = by_ym.index.tolist()
    counts = [int(x) for x in by_ym.values]
    payload = {
        "categories": cats,
        "counts": counts,
        "total_pairs": int(len(inv_pairs)),
        "n_months": int(len(by_ym)),
    }
    out_json.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out_json}  total_pairs={payload['total_pairs']}  n_months={payload['n_months']}")

    fig, ax = plt.subplots(figsize=(12, 4.2))
    ax.bar(range(len(counts)), counts, color="#2c5282", width=0.85)
    step = max(1, len(cats) // 18)
    ax.set_xticks(range(0, len(cats), step))
    ax.set_xticklabels([cats[i] for i in range(0, len(cats), step)], rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Count (stock-months)")
    ax.set_xlabel("Calendar month (year_month)")
    ax.set_title("Stock-months with every hard label = INVALID (by month)")
    fig.text(
        0.5,
        0.02,
        "Def.: all interactive Q&A in that month for that stock have argmax pred = INVALID | Source: artifacts/full_predictions.parquet",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=[0, 0.07, 1, 1])
    fig.savefig(out_png, dpi=160)
    plt.close(fig)
    print(f"Wrote {out_png}")


if __name__ == "__main__":
    main()
