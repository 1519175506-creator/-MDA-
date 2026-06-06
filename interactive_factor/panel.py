from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from interactive_factor.config import LABEL2ID


def _fundamental_id() -> int:
    return int(LABEL2ID["基本面"])


def _spec_id() -> int:
    return int(LABEL2ID["投机"])


def _invalid_id() -> int:
    return int(LABEL2ID["无效"])


def build_monthly_panel(predictions_parquet: Path, out_parquet: Path) -> Path:
    df = pd.read_parquet(predictions_parquet)
    if df.empty:
        raise RuntimeError("Predictions parquet is empty")
    df = df.copy()
    df["qtm"] = pd.to_datetime(df["qtm"])
    df["year_month"] = df["qtm"].dt.to_period("M").astype(str)

    fid = _fundamental_id()
    sid = _spec_id()
    inv = _invalid_id()

    prob_fid = f"prob_{fid}"
    prob_sid = f"prob_{sid}"

    def agg(g: pd.DataFrame) -> pd.Series:
        n = len(g)
        hard = float((g["pred_id"] == fid).sum() / n) if n else float("nan")
        denom_ex = int((g["pred_id"] != inv).sum())
        hard_ex = float((g["pred_id"] == fid).sum() / denom_ex) if denom_ex > 0 else float("nan")
        mean_basic = float(g[prob_fid].mean()) if prob_fid in g.columns else float("nan")
        mean_spec = float(g[prob_sid].mean()) if prob_sid in g.columns else float("nan")
        return pd.Series(
            {
                "n_questions": n,
                "factor_a_hard_share_basic": hard,
                "factor_a_hard_share_basic_ex_invalid": hard_ex,
                "factor_b_mean_prob_basic": mean_basic,
                "factor_c_basic_minus_spec_soft": mean_basic - mean_spec,
            }
        )

    panel = df.groupby(["scode", "year_month"], sort=True, group_keys=False).apply(agg).reset_index()
    # 硬标签全为「无效」时 hard_ex 为 NaN；策略用因子时直接剔除这些股票–月
    n_before = len(panel)
    panel = panel.dropna(subset=["factor_a_hard_share_basic_ex_invalid"])
    dropped = n_before - len(panel)
    if dropped:
        print(f"[panel] dropped {dropped} stock-months (all hard preds = 无效, ex_invalid undefined)", file=sys.stderr)
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(out_parquet, index=False)
    return out_parquet
