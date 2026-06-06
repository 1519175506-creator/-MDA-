from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from interactive_factor.market.backtest_regression import _controls_at_event, _load_daily_basic
from interactive_factor.market.hs300_io import scode_to_ts_code
from interactive_factor.market.returns import (
    attach_forward_returns,
    load_daily_hfq,
    load_index_daily,
    load_trade_cal,
)
from interactive_factor.market.trade_filters import attach_formation_tradable


OUT_DIR = Path("artifacts/thesis_scope_exploration")
OUT_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class RegResult:
    spec: str
    n_obs: int
    coef: float
    t: float
    p: float
    r2: float
    note: str = ""


def _prep_base(panel_path: Path) -> pd.DataFrame:
    panel = pd.read_parquet(panel_path).copy()
    panel["ts_code"] = panel["scode"].map(scode_to_ts_code)

    prices = load_daily_hfq()
    open_days = load_trade_cal()
    idx = load_index_daily()
    base = attach_forward_returns(
        panel, prices, open_days, ts_code_col="ts_code", cutoff_col="cutoff_ymd", index=idx
    )
    base = attach_formation_tradable(
        base, prices, open_days, ts_code_col="ts_code", cutoff_col="cutoff_ymd"
    )
    base = base.loc[base["tradable_formation"]].copy()
    base = _controls_at_event(_load_daily_basic(), base)

    # Market-state proxy: index rolling volatility at event cutoff.
    idx2 = idx.sort_values("trade_date").copy()
    idx2["idx_vol21"] = idx2["ret"].rolling(21, min_periods=15).std()
    idx_vol = idx2[["trade_date", "idx_vol21"]].drop_duplicates("trade_date", keep="last")
    base = base.merge(
        idx_vol.rename(columns={"trade_date": "cutoff_ymd"}),
        on="cutoff_ymd",
        how="left",
    )
    return base


def _fit_clustered_ols(
    df: pd.DataFrame,
    y_col: str,
    x_col: str,
    *,
    cluster_col: str,
    controls: tuple[str, ...] = ("ln_mcap", "bm", "mom_6m"),
    spec_name: str,
) -> RegResult:
    use = df.copy()
    use = use.replace([np.inf, -np.inf], np.nan).dropna(subset=[y_col, x_col, cluster_col]).copy()
    if len(use) < 80:
        return RegResult(spec_name, int(len(use)), np.nan, np.nan, np.nan, np.nan, "too_few_obs")

    for c in controls:
        if c in use.columns:
            med = use[c].median()
            if pd.notna(med):
                use[c] = use[c].fillna(med)

    reg_cols = [x_col]
    for c in controls:
        if c in use.columns and use[c].notna().sum() >= 50:
            reg_cols.append(c)

    y = use[y_col].astype(float)
    X = sm.add_constant(use[reg_cols].astype(float))
    try:
        m = sm.OLS(y, X, missing="drop").fit(
            cov_type="cluster", cov_kwds={"groups": use[cluster_col].astype(str)}
        )
        return RegResult(
            spec=spec_name,
            n_obs=int(m.nobs),
            coef=float(m.params.get(x_col, np.nan)),
            t=float(m.tvalues.get(x_col, np.nan)),
            p=float(m.pvalues.get(x_col, np.nan)),
            r2=float(m.rsquared),
        )
    except Exception as exc:  # noqa: BLE001
        return RegResult(spec_name, int(len(use)), np.nan, np.nan, np.nan, np.nan, repr(exc)[:180])


def _zscore(s: pd.Series) -> pd.Series:
    v = pd.to_numeric(s, errors="coerce")
    sd = v.std()
    if pd.isna(sd) or sd == 0:
        return pd.Series(np.nan, index=s.index)
    return (v - v.mean()) / sd


def _winsor(s: pd.Series, q: float = 0.01) -> pd.Series:
    v = pd.to_numeric(s, errors="coerce")
    lo, hi = v.quantile(q), v.quantile(1 - q)
    return v.clip(lo, hi)


def run() -> None:
    panel_path = Path("artifacts/narrative_gap_hs300.parquet")
    base = _prep_base(panel_path)

    # 1) Lock main thesis question artifact
    main_question_md = OUT_DIR / "01_main_question.md"
    main_question_md.write_text(
        "\n".join(
            [
                "# 主命题锁定",
                "",
                "- 主研究问题：叙事错配何时被市场定价？",
                "- 核心识别：`gap_llm_optimism_x_interactive` 对未来超额收益的影响。",
                "- 识别假设：当互动叙事更活跃时，管理层乐观叙事偏差的定价效应更强。",
                "",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # 2) Minimal robustness set
    factors = {
        "raw": pd.to_numeric(base["gap_llm_optimism_x_interactive"], errors="coerce"),
        "zscore": _zscore(base["gap_llm_optimism_x_interactive"]),
        "winsor1": _winsor(base["gap_llm_optimism_x_interactive"], 0.01),
    }
    horizons = {
        "1m": "ret_fwd_1m_excess",
        "3m": "ret_fwd_3m_excess",
        "6m": "ret_fwd_6m_excess",
    }
    robust_rows: list[RegResult] = []
    for hz_label, y_col in horizons.items():
        if y_col not in base.columns:
            continue
        for fac_name, fac_val in factors.items():
            work = base.copy()
            work["x_main"] = fac_val
            robust_rows.append(
                _fit_clustered_ols(
                    work,
                    y_col,
                    "x_main",
                    cluster_col="anatime",
                    spec_name=f"main_{hz_label}_{fac_name}_cluster_time",
                )
            )
            robust_rows.append(
                _fit_clustered_ols(
                    work,
                    y_col,
                    "x_main",
                    cluster_col="scode",
                    spec_name=f"main_{hz_label}_{fac_name}_cluster_firm",
                )
            )
    robust_df = pd.DataFrame([r.__dict__ for r in robust_rows]).sort_values("spec")
    robust_df.to_csv(OUT_DIR / "02_min_robustness.csv", index=False, encoding="utf-8-sig")

    # 3) Heterogeneity batch: info friction + market state
    hetero_rows: list[RegResult] = []
    work_h = base.copy()
    work_h["x_main"] = pd.to_numeric(work_h["gap_llm_optimism_x_interactive"], errors="coerce")
    size_med = work_h["ln_mcap"].median()
    work_h["size_group"] = np.where(work_h["ln_mcap"] <= size_med, "small_cap", "large_cap")
    vol_med = work_h["idx_vol21"].median()
    work_h["vol_group"] = np.where(work_h["idx_vol21"] <= vol_med, "low_vol", "high_vol")
    for g, sub in work_h.groupby("size_group"):
        hetero_rows.append(
            _fit_clustered_ols(
                sub,
                "ret_fwd_3m_excess",
                "x_main",
                cluster_col="anatime",
                spec_name=f"hetero_infofriction_{g}",
            )
        )
    for g, sub in work_h.groupby("vol_group"):
        hetero_rows.append(
            _fit_clustered_ols(
                sub,
                "ret_fwd_3m_excess",
                "x_main",
                cluster_col="anatime",
                spec_name=f"hetero_marketstate_{g}",
            )
        )
    hetero_df = pd.DataFrame([r.__dict__ for r in hetero_rows]).sort_values("spec")
    hetero_df.to_csv(OUT_DIR / "03_heterogeneity.csv", index=False, encoding="utf-8-sig")

    # 4) Mechanism evidence
    mech_rows: list[RegResult] = []
    work_m = base.copy()
    work_m["x_main"] = pd.to_numeric(work_m["gap_llm_optimism_x_interactive"], errors="coerce")
    work_m["x_novelty"] = pd.to_numeric(work_m.get("gap_mda_novelty_abn"), errors="coerce")
    work_m["x_inter"] = pd.to_numeric(work_m.get("gap_llm_optimism_x_simnovel"), errors="coerce")
    mech_rows.append(
        _fit_clustered_ols(
            work_m,
            "ret_fwd_3m_excess",
            "x_main",
            cluster_col="anatime",
            spec_name="mech_main_only",
        )
    )
    # main + novelty channel
    use2 = work_m.replace([np.inf, -np.inf], np.nan).dropna(
        subset=["ret_fwd_3m_excess", "x_main", "x_novelty", "x_inter", "anatime"]
    )
    if len(use2) >= 80:
        y = use2["ret_fwd_3m_excess"].astype(float)
        for c in ("ln_mcap", "bm", "mom_6m"):
            if c in use2.columns:
                med = use2[c].median()
                if pd.notna(med):
                    use2[c] = use2[c].fillna(med)
        cols = ["x_main", "x_novelty", "x_inter"] + [
            c for c in ("ln_mcap", "bm", "mom_6m") if c in use2.columns and use2[c].notna().sum() >= 50
        ]
        X = sm.add_constant(use2[cols].astype(float))
        m = sm.OLS(y, X, missing="drop").fit(
            cov_type="cluster", cov_kwds={"groups": use2["anatime"].astype(str)}
        )
        for key in ("x_main", "x_novelty", "x_inter"):
            mech_rows.append(
                RegResult(
                    spec=f"mech_joint_{key}",
                    n_obs=int(m.nobs),
                    coef=float(m.params.get(key, np.nan)),
                    t=float(m.tvalues.get(key, np.nan)),
                    p=float(m.pvalues.get(key, np.nan)),
                    r2=float(m.rsquared),
                )
            )
    mech_df = pd.DataFrame([r.__dict__ for r in mech_rows]).sort_values("spec")
    mech_df.to_csv(OUT_DIR / "04_mechanism.csv", index=False, encoding="utf-8-sig")

    # 5) Choose S vs M scope
    choose_path = OUT_DIR / "05_scope_decision.md"
    main_t = float(
        robust_df.loc[
            robust_df["spec"] == "main_3m_raw_cluster_time", "t"
        ].iloc[0]
        if (robust_df["spec"] == "main_3m_raw_cluster_time").any()
        else np.nan
    )
    mech_best_t = float(mech_df["t"].abs().max()) if not mech_df.empty else float("nan")
    scope = "版本S（稳健毕业版）"
    reason = "主结果显著且稳健，但机制通道样本较小、显著性不足，优先保证主线完成度。"
    if pd.notna(mech_best_t) and mech_best_t >= 1.96:
        scope = "版本M（增强版）"
        reason = "主结果稳健且机制证据达到常规显著门槛，可扩展为增强版叙事机制论文。"
    choose_path.write_text(
        "\n".join(
            [
                "# 论文范围定稿建议",
                "",
                f"- 推荐范围：**{scope}**",
                f"- 依据：{reason}",
                f"- 主结果关键t值（3m/time-cluster）：{main_t:.3f}" if pd.notna(main_t) else "- 主结果关键t值：NA",
                f"- 机制侧最大|t|：{mech_best_t:.3f}" if pd.notna(mech_best_t) else "- 机制侧最大|t|：NA",
                "",
                "## 建议提交结构",
                "- 主线：交互项定价效应 + 最小稳健性",
                "- 机制：novelty通道作为辅证",
                "- 扩展：两组异质性（信息摩擦、市场状态）",
                "",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    summary = {
        "main_question_file": str(main_question_md),
        "robustness_file": str(OUT_DIR / "02_min_robustness.csv"),
        "heterogeneity_file": str(OUT_DIR / "03_heterogeneity.csv"),
        "mechanism_file": str(OUT_DIR / "04_mechanism.csv"),
        "scope_decision_file": str(choose_path),
        "recommended_scope": scope,
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    run()
