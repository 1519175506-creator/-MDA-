"""Run thesis-recommended main specs on narrative gap panel (default sample 2017-2024)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from interactive_factor.market.returns import attach_forward_returns, load_daily_hfq, load_index_daily, load_trade_cal
from interactive_factor.narrative.align import filter_anatime_years

BASE = ["ln_mcap", "bm", "mom_6m"]


def _fill_controls(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in BASE:
        if c in out.columns:
            out[c] = out[c].fillna(out[c].median())
    return out


def _winsor(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        v = pd.to_numeric(out[c], errors="coerce")
        lo, hi = v.quantile(0.01), v.quantile(0.99)
        if pd.notna(lo) and pd.notna(hi):
            out[c] = v.clip(lo, hi)
    return out


def logit_cluster(df: pd.DataFrame, y: str, gap: str, cluster: str) -> dict:
    cols = BASE + [gap]
    use = df[[y, gap, cluster] + BASE].dropna().copy()
    use = _winsor(use, cols)
    X = sm.add_constant(use[cols].astype(float))
    m = sm.Logit(use[y].astype(float), X).fit(
        disp=0, maxiter=400, cov_type="cluster", cov_kwds={"groups": use[cluster].astype(str)}
    )
    return {
        "spec": "tail20_guba_logit",
        "y": y,
        "gap": gap,
        "cluster": cluster,
        "n_obs": int(m.nobs),
        "coef": float(m.params[gap]),
        "z": float(m.tvalues[gap]),
        "p": float(m.pvalues[gap]),
    }


def ols_cluster(df: pd.DataFrame, gap: str, cluster: str, *, subset: pd.Series) -> dict:
    use = _fill_controls(df.loc[subset]).dropna(subset=["ret_fwd_3m_excess", gap, cluster] + BASE)
    use = _winsor(use, BASE + [gap])
    X = sm.add_constant(use[[gap] + BASE].astype(float))
    m = sm.OLS(use["ret_fwd_3m_excess"].astype(float), X).fit(
        cov_type="cluster", cov_kwds={"groups": use[cluster].astype(str)}
    )
    return {
        "spec": "fwd3m_llm_x_int_hi_interaction",
        "y": "ret_fwd_3m_excess",
        "gap": gap,
        "cluster": cluster,
        "subset": "hi_interaction_p60_and_llm",
        "n_obs": int(m.nobs),
        "coef": float(m.params[gap]),
        "t": float(m.tvalues[gap]),
        "p": float(m.pvalues[gap]),
        "r2": float(m.rsquared),
    }


def oos_guba_tail20_hi75(df: pd.DataFrame) -> dict:
    q75 = df["interactive_n_questions"].quantile(0.75)
    hi = df.loc[df["interactive_n_questions"] >= q75].copy()
    y, gap = "Tail20", "narrative_gap_guba"
    cols = BASE + [gap]
    tr = hi.loc[hi["cutoff_ymd"] <= 20221231]
    te = hi.loc[hi["cutoff_ymd"] >= 20230101]
    tr = _fill_controls(tr).dropna(subset=[y] + cols + ["anatime"])
    te = _fill_controls(te).dropna(subset=[y] + cols + ["anatime"])
    tr = _winsor(tr, cols)
    te = _winsor(te, cols)
    m0 = LogisticRegression(max_iter=3000, class_weight="balanced")
    m1 = LogisticRegression(max_iter=3000, class_weight="balanced")
    m0.fit(tr[BASE], tr[y].astype(int))
    m1.fit(tr[cols], tr[y].astype(int))
    pb = m0.predict_proba(te[BASE])[:, 1]
    pf = m1.predict_proba(te[cols])[:, 1]
    d = float(roc_auc_score(te[y].astype(int), pf) - roc_auc_score(te[y].astype(int), pb))
    rng = np.random.default_rng(42)
    uniq = te["anatime"].astype(str).unique()
    te_r = te.reset_index(drop=True)
    deltas: list[float] = []
    for _ in range(1000):
        take = rng.choice(uniq, size=len(uniq), replace=True)
        idxs: list[int] = []
        for a in take:
            idxs.extend(te_r.index[te_r["anatime"].astype(str) == a].tolist())
        if len(idxs) < 15:
            continue
        yy = te_r.loc[idxs, y].astype(int).to_numpy()
        if len(np.unique(yy)) < 2:
            continue
        deltas.append(float(roc_auc_score(yy, pf[idxs]) - roc_auc_score(yy, pb[idxs])))
    return {
        "spec": "tail20_guba_oos_hi75",
        "n_test": int(len(te)),
        "delta_auc": d,
        "boot_mean_delta_auc": float(np.mean(deltas)) if deltas else np.nan,
        "boot_p_one_side": float(np.mean(np.array(deltas) <= 0.0)) if deltas else np.nan,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--panel",
        default="artifacts/thesis_teacher_concerns_2017_2024/panel_tail_jump.parquet",
        help="Tail/jump panel (or narrative gap panel if --build-panel-from-gap)",
    )
    ap.add_argument(
        "--out-dir",
        default="artifacts/thesis_teacher_concerns_2017_2024",
    )
    ap.add_argument("--year-start", type=int, default=2017)
    ap.add_argument("--year-end", type=int, default=2024)
    args = ap.parse_args()

    out = Path(args.out_dir)
    panel = filter_anatime_years(
        pd.read_parquet(args.panel),
        year_start=int(args.year_start),
        year_end=int(args.year_end),
    )

    prices = load_daily_hfq()
    open_days = load_trade_cal()
    idx = load_index_daily()
    df = attach_forward_returns(panel, prices, open_days, ts_code_col="ts_code", cutoff_col="cutoff_ymd", index=idx)

    rows: list[dict] = []
    for cl in ("anatime", "scode"):
        rows.append(logit_cluster(panel, "Tail20", "narrative_gap_guba", cl))
        rows.append(logit_cluster(panel, "Tail20", "gap_abnormal", cl))

    q60 = df["interactive_n_questions"].quantile(0.60)
    hi_llm = (df["interactive_n_questions"] >= q60) & df["gap_llm_optimism_x_interactive"].notna()
    for cl in ("anatime", "scode"):
        rows.append(ols_cluster(df, "gap_llm_optimism_x_interactive", cl, subset=hi_llm))

    rows.append(oos_guba_tail20_hi75(panel))

    out_df = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out / "13_recommended_main_results.csv", index=False, encoding="utf-8-sig")
    (out / "13_recommended_main_results.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(out_df.to_string(index=False))


if __name__ == "__main__":
    main()
