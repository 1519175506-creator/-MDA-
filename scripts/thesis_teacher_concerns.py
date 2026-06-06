from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from interactive_factor.market.backtest_regression import _controls_at_event, _load_daily_basic
from interactive_factor.market.hs300_io import scode_to_ts_code
from interactive_factor.market.returns import load_daily_hfq, load_index_daily, load_trade_cal
from interactive_factor.market.trade_filters import attach_formation_tradable


OUT_DIR = Path("artifacts/thesis_teacher_concerns")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _next_open_idx(open_days: np.ndarray, d: int) -> int | None:
    i = int(np.searchsorted(open_days, d, side="right"))
    if i >= len(open_days):
        return None
    return i


def _prepare_base() -> pd.DataFrame:
    panel = pd.read_parquet("artifacts/narrative_gap_hs300.parquet").copy()
    panel["ts_code"] = panel["scode"].map(scode_to_ts_code)

    prices = load_daily_hfq().copy()
    open_days = np.asarray(load_trade_cal(), dtype=np.int64)
    idx = load_index_daily().copy()
    idx_ret = idx.sort_values("trade_date").set_index("trade_date")["ret"].astype(float)

    panel = attach_formation_tradable(
        panel, prices, open_days.tolist(), ts_code_col="ts_code", cutoff_col="cutoff_ymd"
    )
    panel = panel.loc[panel["tradable_formation"]].copy()
    panel = _controls_at_event(_load_daily_basic(), panel)
    panel = panel.replace([np.inf, -np.inf], np.nan)

    px = prices[["ts_code", "trade_date", "ret"]].copy()
    px["trade_date"] = pd.to_numeric(px["trade_date"], errors="coerce").astype(int)
    px["ret"] = pd.to_numeric(px["ret"], errors="coerce")
    stock_ret = {
        tc: g.sort_values("trade_date").set_index("trade_date")["ret"].astype(float)
        for tc, g in px.groupby("ts_code")
    }

    tail_min: list[float] = []
    jump_rv: list[float] = []
    rv_3m: list[float] = []

    horizon_sessions = 63
    for r in panel.itertuples(index=False):
        tc = str(getattr(r, "ts_code"))
        cutoff = int(getattr(r, "cutoff_ymd"))
        sidx = _next_open_idx(open_days, cutoff)
        if sidx is None:
            tail_min.append(np.nan)
            jump_rv.append(np.nan)
            rv_3m.append(np.nan)
            continue
        eidx = sidx + horizon_sessions - 1
        if eidx >= len(open_days):
            tail_min.append(np.nan)
            jump_rv.append(np.nan)
            rv_3m.append(np.nan)
            continue
        days = open_days[sidx : eidx + 1]
        sret = stock_ret.get(tc)
        if sret is None:
            tail_min.append(np.nan)
            jump_rv.append(np.nan)
            rv_3m.append(np.nan)
            continue
        sr = sret.reindex(days)
        ir = idx_ret.reindex(days)
        er = (sr - ir).dropna()
        if len(er) < 21:
            tail_min.append(np.nan)
            jump_rv.append(np.nan)
            rv_3m.append(np.nan)
            continue
        arr = er.to_numpy(dtype=float)
        rv = float(np.sqrt(np.sum(arr**2)))
        if len(arr) >= 2:
            bv_raw = float((np.pi / 2.0) * np.sum(np.abs(arr[1:]) * np.abs(arr[:-1])))
            bv = float(np.sqrt(max(bv_raw, 0.0)))
            jump = float(max(rv - bv, 0.0))
        else:
            jump = np.nan
        tail_min.append(float(np.min(arr)))
        jump_rv.append(jump)
        rv_3m.append(rv)

    out = panel.copy()
    out["tail_min_excess_3m"] = tail_min
    out["jumprv_3m"] = jump_rv
    out["rv_3m"] = rv_3m

    q5 = out["tail_min_excess_3m"].quantile(0.05)
    q20 = out["tail_min_excess_3m"].quantile(0.20)
    jq80 = out["jumprv_3m"].quantile(0.80)

    out["Tail5"] = (out["tail_min_excess_3m"] <= q5).astype(float)
    out["Tail20"] = (out["tail_min_excess_3m"] <= q20).astype(float)
    out["JumpRV"] = out["jumprv_3m"]
    out["JumpRV80"] = (out["jumprv_3m"] >= jq80).astype(float)
    return out


def _model_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    use = df.copy()
    for c in ("ln_mcap", "bm", "mom_6m"):
        if c in use.columns:
            med = use[c].median()
            if pd.notna(med):
                use[c] = use[c].fillna(med)
    base_cols = ["ln_mcap", "bm", "mom_6m"]
    full_cols = base_cols + [
        "narrative_gap_interactive",
        "narrative_gap_guba",
        "gap_llm_optimism_x_interactive",
    ]
    Xb = use[base_cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    Xf = use[full_cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    for c in Xf.columns:
        v = Xf[c]
        lo, hi = v.quantile(0.01), v.quantile(0.99)
        if pd.notna(lo) and pd.notna(hi):
            Xf[c] = v.clip(lo, hi)
    for c in Xb.columns:
        v = Xb[c]
        lo, hi = v.quantile(0.01), v.quantile(0.99)
        if pd.notna(lo) and pd.notna(hi):
            Xb[c] = v.clip(lo, hi)
    return Xb, Xf


def _fit_logit_auc(train: pd.DataFrame, test: pd.DataFrame, y_col: str) -> dict:
    xbt, xft = _model_matrix(train)
    xbs, xfs = _model_matrix(test)
    yt = pd.to_numeric(train[y_col], errors="coerce")
    ys = pd.to_numeric(test[y_col], errors="coerce")

    tr = pd.concat([yt, xbt, xft], axis=1).dropna()
    te = pd.concat([ys, xbs, xfs], axis=1).dropna()
    if tr.empty or te.empty:
        return {"n_train": len(tr), "n_test": len(te), "auc_base": np.nan, "auc_full": np.nan, "delta_auc": np.nan}
    if tr[y_col].nunique() < 2 or te[y_col].nunique() < 2:
        return {"n_train": len(tr), "n_test": len(te), "auc_base": np.nan, "auc_full": np.nan, "delta_auc": np.nan}

    xb_cols = ["ln_mcap", "bm", "mom_6m"]
    xf_cols = xb_cols + ["narrative_gap_interactive", "narrative_gap_guba", "gap_llm_optimism_x_interactive"]

    m0 = LogisticRegression(max_iter=2000, class_weight="balanced")
    m1 = LogisticRegression(max_iter=2000, class_weight="balanced")
    m0.fit(tr[xb_cols], tr[y_col].astype(int))
    m1.fit(tr[xf_cols], tr[y_col].astype(int))

    p0 = m0.predict_proba(te[xb_cols])[:, 1]
    p1 = m1.predict_proba(te[xf_cols])[:, 1]
    auc0 = roc_auc_score(te[y_col].astype(int), p0)
    auc1 = roc_auc_score(te[y_col].astype(int), p1)
    return {
        "n_train": int(len(tr)),
        "n_test": int(len(te)),
        "auc_base": float(auc0),
        "auc_full": float(auc1),
        "delta_auc": float(auc1 - auc0),
    }


def _cluster_bootstrap_delta_auc(test_df: pd.DataFrame, probs_base: np.ndarray, probs_full: np.ndarray, y: np.ndarray, cluster: np.ndarray, *, n_boot: int = 500) -> dict:
    uniq = pd.Series(cluster).dropna().unique().tolist()
    if len(uniq) < 3:
        return {"delta_auc_boot_mean": np.nan, "delta_auc_boot_p": np.nan}
    rng = np.random.default_rng(42)
    deltas: list[float] = []
    test_df = test_df.reset_index(drop=True)
    for _ in range(n_boot):
        take = rng.choice(uniq, size=len(uniq), replace=True)
        idxs: list[int] = []
        for c in take:
            idxs.extend(test_df.index[test_df["anatime"].astype(str) == str(c)].tolist())
        if len(idxs) < 30:
            continue
        yy = y[idxs]
        if len(np.unique(yy)) < 2:
            continue
        try:
            a0 = roc_auc_score(yy, probs_base[idxs])
            a1 = roc_auc_score(yy, probs_full[idxs])
            deltas.append(float(a1 - a0))
        except Exception:
            continue
    if not deltas:
        return {"delta_auc_boot_mean": np.nan, "delta_auc_boot_p": np.nan}
    arr = np.asarray(deltas, dtype=float)
    p_one_side = float(np.mean(arr <= 0.0))
    return {"delta_auc_boot_mean": float(arr.mean()), "delta_auc_boot_p": p_one_side}


def _full_sample_logit(df: pd.DataFrame, y_col: str, cluster_col: str) -> dict:
    work = df.copy()
    y = pd.to_numeric(work[y_col], errors="coerce")
    Xb, Xf = _model_matrix(work)
    use = pd.concat([y, Xf, work[[cluster_col]]], axis=1).dropna().copy()
    if use.empty or use[y_col].nunique() < 2:
        return {"coef_gap_main": np.nan, "z_gap_main": np.nan, "p_gap_main": np.nan, "n_obs": 0}
    X = sm.add_constant(
        use[
            [
                "ln_mcap",
                "bm",
                "mom_6m",
                "narrative_gap_interactive",
                "narrative_gap_guba",
                "gap_llm_optimism_x_interactive",
            ]
        ].astype(float)
    )
    rob = sm.Logit(use[y_col].astype(float), X).fit(
        disp=0,
        maxiter=300,
        cov_type="cluster",
        cov_kwds={"groups": use[cluster_col].astype(str)},
    )
    key = "gap_llm_optimism_x_interactive"
    return {
        "coef_gap_main": float(rob.params.get(key, np.nan)),
        "z_gap_main": float(rob.tvalues.get(key, np.nan)),
        "p_gap_main": float(rob.pvalues.get(key, np.nan)),
        "n_obs": int(rob.nobs),
    }


def run() -> None:
    df = _prepare_base()
    df.to_parquet(OUT_DIR / "panel_tail_jump.parquet", index=False)

    # 1) Full-sample logit with different cluster settings (solve small cluster concern)
    rows = []
    for y in ("Tail5", "Tail20", "JumpRV80"):
        for cl in ("anatime", "scode"):
            r = _full_sample_logit(df, y, cl)
            r.update({"y": y, "cluster": cl})
            rows.append(r)
    full_logit = pd.DataFrame(rows)
    full_logit.to_csv(OUT_DIR / "01_full_sample_logit_cluster_compare.csv", index=False, encoding="utf-8-sig")

    # 2) Suggested main test: train<=2022, test>=2023
    train = df.loc[df["cutoff_ymd"] <= 20221231].copy()
    test = df.loc[df["cutoff_ymd"] >= 20230101].copy()
    main_rows = []
    for y in ("Tail5", "Tail20", "JumpRV80"):
        res = _fit_logit_auc(train, test, y)
        res.update({"y": y, "split": "train<=2022_test>=2023"})
        # bootstrap test-side report-period clusters for delta AUC
        y_test = pd.to_numeric(test[y], errors="coerce")
        xb, xf = _model_matrix(test)
        train_y = pd.to_numeric(train[y], errors="coerce")
        tr_xb, tr_xf = _model_matrix(train)
        tr = pd.concat([train_y, tr_xb, tr_xf[["narrative_gap_interactive", "narrative_gap_guba", "gap_llm_optimism_x_interactive"]]], axis=1).dropna()
        te = pd.concat(
            [
                y_test,
                xf,
                test[["anatime"]].copy(),
            ],
            axis=1,
        ).dropna().copy()
        if (not tr.empty) and (not te.empty) and tr[y].nunique() >= 2 and te[y].nunique() >= 2:
            cols_b = ["ln_mcap", "bm", "mom_6m"]
            cols_f = cols_b + ["narrative_gap_interactive", "narrative_gap_guba", "gap_llm_optimism_x_interactive"]
            m0 = LogisticRegression(max_iter=2000, class_weight="balanced")
            m1 = LogisticRegression(max_iter=2000, class_weight="balanced")
            m0.fit(tr[cols_b], tr[y].astype(int))
            m1.fit(tr[cols_f], tr[y].astype(int))
            pb = m0.predict_proba(te[cols_b])[:, 1]
            pf = m1.predict_proba(te[cols_f])[:, 1]
            bs = _cluster_bootstrap_delta_auc(
                te,
                pb,
                pf,
                te[y].astype(int).to_numpy(),
                te["anatime"].astype(str).to_numpy(),
                n_boot=500,
            )
            res.update(bs)
        else:
            res.update({"delta_auc_boot_mean": np.nan, "delta_auc_boot_p": np.nan})
        main_rows.append(res)
    main_auc = pd.DataFrame(main_rows)
    main_auc.to_csv(OUT_DIR / "02_main_split_auc.csv", index=False, encoding="utf-8-sig")

    # 3) Rolling/expanding OOS to address short test-window concern
    folds = [(20211231, 20220101, 20221231), (20221231, 20230101, 20231231), (20231231, 20240101, 20241231)]
    fold_rows = []
    for train_end, test_start, test_end in folds:
        tr = df.loc[df["cutoff_ymd"] <= train_end].copy()
        te = df.loc[(df["cutoff_ymd"] >= test_start) & (df["cutoff_ymd"] <= test_end)].copy()
        for y in ("Tail5", "Tail20", "JumpRV80"):
            rr = _fit_logit_auc(tr, te, y)
            rr.update({"y": y, "train_end": train_end, "test_start": test_start, "test_end": test_end})
            fold_rows.append(rr)
    rolling_auc = pd.DataFrame(fold_rows)
    rolling_auc.to_csv(OUT_DIR / "03_rolling_oos_auc.csv", index=False, encoding="utf-8-sig")

    # 4) Leave-one-anatime-out CV AUC (maximizes use of limited periods)
    loo_rows = []
    anatimes = sorted(df["anatime"].dropna().astype(str).unique().tolist())
    for y in ("Tail5", "Tail20", "JumpRV80"):
        auc_base_list = []
        auc_full_list = []
        for a in anatimes:
            tr = df.loc[df["anatime"].astype(str) != a].copy()
            te = df.loc[df["anatime"].astype(str) == a].copy()
            rr = _fit_logit_auc(tr, te, y)
            if pd.notna(rr["auc_base"]) and pd.notna(rr["auc_full"]):
                auc_base_list.append(rr["auc_base"])
                auc_full_list.append(rr["auc_full"])
        if auc_base_list:
            loo_rows.append(
                {
                    "y": y,
                    "n_folds_used": len(auc_base_list),
                    "auc_base_mean": float(np.mean(auc_base_list)),
                    "auc_full_mean": float(np.mean(auc_full_list)),
                    "delta_auc_mean": float(np.mean(np.asarray(auc_full_list) - np.asarray(auc_base_list))),
                }
            )
        else:
            loo_rows.append(
                {
                    "y": y,
                    "n_folds_used": 0,
                    "auc_base_mean": np.nan,
                    "auc_full_mean": np.nan,
                    "delta_auc_mean": np.nan,
                }
            )
    loo_auc = pd.DataFrame(loo_rows)
    loo_auc.to_csv(OUT_DIR / "04_loo_anatime_auc.csv", index=False, encoding="utf-8-sig")

    # 5) Write concern-by-concern response draft
    n_clusters_time = int(df["anatime"].dropna().nunique())
    n_clusters_firm = int(df["scode"].dropna().nunique())
    y_mean = {
        y: float(df[y].mean()) for y in ("Tail5", "Tail20", "JumpRV80")
    }
    response = [
        "# 老师质疑逐条回应（自动生成）",
        "",
        "## 1) 预研与正式因变量错位",
        "- 已切换到正式口径：`Tail5`、`Tail20`、`JumpRV`（并构造二分类 `JumpRV80` 供 Logit）。",
        "- 数据文件：`panel_tail_jump.parquet`；AUC结果：`02_main_split_auc.csv`。",
        "",
        "## 2) 聚类期数过少",
        f"- 报告期聚类数（anatime）：{n_clusters_time}；公司聚类数（scode）：{n_clusters_firm}。",
        "- 已同时报告 `anatime` 与 `scode` 聚类Logit结果（`01_full_sample_logit_cluster_compare.csv`）。",
        "- 对测试集做了按报告期聚类bootstrap的 `ΔAUC` 单侧检验（`02_main_split_auc.csv` 的 `delta_auc_boot_p`）。",
        "",
        "## 3) 面板回归不显著",
        "- 将“正式结论”重心迁移为 Tail/Jump 风险预测（Logit + AUC），不再依赖单一 forward-return 的 t 值。",
        "- 若 `Tail5` 的 `ΔAUC` 为正且达到建议阈值（如 >0.02），即可支撑方向正确。",
        "",
        "## 4) 样本外时期偏短",
        "- 已新增 3 组滚动/扩展样本外测试（`03_rolling_oos_auc.csv`）。",
        "- 已新增 leave-one-report-period-out 交叉验证（`04_loo_anatime_auc.csv`），提高有限样本利用率。",
        "",
        "## 事件率（类别不平衡检查）",
        f"- Tail5 事件率：{y_mean['Tail5']:.3f}",
        f"- Tail20 事件率：{y_mean['Tail20']:.3f}",
        f"- JumpRV80 事件率：{y_mean['JumpRV80']:.3f}",
        "",
    ]
    (OUT_DIR / "05_teacher_response.md").write_text("\n".join(response) + "\n", encoding="utf-8")

    summary = {
        "panel": str(OUT_DIR / "panel_tail_jump.parquet"),
        "full_logit_cluster_compare": str(OUT_DIR / "01_full_sample_logit_cluster_compare.csv"),
        "main_split_auc": str(OUT_DIR / "02_main_split_auc.csv"),
        "rolling_oos_auc": str(OUT_DIR / "03_rolling_oos_auc.csv"),
        "loo_anatime_auc": str(OUT_DIR / "04_loo_anatime_auc.csv"),
        "teacher_response": str(OUT_DIR / "05_teacher_response.md"),
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    run()
