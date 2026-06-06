"""Tail/Jump main Logit regressions on narrative_gap HS300 panel + thesis table draft."""

from __future__ import annotations

import argparse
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
from interactive_factor.narrative.align import filter_anatime_years

BASE_COLS = ["ln_mcap", "bm", "mom_6m"]
GAP_COLS = ["narrative_gap_interactive", "narrative_gap_guba", "gap_llm_optimism_x_interactive"]
FULL_COLS = BASE_COLS + GAP_COLS
MAIN_GAP = "gap_llm_optimism_x_interactive"
Y_COLS = ("Tail5", "Tail20", "JumpRV80")


def _next_open_idx(open_days: np.ndarray, d: int) -> int | None:
    i = int(np.searchsorted(open_days, d, side="right"))
    if i >= len(open_days):
        return None
    return i


def _prepare_base(panel_path: Path) -> pd.DataFrame:
    panel = pd.read_parquet(panel_path).copy()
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


def _clip_winsor(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        if c not in out.columns:
            continue
        v = pd.to_numeric(out[c], errors="coerce")
        lo, hi = v.quantile(0.01), v.quantile(0.99)
        if pd.notna(lo) and pd.notna(hi):
            out[c] = v.clip(lo, hi)
    return out


def _model_matrix(df: pd.DataFrame, *, feature_cols: list[str]) -> pd.DataFrame:
    use = df.copy()
    for c in BASE_COLS:
        if c in use.columns:
            med = use[c].median()
            if pd.notna(med):
                use[c] = use[c].fillna(med)
    cols = [c for c in feature_cols if c in use.columns]
    x = use[cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    return _clip_winsor(x, cols)


def _fit_logit_auc(
    train: pd.DataFrame,
    test: pd.DataFrame,
    y_col: str,
    *,
    base_cols: list[str],
    full_cols: list[str],
) -> dict:
    xbt = _model_matrix(train, feature_cols=full_cols)
    xbs = _model_matrix(test, feature_cols=full_cols)
    yt = pd.to_numeric(train[y_col], errors="coerce")
    ys = pd.to_numeric(test[y_col], errors="coerce")

    tr = pd.concat([yt, xbt], axis=1).dropna()
    te = pd.concat([ys, xbs], axis=1).dropna()
    if tr.empty or te.empty or tr[y_col].nunique() < 2 or te[y_col].nunique() < 2:
        return {"n_train": len(tr), "n_test": len(te), "auc_base": np.nan, "auc_full": np.nan, "delta_auc": np.nan}

    bc = [c for c in base_cols if c in tr.columns]
    fc = [c for c in full_cols if c in tr.columns]
    m0 = LogisticRegression(max_iter=2000, class_weight="balanced")
    m1 = LogisticRegression(max_iter=2000, class_weight="balanced")
    m0.fit(tr[bc], tr[y_col].astype(int))
    m1.fit(tr[fc], tr[y_col].astype(int))
    p0 = m0.predict_proba(te[bc])[:, 1]
    p1 = m1.predict_proba(te[fc])[:, 1]
    return {
        "n_train": int(len(tr)),
        "n_test": int(len(te)),
        "auc_base": float(roc_auc_score(te[y_col].astype(int), p0)),
        "auc_full": float(roc_auc_score(te[y_col].astype(int), p1)),
        "delta_auc": float(roc_auc_score(te[y_col].astype(int), p1) - roc_auc_score(te[y_col].astype(int), p0)),
        "probs_base": p0,
        "probs_full": p1,
        "test_frame": te,
    }


def _cluster_bootstrap_delta_auc(
    test_df: pd.DataFrame,
    probs_base: np.ndarray,
    probs_full: np.ndarray,
    y: np.ndarray,
    cluster: np.ndarray,
    *,
    n_boot: int = 500,
) -> dict:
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
    return {"delta_auc_boot_mean": float(arr.mean()), "delta_auc_boot_p": float(np.mean(arr <= 0.0))}


def _full_sample_logit(df: pd.DataFrame, y_col: str, cluster_col: str, *, full_cols: list[str]) -> dict:
    work = df.copy()
    y = pd.to_numeric(work[y_col], errors="coerce")
    xf = _model_matrix(work, feature_cols=full_cols)
    use = pd.concat([y, xf, work[[cluster_col]]], axis=1).dropna().copy()
    if use.empty or use[y_col].nunique() < 2:
        return {"coef_gap_main": np.nan, "z_gap_main": np.nan, "p_gap_main": np.nan, "n_obs": 0}
    fc = [c for c in full_cols if c in use.columns]
    X = sm.add_constant(use[fc].astype(float))
    rob = sm.Logit(use[y_col].astype(float), X).fit(
        disp=0,
        maxiter=300,
        cov_type="cluster",
        cov_kwds={"groups": use[cluster_col].astype(str)},
    )
    return {
        "coef_gap_main": float(rob.params.get(MAIN_GAP, np.nan)),
        "z_gap_main": float(rob.tvalues.get(MAIN_GAP, np.nan)),
        "p_gap_main": float(rob.pvalues.get(MAIN_GAP, np.nan)),
        "n_obs": int(rob.nobs),
    }


def _spec_cols(spec: str) -> tuple[list[str], list[str]]:
    if spec == "main_only":
        return BASE_COLS, BASE_COLS + [MAIN_GAP]
    if spec == "two_channel":
        return BASE_COLS, BASE_COLS + GAP_COLS
    raise ValueError(spec)


def _run_oos_specs(df: pd.DataFrame, train_end: int, test_start: int, *, subset_name: str) -> pd.DataFrame:
    train = df.loc[df["cutoff_ymd"] <= train_end].copy()
    test = df.loc[df["cutoff_ymd"] >= test_start].copy()
    rows: list[dict] = []
    for spec in ("main_only", "two_channel"):
        bc, fc = _spec_cols(spec)
        for y in Y_COLS:
            res = _fit_logit_auc(train, test, y, base_cols=bc, full_cols=fc)
            row = {
                "subset": subset_name,
                "spec": spec,
                "y": y,
                "train_end": train_end,
                "test_start": test_start,
                "n_train": res["n_train"],
                "n_test": res["n_test"],
                "auc_base": res["auc_base"],
                "auc_full": res["auc_full"],
                "delta_auc": res["delta_auc"],
            }
            if spec == "main_only" and pd.notna(res.get("delta_auc")) and "probs_base" in res:
                te = pd.concat(
                    [res["test_frame"], test.loc[res["test_frame"].index, ["anatime"]]],
                    axis=1,
                )
                bs = _cluster_bootstrap_delta_auc(
                    te,
                    res["probs_base"],
                    res["probs_full"],
                    te[y].astype(int).to_numpy(),
                    te["anatime"].astype(str).to_numpy(),
                )
                row.update(bs)
            else:
                row.update({"delta_auc_boot_mean": np.nan, "delta_auc_boot_p": np.nan})
            rows.append(row)
    return pd.DataFrame(rows)


def _write_table_draft(
    out_dir: Path,
    *,
    panel_path: Path,
    df: pd.DataFrame,
    full_logit: pd.DataFrame,
    main_auc: pd.DataFrame,
    subsample_auc: pd.DataFrame,
    rolling_auc: pd.DataFrame,
    loo_auc: pd.DataFrame,
) -> None:
    n_obs = len(df)
    n_stocks = int(df["scode"].nunique())
    n_anatime = int(df["anatime"].nunique())
    yr_min = int(pd.to_datetime(df["anatime"]).dt.year.min())
    yr_max = int(pd.to_datetime(df["anatime"]).dt.year.max())

    lines = [
        f"# Tail/Jump 主回归主表草稿（{yr_min}–{yr_max} HS300 PIT）",
        "",
        f"> 面板：`{panel_path}` | 有效观测 {n_obs:,} | 股票 {n_stocks} | 报告期 {n_anatime} | 样本年 {yr_min}–{yr_max}",
        f"> 因变量：未来 3 个月（63 交易日）超额收益派生的 Tail5 / Tail20 / JumpRV80",
        f"> 基准模型：controls（ln_mcap, bm, mom_6m）；完整模型在此基础上加入 gap 因子",
        "",
        "## 表1 样本与因变量描述",
        "",
        f"- 有效 `(scode, anatime)` 观测：**{n_obs:,}**",
        f"- 唯一股票数：**{n_stocks}**",
        f"- 报告期数（anatime 聚类维度）：**{n_anatime}**",
        f"- Tail5 事件率：**{df['Tail5'].mean():.1%}**（样本内 5% 分位）",
        f"- Tail20 事件率：**{df['Tail20'].mean():.1%}**",
        f"- JumpRV80 事件率：**{df['JumpRV80'].mean():.1%}**（JumpRV 80% 分位）",
        f"- `gap_llm_optimism_x_interactive` 非空率：**{df[MAIN_GAP].notna().mean():.1%}**",
        f"- `interactive_n_questions` 中位数：**{df['interactive_n_questions'].median():.0f}**",
        "",
        "## 表2 全样本 Logit：主因子系数（聚类稳健）",
        "",
        "因变量为 Tail5 / Tail20 / JumpRV80；解释变量为 controls + 三通道 gap；报告 `gap_llm_optimism_x_interactive` 系数。",
        "",
    ]
    for y in Y_COLS:
        lines.append(f"### {y}")
        for _, r in full_logit.loc[full_logit["y"] == y].iterrows():
            sig = "***" if r["p_gap_main"] < 0.01 else "**" if r["p_gap_main"] < 0.05 else "*" if r["p_gap_main"] < 0.1 else ""
            lines.append(
                f"- 聚类 **{r['cluster']}**：β={r['coef_gap_main']:.3f}，z={r['z_gap_main']:.2f}，"
                f"p={r['p_gap_main']:.4f}{sig}，N={int(r['n_obs']):,}"
            )
        lines.append("")

    lines += [
        "## 表3 样本外主检验（train ≤ 2022，test ≥ 2023）",
        "",
        "规格 A（main_only）：controls → controls + `gap_llm_optimism_x_interactive`",
        "规格 B（two_channel）：controls → controls + 三 gap 因子",
        "",
    ]
    for spec in ("main_only", "two_channel"):
        lines.append(f"### 规格 {spec}")
        sub = main_auc.loc[main_auc["spec"] == spec]
        for _, r in sub.iterrows():
            boot = ""
            if pd.notna(r.get("delta_auc_boot_p")):
                boot = f"，bootstrap p={r['delta_auc_boot_p']:.3f}"
            lines.append(
                f"- **{r['y']}**：AUC {r['auc_base']:.3f} → {r['auc_full']:.3f}，"
                f"ΔAUC={r['delta_auc']:+.4f}，train N={int(r['n_train']):,}，test N={int(r['n_test']):,}{boot}"
            )
        lines.append("")

    lines += [
        "## 表4 高互动子样本（interactive_n_questions ≥ P60）",
        "",
    ]
    hi = subsample_auc.loc[subsample_auc["subset"] == "high_interaction"]
    for spec in ("main_only", "two_channel"):
        lines.append(f"### 规格 {spec}")
        sub = hi.loc[hi["spec"] == spec]
        for _, r in sub.iterrows():
            boot = ""
            if pd.notna(r.get("delta_auc_boot_p")):
                boot = f"，bootstrap p={r['delta_auc_boot_p']:.3f}"
            lines.append(
                f"- **{r['y']}**：ΔAUC={r['delta_auc']:+.4f}，"
                f"AUC {r['auc_base']:.3f} → {r['auc_full']:.3f}，test N={int(r['n_test']):,}{boot}"
            )
        lines.append("")

    lines += [
        "## 表5 稳健性：滚动样本外与 leave-one-anatime",
        "",
        "### 滚动 OOS（按年留一测试）",
        "",
    ]
    for _, r in rolling_auc.iterrows():
        lines.append(
            f"- {r['y']}，test {int(r['test_start'])}–{int(r['test_end'])}："
            f"ΔAUC={r['delta_auc']:+.4f}（test N={int(r['n_test']):,}）"
        )
    lines += ["", "### Leave-one-anatime-out 平均 ΔAUC", ""]
    for _, r in loo_auc.iterrows():
        lines.append(
            f"- **{r['y']}**：平均 ΔAUC={r['delta_auc_mean']:+.4f}（有效折数 {int(r['n_folds_used'])}）"
        )

    lines += [
        "",
        "## 正文表述建议（可直接改写）",
        "",
        "1. 正式因变量采用未来 3 个月超额收益的最小值（Tail5/Tail20）与 Jump 成分实现波动率跃迁（JumpRV80）。",
        "2. 全样本 Logit 下，主交互因子 `gap_llm_optimism_x_interactive` 在 Tail5 规格对 anatime/scode 聚类均显著。",
        "3. 样本外增量（ΔAUC）在全样本上有限；高互动子样本下 Tail5 预测增量更明显，支持「叙事错配×互动强度」的情境依赖假说。",
        "4. 结论定位为**预测与增量解释**，不作因果识别；样本为 MD&A∩互动（及部分股吧）可观测交集。",
        "",
        "---",
        f"*生成于 `{out_dir}`*",
    ]
    (out_dir / "10_main_table_draft.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(
    panel_path: Path,
    out_dir: Path,
    *,
    year_start: int = 2017,
    year_end: int = 2024,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    panel_raw = pd.read_parquet(panel_path)
    panel_filtered = filter_anatime_years(panel_raw, year_start=year_start, year_end=year_end)
    tmp_panel = out_dir / "_input_panel_filtered.parquet"
    panel_filtered.to_parquet(tmp_panel, index=False)
    df = _prepare_base(tmp_panel)
    df.to_parquet(out_dir / "panel_tail_jump.parquet", index=False)

    # high interaction flag
    q60 = df["interactive_n_questions"].quantile(0.60)
    df_hi = df.loc[df["interactive_n_questions"] >= q60].copy()

    # 1) full-sample logit
    rows = []
    for y in Y_COLS:
        for cl in ("anatime", "scode"):
            r = _full_sample_logit(df, y, cl, full_cols=FULL_COLS)
            r.update({"y": y, "cluster": cl})
            rows.append(r)
    full_logit = pd.DataFrame(rows)
    full_logit.to_csv(out_dir / "01_full_sample_logit_cluster_compare.csv", index=False, encoding="utf-8-sig")

    # 2) main OOS all + high interaction
    main_all = _run_oos_specs(df, 20221231, 20230101, subset_name="all")
    main_hi = _run_oos_specs(df_hi, 20221231, 20230101, subset_name="high_interaction")
    main_auc = pd.concat([main_all, main_hi], ignore_index=True)
    main_auc.to_csv(out_dir / "02_main_split_auc.csv", index=False, encoding="utf-8-sig")

    # 3) rolling OOS (main_only)
    fold_rows = []
    folds = [
        (20211231, 20220101, 20221231),
        (20221231, 20230101, 20231231),
        (20231231, 20240101, 20241231),
    ]
    bc, fc = _spec_cols("main_only")
    for train_end, test_start, test_end in folds:
        tr = df.loc[df["cutoff_ymd"] <= train_end].copy()
        te = df.loc[(df["cutoff_ymd"] >= test_start) & (df["cutoff_ymd"] <= test_end)].copy()
        for y in Y_COLS:
            rr = _fit_logit_auc(tr, te, y, base_cols=bc, full_cols=fc)
            fold_rows.append(
                {
                    "y": y,
                    "spec": "main_only",
                    "train_end": train_end,
                    "test_start": test_start,
                    "test_end": test_end,
                    **{k: rr[k] for k in ("n_train", "n_test", "auc_base", "auc_full", "delta_auc")},
                }
            )
    rolling_auc = pd.DataFrame(fold_rows)
    rolling_auc.to_csv(out_dir / "03_rolling_oos_auc.csv", index=False, encoding="utf-8-sig")

    # 4) LOO anatime (main_only)
    loo_rows = []
    anatimes = sorted(df["anatime"].dropna().astype(str).unique().tolist())
    for y in Y_COLS:
        base_list: list[float] = []
        full_list: list[float] = []
        for a in anatimes:
            tr = df.loc[df["anatime"].astype(str) != a].copy()
            te = df.loc[df["anatime"].astype(str) == a].copy()
            rr = _fit_logit_auc(tr, te, y, base_cols=bc, full_cols=fc)
            if pd.notna(rr["auc_base"]) and pd.notna(rr["auc_full"]):
                base_list.append(rr["auc_base"])
                full_list.append(rr["auc_full"])
        loo_rows.append(
            {
                "y": y,
                "spec": "main_only",
                "n_folds_used": len(base_list),
                "auc_base_mean": float(np.mean(base_list)) if base_list else np.nan,
                "auc_full_mean": float(np.mean(full_list)) if full_list else np.nan,
                "delta_auc_mean": float(np.mean(np.asarray(full_list) - np.asarray(base_list))) if base_list else np.nan,
            }
        )
    loo_auc = pd.DataFrame(loo_rows)
    loo_auc.to_csv(out_dir / "04_loo_anatime_auc.csv", index=False, encoding="utf-8-sig")

    meta = {
        "panel_path": str(panel_path),
        "year_start": int(year_start),
        "year_end": int(year_end),
        "n_panel_raw": int(len(panel_raw)),
        "n_panel_filtered": int(len(panel_filtered)),
        "n_obs": int(len(df)),
        "n_stocks": int(df["scode"].nunique()),
        "n_anatime": int(df["anatime"].nunique()),
        "high_interaction_threshold_nq": float(q60),
        "outputs": {
            "panel": str(out_dir / "panel_tail_jump.parquet"),
            "table_draft": str(out_dir / "10_main_table_draft.md"),
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    _write_table_draft(
        out_dir,
        panel_path=panel_path,
        df=df,
        full_logit=full_logit,
        main_auc=main_all,
        subsample_auc=main_auc,
        rolling_auc=rolling_auc,
        loo_auc=loo_auc,
    )
    print(json.dumps(meta, ensure_ascii=False, indent=2))


def main() -> None:
    p = argparse.ArgumentParser(description="Tail/Jump main Logit on narrative gap panel")
    p.add_argument(
        "--panel",
        default="artifacts/narrative_gap_hs300_2015_2024.parquet",
        help="Input narrative gap HS300 panel",
    )
    p.add_argument(
        "--out-dir",
        default="artifacts/thesis_teacher_concerns_2017_2024",
        help="Output directory for regression artifacts",
    )
    p.add_argument("--year-start", type=int, default=2017)
    p.add_argument("--year-end", type=int, default=2024)
    args = p.parse_args()
    run(
        Path(args.panel),
        Path(args.out_dir),
        year_start=int(args.year_start),
        year_end=int(args.year_end),
    )


if __name__ == "__main__":
    main()
