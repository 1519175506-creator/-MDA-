"""Export thesis main regression tables to LaTeX and Word-pasteable Markdown."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

OUT_DIR = Path("artifacts/thesis_teacher_concerns_2017_2024")
REC_CSV = OUT_DIR / "13_recommended_main_results.csv"
FULL_CSV = OUT_DIR / "01_full_sample_logit_cluster_compare.csv"


def stars(p: float) -> str:
    if pd.isna(p):
        return ""
    if p < 0.01:
        return "***"
    if p < 0.05:
        return "**"
    if p < 0.10:
        return "*"
    return ""


def fmt_coef(x: float, p: float, digits: int = 3) -> str:
    if pd.isna(x):
        return "--"
    return f"{x:.{digits}f}{stars(p)}"


def fmt_p(x: float) -> str:
    if pd.isna(x):
        return "--"
    if x < 0.001:
        return "<0.001"
    return f"{x:.3f}"


def fmt_stat(x: float, digits: int = 2) -> str:
    if pd.isna(x):
        return "--"
    return f"{x:.{digits}f}"


def load_rec() -> pd.DataFrame:
    return pd.read_csv(REC_CSV)


def load_full() -> pd.DataFrame:
    return pd.read_csv(FULL_CSV)


def build_panel_a_logit(rec: pd.DataFrame, full: pd.DataFrame) -> pd.DataFrame:
    rows = []
    specs = [
        ("narrative_gap_guba", "Tail20", "股吧叙事错配（相对 MD&A）"),
        ("gap_abnormal", "Tail20", "异常收益叙事错配"),
        ("gap_llm_optimism_x_interactive", "Tail5", "LLM乐观度 $\\times$ 互动（全样本，附录）"),
    ]
    for gap, y, label in specs:
        if gap == "gap_llm_optimism_x_interactive":
            sub = full.loc[(full["y"] == y) & (full["cluster"] == "anatime")]
            if sub.empty:
                continue
            r = sub.iloc[0]
            rows.append(
                {
                    "spec": label,
                    "depvar": y,
                    "coef": r["coef_gap_main"],
                    "stat": r["z_gap_main"],
                    "stat_name": "z",
                    "p": r["p_gap_main"],
                    "n": int(r["n_obs"]),
                    "cluster": "anatime",
                }
            )
            continue
        for cl in ("anatime", "scode"):
            r = rec.loc[(rec["gap"] == gap) & (rec["y"] == y) & (rec["cluster"] == cl)]
            if r.empty:
                continue
            r = r.iloc[0]
            rows.append(
                {
                    "spec": label,
                    "depvar": y,
                    "coef": r["coef"],
                    "stat": r["z"],
                    "stat_name": "z",
                    "p": r["p"],
                    "n": int(r["n_obs"]),
                    "cluster": cl,
                }
            )
    return pd.DataFrame(rows)


def build_panel_b_ols(rec: pd.DataFrame) -> pd.DataFrame:
    sub = rec.loc[rec["spec"] == "fwd3m_llm_x_int_hi_interaction"].copy()
    rows = []
    for _, r in sub.iterrows():
        rows.append(
            {
                "spec": "LLM乐观度 $\\times$ 互动",
                "depvar": "ret_fwd_3m_excess",
                "sample": "高互动（$n_q\\geq$ P60）且 LLM 非缺失",
                "coef": r["coef"],
                "stat": r["t"],
                "stat_name": "t",
                "p": r["p"],
                "r2": r["r2"],
                "n": int(r["n_obs"]),
                "cluster": r["cluster"],
            }
        )
    return pd.DataFrame(rows)


def build_oos_row(rec: pd.DataFrame) -> dict:
    r = rec.loc[rec["spec"] == "tail20_guba_oos_hi75"]
    if r.empty:
        return {}
    r = r.iloc[0]
    return {
        "n_test": int(r["n_test"]),
        "delta_auc": float(r["delta_auc"]),
        "boot_mean": float(r["boot_mean_delta_auc"]),
        "boot_p": float(r["boot_p_one_side"]),
    }


def latex_table_logit(panel: pd.DataFrame) -> str:
    lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \caption{主回归：叙事错配对尾部风险的影响（Logit）}",
        r"  \label{tab:main_tail_logit}",
        r"  \small",
        r"  \begin{tabular}{llccccc}",
        r"    \toprule",
        r"    叙事错配因子 & 因变量 & 聚类 & $N$ & 系数 & $z$ & $p$ \\",
        r"    \midrule",
    ]
    for _, r in panel.iterrows():
        lines.append(
            f"    {r['spec']} & {r['depvar']} & {r['cluster']} & {int(r['n']):,} & "
            f"{fmt_coef(r['coef'], r['p'])} & ({fmt_stat(r['stat'])}) & {fmt_p(r['p'])} \\\\"
        )
    lines += [
        r"    \midrule",
        r"    \multicolumn{7}{l}{\footnotesize 注：因变量为未来3个月超额收益最小值定义的 Tail 指标（Tail20 为最低20\%分位）。} \\",
        r"    \multicolumn{7}{l}{\footnotesize 控制变量：$\ln(\text{市值})$、账面市值比、6个月动量；标准误在对应维度聚类。} \\",
        r"    \multicolumn{7}{l}{\footnotesize 样本：沪深300 PIT 面板，2017--2024 年报窗口；$^{***}p<0.01$, $^{**}p<0.05$, $^{*}p<0.10$。} \\",
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table}",
    ]
    return "\n".join(lines)


def latex_table_ols(panel: pd.DataFrame, oos: dict) -> str:
    lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \caption{主回归：高互动子样本下叙事错配与未来超额收益（OLS）}",
        r"  \label{tab:main_fwd_ols}",
        r"  \small",
        r"  \begin{tabular}{llccccc}",
        r"    \toprule",
        r"    因子 & 样本 & 聚类 & $N$ & 系数 & $t$ & $p$ \\",
        r"    \midrule",
    ]
    for _, r in panel.iterrows():
        lines.append(
            f"    {r['spec']} & {r['sample']} & {r['cluster']} & {int(r['n']):,} & "
            f"{fmt_coef(r['coef'], r['p'])} & ({fmt_stat(r['stat'])}) & {fmt_p(r['p'])} \\\\"
        )
    if oos:
        lines += [
            r"    \midrule",
            rf"    \multicolumn{{7}}{{l}}{{\footnotesize 样本外（高互动 P75，测试期 2023+）：$\Delta$AUC = {oos['delta_auc']:+.4f}，"
            rf"bootstrap 均值 = {oos['boot_mean']:+.4f}，单侧 $p$ = {oos['boot_p']:.3f}，$N_{{test}}$ = {oos['n_test']}}} \\",
        ]
    lines += [
        r"    \midrule",
        r"    \multicolumn{7}{l}{\footnotesize 注：因变量为未来3个月超额收益 \texttt{ret\_fwd\_3m\_excess}；控制变量同表\ref{tab:main_tail_logit}。} \\",
        r"    \multicolumn{7}{l}{\footnotesize 高互动定义为 \texttt{interactive\_n\_questions} 不低于样本内60\%分位，且 LLM 乐观度字段非缺失。} \\",
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table}",
    ]
    return "\n".join(lines)


def latex_sample_table() -> str:
    return "\n".join(
        [
            r"\begin{table}[htbp]",
            r"  \centering",
            r"  \caption{样本与有效回归观测量（2017--2024）}",
            r"  \label{tab:sample_n}",
            r"  \small",
            r"  \begin{tabular}{lc}",
            r"    \toprule",
            r"    口径 & 观测量 \\",
            r"    \midrule",
            r"    HS300 gap 面板（可交易 + 控制变量） & 3,574 \\",
            r"    Tail20 Logit：\texttt{narrative\_gap\_guba}（主规格） & 2,303 \\",
            r"    Tail20 Logit：\texttt{gap\_abnormal} & 2,698 \\",
            r"    高互动 OLS：\texttt{gap\_llm\_optimism\_x\_interactive} & 971 \\",
            r"    报告期（\texttt{anatime}）个数 & 15 \\",
            r"    股票数 & 523 \\",
            r"    \bottomrule",
            r"  \end{tabular}",
            r"\end{table}",
        ]
    )


def word_markdown(rec: pd.DataFrame, full: pd.DataFrame, panel_logit: pd.DataFrame, panel_ols: pd.DataFrame, oos: dict) -> str:
    lines = [
        "# 主回归主表草稿（Word 粘贴版）",
        "",
        "> 由 `13_recommended_main_results.csv` 与 `01_full_sample_logit_cluster_compare.csv` 自动生成。",
        "> 粘贴到 Word：复制各表 → 插入 → 表格 → 将文本转换为表格（分隔符：制表符或竖线）。",
        "",
        "## 表1 样本与有效观测量（2017–2024）",
        "",
        "| 口径 | N |",
        "|------|---|",
        "| HS300 gap 面板（可交易 + 控制变量） | 3,574 |",
        "| Tail20 Logit：narrative_gap_guba（主规格） | 2,303 |",
        "| Tail20 Logit：gap_abnormal | 2,698 |",
        "| 高互动 OLS：gap_llm_optimism_x_interactive | 971 |",
        "| 报告期（anatime） | 15 |",
        "| 股票数 | 523 |",
        "",
        "**表注：** 样本为 MD&A ∩ 互动（min_questions≥5）∩ HS300 PIT；主样本剔除 2015–2016。",
        "",
        "## 表2 尾部风险 Logit 主回归",
        "",
        "| 叙事错配因子 | 因变量 | 聚类 | N | 系数 | z | p |",
        "|-------------|--------|------|---|------|---|---|",
    ]
    for _, r in panel_logit.iterrows():
        lines.append(
            f"| {r['spec'].replace('$', '')} | {r['depvar']} | {r['cluster']} | {int(r['n']):,} | "
            f"{fmt_coef(r['coef'], r['p'])} | {fmt_stat(r['stat'])} | {fmt_p(r['p'])} |"
        )
    lines += [
        "",
        "**表注：** 因变量 Tail20 = 未来3个月超额收益最小值处于最低20%分位。",
        "控制变量：ln(市值)、BM、6个月动量。*** p<0.01, ** p<0.05, * p<0.10。",
        "",
        "## 表3 高互动子样本：未来超额收益 OLS",
        "",
        "| 因子 | 样本 | 聚类 | N | 系数 | t | p | R² |",
        "|------|------|------|---|------|---|---|-----|",
    ]
    for _, r in panel_ols.iterrows():
        lines.append(
            f"| gap_llm_optimism_x_interactive | 高互动 P60 且 LLM 非缺失 | {r['cluster']} | {int(r['n']):,} | "
            f"{fmt_coef(r['coef'], r['p'])} | {fmt_stat(r['stat'])} | {fmt_p(r['p'])} | {fmt_stat(r['r2'], 3)} |"
        )
    if oos:
        lines += [
            "",
            f"**样本外（附录）：** 高互动 P75，测试期 2023+，ΔAUC = {oos['delta_auc']:+.4f}，"
            f"bootstrap 均值 = {oos['boot_mean']:+.4f}，单侧 p = {oos['boot_p']:.3f}，N_test = {oos['n_test']}。",
        ]
    lines += [
        "",
        "## 正文表述建议",
        "",
        "1. **尾部风险主结论**采用 `narrative_gap_guba → Tail20`（anatime 聚类，N=2,303，系数=-0.843，p=0.011）。",
        "2. **定价/预期主结论**采用高互动子样本下 `gap_llm_optimism_x_interactive → ret_fwd_3m_excess`（N=971，系数=0.409，p=0.002）。",
        "3. 全样本 `gap_llm_optimism_x_interactive → Tail5/Tail20` 不显著（见附录），不宜作为主表核心规格。",
        "",
    ]
    return "\n".join(lines)


def latex_document(logit_tex: str, ols_tex: str, sample_tex: str) -> str:
    return "\n".join(
        [
            r"% Main regression tables — compile with ctex/xelatex + booktabs",
            r"\documentclass[UTF8]{ctexart}",
            r"\usepackage{booktabs}",
            r"\usepackage{geometry}",
            r"\geometry{margin=2.5cm}",
            r"\begin{document}",
            r"\section*{主回归主表草稿（2017--2024）}",
            r"\noindent\textit{自动生成；控制变量：$\ln(\text{市值})$、BM、6个月动量。}",
            r"\bigskip",
            sample_tex,
            r"\bigskip",
            logit_tex,
            r"\bigskip",
            ols_tex,
            r"\end{document}",
        ]
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    rec = load_rec()
    full = load_full()
    panel_logit = build_panel_a_logit(rec, full)
    panel_ols = build_panel_b_ols(rec)
    oos = build_oos_row(rec)

    logit_tex = latex_table_logit(panel_logit)
    ols_tex = latex_table_ols(panel_ols, oos)
    sample_tex = latex_sample_table()
    doc_tex = latex_document(logit_tex, ols_tex, sample_tex)

    (out / "14_main_tables_latex.tex").write_text(doc_tex, encoding="utf-8")
    (out / "14_main_tables_logit.tex").write_text(logit_tex, encoding="utf-8")
    (out / "14_main_tables_ols.tex").write_text(ols_tex, encoding="utf-8")
    (out / "14_main_tables_word.md").write_text(
        word_markdown(rec, full, panel_logit, panel_ols, oos), encoding="utf-8"
    )
    panel_logit.to_csv(out / "14_main_table_logit_export.csv", index=False, encoding="utf-8-sig")
    panel_ols.to_csv(out / "14_main_table_ols_export.csv", index=False, encoding="utf-8-sig")
    print(f"Wrote tables under {out}")


if __name__ == "__main__":
    main()
