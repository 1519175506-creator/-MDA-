# 模块说明（对应开题报告 §7.3）

各阶段的 **CLI / 脚本**、**核心包代码**、**主要输入/输出** 如下。运行前请在仓库根目录激活 venv。

---

## 1. 数据准备

| 项 | 内容 |
|----|------|
| **命令** | `ifactor prepare` |
| **阶段脚本** | `stages/01_data_prepare.sh` |
| **包代码** | `interactive_factor/cli.py` → `cmd_prepare`；`interactive_factor/data_io.py` |
| **输入** | `RawData/2010-2025深交所互动数据/` 等 xlsx |
| **输出** | `artifacts/data_stats.json` |
| **作用** | 统计清洗后问答行数，摸底数据规模 |

---

## 2. FinBERT 标注 / 训练 / 推理

| 项 | 内容 |
|----|------|
| **命令** | `ifactor label` → `ifactor train` → `ifactor infer` |
| **SSE 推理** | `ifactor infer --source sse --exchange-scope hs300_sh --resume` |
| **阶段脚本** | `stages/02_finbert_train_infer.sh` |
| **包代码** | `labeling.py`, `train_lora.py`, `infer.py`, `predictions_merge.py` |
| **输入** | 互动 xlsx / `RawData/上交所互动数据/SH.*.csv` |
| **输出** | `artifacts/labels.jsonl`, `artifacts/model_lora_v2/`, `artifacts/full_predictions.parquet`, `artifacts/sse_predictions_hs300.parquet`, `artifacts/merged_predictions.parquet` |
| **作用** | 四分类 FinBERT（基本面/投机/风险/无效）→ 通道叙事概率 |

**爬虫（增量，非必须）**

- 股吧：`scripts/crawl_guba_missing_hs300.py`
- 上交所：`scripts/crawl_sse_e互动.py --mode merge`

---

## 3. 报告期面板

| 项 | 内容 |
|----|------|
| **命令** | `ifactor` 子命令见下表 |
| **阶段脚本** | `stages/03_period_panels.sh` |

| 子命令 | 包模块 | 输出 parquet |
|--------|--------|--------------|
| （构建 MD&A 面板，pipeline 前置） | `narrative/mda_io.py` | `artifacts/mda_period.parquet` |
| `interactive_period` 逻辑在 narrative-build 内 | `narrative/interactive_period.py` | `artifacts/interactive_period.parquet` |
| `guba-build --scope hs300` | `narrative/guba_period.py` | `artifacts/guba_period_hs300.parquet` |
| `ann-build-period` | `narrative/ann_period.py` | `artifacts/ann_period_*.parquet` |

**作用**：在 `[anatime−90, anatime]` 窗口内聚合各通道叙事指标。

---

## 4. 错配合并

| 项 | 内容 |
|----|------|
| **命令** | `ifactor narrative-build` → `ifactor narrative-merge-guba` |
| **阶段脚本** | `stages/04_narrative_merge.sh` |
| **包代码** | `narrative/gap_panel.py`, `narrative/align.py` |
| **输入** | `mda_period`, `interactive_period`, `guba_period` |
| **输出** | `artifacts/narrative_gap_panel.parquet`, `artifacts/narrative_gap_hs300.parquet` |
| **作用** | 构造 `narrative_gap_guba`, `gap_abnormal`, `gap_llm_optimism_x_interactive` 等 |

---

## 5. Tail 标签 + 主回归

| 项 | 内容 |
|----|------|
| **脚本** | `scripts/run_tail_jump_main_regression.py` |
| **阶段脚本** | `stages/05_tail_regression.sh` |
| **包代码** | `market/returns.py`, `market/trade_filters.py`, `market/backtest_regression.py` |
| **输入** | `narrative_gap_hs300.parquet`, `RawData/market/daily_hfq_hs300.parquet`, `daily_basic_hs300.parquet` |
| **输出** | `artifacts/thesis_teacher_concerns_*/` 下 Logit 表、Tail 面板 |
| **作用** | 构造 Tail5/Tail20/JumpRV80；Logit 主回归；控制变量 `ln_mcap`, `bm`, `mom_6m` |

---

## 6. 推荐主规格导出

| 项 | 内容 |
|----|------|
| **脚本** | `scripts/run_recommended_main_specs.py` |
| **阶段脚本** | `stages/06_main_specs_export.sh` |
| **输出** | `13_recommended_main_results.csv`, `14_main_tables_word.md` 等 |
| **作用** | 汇总 H1 / H1′ / H3 系数与样本外 AUC |

---

## 7. 样本覆盖诊断

| 项 | 内容 |
|----|------|
| **脚本** | `scripts/report_sample_coverage.py` |
| **阶段脚本** | `stages/07_sample_coverage.sh` |
| **输出** | `artifacts/diagnostics/sample_coverage_2017_2024.md` |
| **作用** | 分年覆盖率、样本漏斗（4,583 → 3,789 → 2,509） |

---

## 8. 行情延展 / 2025 扩样

| 项 | 内容 |
|----|------|
| **脚本** | `scripts/extend_market_to_2025.py`, `scripts/run_update_2025_aux_data.sh`, `scripts/watch_2025_aux_pipeline.sh` |
| **阶段脚本** | `stages/08_market_extend.sh` |
| **包代码** | `market/tushare_download.py` |
| **作用** | 延展 `daily_hfq`, `daily_basic` 等至 2026-05；股吧/SSE crawl；自动 guba-build + infer |

---

## 9. 公告 LLM（拓展，进行中）

| 项 | 内容 |
|----|------|
| **命令** | `ifactor ann-label-llm` |
| **监控** | `scripts/monitor_ocr_and_run_ann_pipeline.sh` |
| **阶段脚本** | `stages/09_ann_llm_monitor.sh` |
| **包代码** | `narrative/ann_llm_labeling.py`, `ann_period.py` |
| **作用** | OCR 后公告 LLM 标注 → `gap_mda_vs_ann` 四通道拓展 |

---

## 依赖关系简图

```mermaid
flowchart LR
  prepare --> label --> train --> infer
  infer --> merge_pred[merge-predictions]
  merge_pred --> narrative_build[narrative-build]
  guba[guba-build] --> narrative_merge[narrative-merge-guba]
  narrative_build --> narrative_merge
  narrative_merge --> tail_reg[run_tail_jump_main_regression]
  tail_reg --> main_specs[run_recommended_main_specs]
  main_specs --> coverage[report_sample_coverage]
```
