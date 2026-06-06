# Thesis Pipeline · 叙事错配 × Tail 风险实证流水线

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](requirements.txt)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

本目录是毕业论文 **「叙事错配与股票尾部风险预测」** 实证工程的 **GitHub 展示入口**：把开题报告 §7.3 提到的模块整理为可读的流水线说明与分阶段运行脚本。

> **完整代码库**为上级目录 `interactive_factor/`（Python 包 + `scripts/`）。上传 GitHub 时建议推送 **整个仓库**，本目录作为 README 导航页。

---

## 研究问题与主规格

| 轨道 | 规格 | 当前初检 |
|------|------|----------|
| **尾部主轨 H1** | `narrative_gap_guba → Tail20`（Logit，`anatime` 聚类） | N=2,509，p≈0.044 |
| **稳健 A′** | `gap_abnormal → Tail20` | N=2,908，p≈0.068 |
| **定价补充 H3** | `gap_llm_optimism_x_interactive → ret_fwd_3m_excess`（高互动 OLS） | N=1,047，p≈0.006 |

样本：HS300 **点时点（PIT）**，主检验期 **2017–2024**。

---

## 流水线总览

```text
RawData (MD&A / 互动 / 股吧 / 公告 / 行情)
        │
        ▼
┌───────────────────┐
│ 1. 数据准备        │  ifactor prepare
└─────────┬─────────┘
          ▼
┌───────────────────┐
│ 2. FinBERT 抽取    │  label → train → infer (SZSE + SSE)
└─────────┬─────────┘
          ▼
┌───────────────────┐
│ 3. 报告期面板      │  interactive_period / guba-build / ann-build-period
└─────────┬─────────┘
          ▼
┌───────────────────┐
│ 4. 错配合并        │  narrative-build → narrative-merge-guba
└─────────┬─────────┘
          ▼
┌───────────────────┐
│ 5. Tail 标签+回归  │  run_tail_jump_main_regression.py
└─────────┬─────────┘
          ▼
┌───────────────────┐
│ 6. 主表导出 / QC   │  run_recommended_main_specs.py / report_sample_coverage.py
└───────────────────┘

拓展（可选）：extend_market_to_2025.py · 公告 ann-label-llm · 2025 扩样脚本
```

详细模块说明见 [docs/MODULES.md](docs/MODULES.md)。

---

## 快速开始

### 1. 克隆与环境

```bash
git clone <your-repo-url> interactive_factor
cd interactive_factor
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
pip install -r requirements.txt   # 另需 torch，见根目录 README
cp .env.example .env                # DEEPSEEK_API_KEY, TUSHARE_TOKEN
```

### 2. 数据路径

默认读取同级目录 `../RawData/`（可在 `.env` 中覆盖）。需要：

- 深交所互动 xlsx、上交所 e互动 CSV
- MD&A、股吧 CSV
- TuShare 行情 parquet（`RawData/market/`）

### 3. 分阶段运行

在 **仓库根目录** 执行（`thesis_pipeline/stages/` 内脚本会自动 `cd` 到根目录）：

```bash
# 全流程示意（需已具备 RawData；FinBERT 训练耗时较长）
bash thesis_pipeline/stages/01_data_prepare.sh
bash thesis_pipeline/stages/02_finbert_train_infer.sh    # 可选 infer 子集试跑
bash thesis_pipeline/stages/03_period_panels.sh
bash thesis_pipeline/stages/04_narrative_merge.sh
bash thesis_pipeline/stages/05_tail_regression.sh
bash thesis_pipeline/stages/06_main_specs_export.sh
bash thesis_pipeline/stages/07_sample_coverage.sh
```

单步说明与输入/输出见 [docs/MODULES.md](docs/MODULES.md)。

---

## 目录结构

```text
thesis_pipeline/
├── README.md                 ← 本文件（GitHub 首页）
├── docs/
│   └── MODULES.md            ← 与开题 §7.3 一一对应的模块表
├── stages/                   ← 分阶段 shell 入口（调用上级 scripts/ 与 ifactor）
│   ├── 01_data_prepare.sh
│   ├── 02_finbert_train_infer.sh
│   ├── …
│   └── 09_ann_llm_monitor.sh
└── scripts/                  ← 开题主回归等脚本的符号链接/副本（见下）
```

`scripts/` 下为论文主线的 **入口脚本**，源码维护在仓库根目录 `scripts/`：

| 本目录 | 仓库根目录 |
|--------|------------|
| `scripts/run_tail_jump_main_regression.py` | `../scripts/run_tail_jump_main_regression.py` |
| `scripts/run_recommended_main_specs.py` | `../scripts/run_recommended_main_specs.py` |
| `scripts/report_sample_coverage.py` | `../scripts/report_sample_coverage.py` |
| `scripts/extend_market_to_2025.py` | `../scripts/extend_market_to_2025.py` |

---

## 核心 Python 包（`interactive_factor/`）

| 子包 | 职责 |
|------|------|
| `interactive_factor/cli.py` | `ifactor` 命令行入口 |
| `interactive_factor/infer.py` | FinBERT 全量推理 |
| `interactive_factor/narrative/` | 报告期面板、gap 合并、LLM 标注 |
| `interactive_factor/market/` | 行情、Tail 控制变量、回测回归 |
| `interactive_factor/crawl/` | 股吧 / SSE 爬虫 |

---

## 上传 GitHub 建议

1. 在 GitHub 新建仓库，推送 **整个 `interactive_factor` 项目**（勿只推 `thesis_pipeline/`，否则包无法安装）。
2. 将仓库 **About** 描述设为：`Narrative mismatch × tail risk — HS300 PIT empirical pipeline`。
3. 在 GitHub 仓库 Settings 中把默认 README 路径保持为根目录；可在根 `README.md` 顶部加一句：
   > 📂 **论文流水线导航**：见 [thesis_pipeline/README.md](thesis_pipeline/README.md)
4. **不要**提交：`.env`、`RawData/`、`artifacts/` 大文件、LoRA 权重（用 `.gitignore` 排除）。

根目录 `.gitignore` 建议至少包含：

```gitignore
.env
.venv/
artifacts/
**/__pycache__/
*.parquet
RawData/
```

---

## 引用与许可

若使用本代码，请注明论文题目与作者。代码以 MIT 许可发布（见 [LICENSE](LICENSE)）。

---

## 相关文档

- 开题报告正式版：`选题/开题材料/开题报告_正式版.md` §7.3
- 主回归结果表：`artifacts/thesis_teacher_concerns_2017_2024/14_main_tables_word.md`
- 技术文档：`docs/interactive_factor_mainline_tech_doc.md`（若存在）
