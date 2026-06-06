# 论文实证流水线导航 → thesis_pipeline/README.md

📂 **Thesis pipeline (GitHub showcase)**: [thesis_pipeline/README.md](thesis_pipeline/README.md)

---

# 深交所互动易文本因子流水线

毕业论文代码仓库，位于 `~/Documents/毕业论文/interactive_factor`。原始数据在同级目录 `~/Documents/毕业论文/RawData/`（MD&A、股吧、互动平台、TuShare 市场数据等）。

本目录实现计划中的端到端流程：**清洗 Excel → 随机抽样 → DeepSeek 弱标注（可断点）→ LoRA 微调中文 FinBERT2 骨干 → 全量推理 → 股票×月因子面板**。

## 环境

```bash
cd ~/Documents/毕业论文/interactive_factor
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
cp .env.example .env   # 填入 DEEPSEEK_API_KEY、TUSHARE_TOKEN
ifactor guba-build --scope hs300 --out artifacts/guba_period_hs300.parquet
```

`torch` 需与本机 Python 版本匹配；若安装失败请参考 [PyTorch 官网](https://pytorch.org/get-started/locally/) 选择对应 wheel（Apple Silicon 请选 **macOS / MPS** 版本）。

**Apple Silicon（M1/M2/M3/M4）**：`train` 与 `infer` 会自动使用 **MPS**（Metal）加速（无需 CUDA）。统一逻辑见 `interactive_factor/devices.py` 的 `pick_torch_device()`（优先级：CUDA → MPS → CPU）。若遇个别算子 MPS 不支持，可暂时 `export PYTORCH_ENABLE_MPS_FALLBACK=1` 再试。

## 命令一览（`ifactor` 或 `python -m interactive_factor.cli`）


| 子命令                 | 作用                                                                                                      |
| ------------------- | ------------------------------------------------------------------------------------------------------- |
| `prepare`           | 统计各 xlsx 清洗后行数，写入 `artifacts/data_stats.json`；可加 `--max-files`、`--smallest-first` 先试小文件                 |
| `sample`            | 默认 **按年份子目录**（如 `2024/…`）各取约 `--per-year-rows` 条（默认 170），取满即停；`--strategy full_reservoir` 为全库均匀水库抽样（很慢） |
| `label`             | 调用 DeepSeek Chat Completions，**追加**写入 `artifacts/labels.jsonl`（已存在 `sample_id` 则跳过）                     |
| `train`             | 读取 `labels.jsonl`，LoRA 微调 `valuesimplex-ai-lab/FinBERT2-base`，保存到 `artifacts/model_lora/`               |
| `infer`             | 对全部清洗后提问批量推理，写出 `artifacts/full_predictions.parquet`                                                    |
| `labels-to-csv`     | 将 `artifacts/labels.jsonl` 转为 `data/labeled_1000.csv`（Excel 抽检）                                         |
| `export-validation` | 从标注表随机抽 `N` 条 → `data/validation_100.csv`，含空列 `human_label` / `notes`                                   |
| `score-validation`  | 填完人工列后计算准确率；默认 ≥80% 为通过（进程退出码 0，否则 1）                                                                   |


## 阶段三：DeepSeek 标注人工抽检（推荐在 `train` 之前）

流程与判定见 [data/README_validation.md](data/README_validation.md)。**通过 ≥80% 弱标注准确率后**再依赖 `train` / `infer` 更稳妥；若未通过，应改 `labeling.py` 提示词并重跑 `label`（必要时重训）。

- 数据目录：`--data-dir`（默认 `RawData/2010-2025深交所互动数据`）。
- **抽样**：默认 `per_year`：每个日历年文件夹读够配额即不再扫该年剩余行（快，**非**全库均匀）。要全库均匀用 `ifactor sample --strategy full_reservoir --n 1000`（会扫完全部 Excel）。`--per-year-rows 0 --n 1000` 表示把 1000 条尽量均匀分到各年。
- `infer` 支持 `--max-files` 做子集试跑；`--smallest-first` 先处理体积最小的 xlsx（与 `--max-files 1` 联用可快速冒烟）。

## 标签与列说明

- **四类标签**（训练用中文名；`pred_id` 与 `prob_*` 顺序为）：`0=基本面`，`1=投机`，`2=风险`，`3=无效`。
- `**labels.jsonl`**：DeepSeek 按提示输出数字 `label_code`（`0` 无效 / `1` 基本面 / `2` 投机 / `3` 风险），脚本已映射为中文 `label` 供微调；另含 `reasoning`（模型简要推理）、`confidence`（可为空）。
- `**full_predictions.parquet`**：`pred_id`, `pred_label`, `prob_0`…`prob_3`（与上表 id 对应）。
- `**monthly_factor_panel.parquet`**：
  - `factor_a_hard_share_basic`：当月预测为「基本面」的条数 / 总条数。
  - `factor_a_hard_share_basic_ex_invalid`：基本面条数 /（总条数 − 预测为无效条数）。
  - `factor_b_mean_prob_basic`：当月 `P(基本面)` 均值。
  - `factor_c_basic_minus_spec_soft`：`mean P(基本面) − mean P(投机)`。
  - **剔除**：硬标签**全为「无效」的股票–月（此时 `ex_invalid` 无定义）在写面板前整行删除**，不进入该 parquet。

当月无提问的股票不会出现在面板中（缺失需在回测端与 `FFillMissType` 等约定对齐）。

## 人工抽检（QC）

1. **标注噪声**：从 `labels.jsonl` 随机抽 50～100 条，对照 `qsubj` 与 `label`，粗估错误率；对边界类（投机 vs 基本面）单独看比例。
2. **模型校准**：训练结束后查看 `artifacts/model_lora/training_meta.json` 中验证集 `eval_f1_macro`；混淆矩阵可在 Notebook 中自行对验证集再算一遍。
3. **因子异常值**：对 `monthly_factor_panel.parquet` 按 `n_questions` 分层，检查小样本股票的因子尖峰。

## 配置

环境变量见 [.env.example](.env.example)。DeepSeek 模型名以官方文档为准（默认 `deepseek-v4-flash`）。

**Hugging Face 训练/推理时 SSL、`ConnectError`、后台 `Thread-auto_conversion` 报错**：多为访问 `huggingface.co` 不稳定（VPN、代理、防火墙）。

- `**ifactor infer`**：整段加载期间会设置 `HF_HUB_OFFLINE=1`，并**同步改写** `huggingface_hub.constants.HF_HUB_OFFLINE`（仅改内存，不写配置文件）。否则 PEFT 在 import 时读到的常量为 `False`，仍会走 `file_exists()` → `httpx`，在弱网下触发 SSL。另对 `PeftModel.from_pretrained` 传入 `local_files_only=True`（与 `HF_FORCE_ONLINE` 互斥）。
- `**ifactor train`**：会先尝试 `local_files_only=True`；只有本地缺文件时才回退到 Hub。
- `**SSL: WRONG_VERSION_NUMBER`**：常见于本机 `HTTP_PROXY` / `HTTPS_PROXY` / `ALL_PROXY` 指向了错误端口或「HTTPS 走了 HTTP 代理」。可试在同一终端 `unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy` 后再运行；或修正系统代理/VPN。
- **强制纯离线**：模型已完整下载到本机缓存后，可在训练/推理前执行：

```bash
export HF_LOCAL_FILES_ONLY=1
```

再运行 `ifactor train` / `ifactor infer`，将只读本地缓存、不再访问 Hub（缓存不全时会直接失败）。国内也可试 `export HF_ENDPOINT=https://hf-mirror.com`。

- **网络稳定时预拉取**（推荐做一次）：

```bash
ifactor prefetch-model
# 或指定其它骨干： ifactor prefetch-model --model valuesimplex-ai-lab/FinBERT2-base
```

