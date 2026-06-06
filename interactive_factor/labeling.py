from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

from openai import OpenAI

from interactive_factor.config import (
    DEEPSEEK_API_KEY,
    DEEPSEEK_BASE_URL,
    DEEPSEEK_MODEL,
    LABEL2ID,
    LABELS,
)

# 模型输出数字标签，下游训练仍用中文四类名（与 LABEL2ID 一致）
NUM_CODE_TO_LABEL: dict[str, str] = {
    "0": "无效",
    "1": "基本面",
    "2": "投机",
    "3": "风险",
}

SYSTEM_PROMPT = """你是一位金融文本分析专家。你的任务是分析投资者在股票互动平台上的提问，判断其提问意图属于以下哪一类：

1 - 基本面关注：询问公司经营、财务、业务进展、产能、订单等
2 - 股价投机：询问股价走势、涨跌原因、要不要买卖等
3 - 风险关注：询问减持、质押、监管风险、ST风险、诉讼等
0 - 其他/无效：灌水、广告、内容过短无法判断

在输出标签后，你必须简要解释你的推理过程。

示例1：
提问："请问贵司今年Q3的产能利用率目前处于什么水平？"
标签：1
推理：提问者关注公司实际经营数据（产能利用率），属于基本面关注。

示例2：
提问："跌了这么多天了，什么时候能来个涨停？"
标签：2
推理：提问者只关心股价短期走势和涨停预期，属于股价投机。

示例3：
提问："大股东一直在质押，会不会出问题？"
标签：3
推理：提问者关注大股东质押行为带来的潜在风险，属于风险关注。

示例4：
提问："加油！"
标签：0
推理：无实质提问内容，属于无效灌水。

输出时请严格使用下面两行格式（标签只能为 0、1、2、3 之一）：
标签：<单个数字 0-3>
推理：<一句话或多句简要说明>"""


def _normalize_digit(s: str) -> str:
    s = s.strip()
    trans = str.maketrans("０１２３", "0123")
    return s.translate(trans)


def parse_label_and_reasoning(content: str) -> dict[str, Any]:
    """Parse model reply with 标签：0-3 and 推理：...; map to Chinese labels for training."""
    text = (content or "").strip()
    if not text:
        raise ValueError("Empty model content")

    m = re.search(r"标签\s*[:：]\s*([0-3０-３])", text)
    if not m:
        raise ValueError(f"No 标签 line (0-3) in model output: {text[:400]!r}")
    code = _normalize_digit(m.group(1))
    if code not in NUM_CODE_TO_LABEL:
        raise ValueError(f"Invalid label code {code!r}")

    rm = re.search(r"推理\s*[:：]\s*(.+)", text, re.DOTALL)
    reasoning = rm.group(1).strip() if rm else ""

    label_cn = NUM_CODE_TO_LABEL[code]
    if label_cn not in LABEL2ID:
        raise ValueError(f"Internal mapping error: {label_cn}")

    return {
        "label": label_cn,
        "label_code": code,
        "reasoning": reasoning,
        "confidence": None,
    }


def classify_question(client: OpenAI, qsubj: str, *, model: str | None = None) -> dict[str, Any]:
    model = model or DEEPSEEK_MODEL
    user = f"""现在请分析以下提问：
提问：{qsubj}"""
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
        ],
        temperature=0.1,
    )
    content = resp.choices[0].message.content or ""
    parsed = parse_label_and_reasoning(content)
    usage = getattr(resp, "usage", None)
    usage_dict = usage.model_dump() if usage is not None and hasattr(usage, "model_dump") else {}
    return {
        "label": parsed["label"],
        "label_code": parsed["label_code"],
        "reasoning": parsed["reasoning"],
        "confidence": parsed["confidence"],
        "raw_model_text": content[:8000],
        "usage": usage_dict,
    }


def load_done_ids(path: Path) -> set[str]:
    done: set[str] = set()
    if not path.exists():
        return done
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            sid = obj.get("sample_id")
            if isinstance(sid, str):
                done.add(sid)
    return done


def label_sample_file(
    sample_parquet: Path,
    out_jsonl: Path,
    *,
    max_retries: int = 5,
    sleep_base: float = 1.5,
    fail_on_error: bool = False,
) -> dict[str, Any]:
    """Weak-label sample parquet. Skips sample_id already in out_jsonl (resume-safe)."""
    if not DEEPSEEK_API_KEY:
        raise RuntimeError("DEEPSEEK_API_KEY is not set")
    import pandas as pd
    from tqdm import tqdm

    client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)
    df = pd.read_parquet(sample_parquet)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    done = load_done_ids(out_jsonl)
    failures_path = out_jsonl.with_name(out_jsonl.stem + "_failures.jsonl")

    n_skip = 0
    n_ok = 0
    n_fail = 0
    failed_ids: list[str] = []

    with out_jsonl.open("a", encoding="utf-8") as sink:
        for _, row in tqdm(df.iterrows(), total=len(df), desc="label"):
            sid = str(row["sample_id"])
            if sid in done:
                n_skip += 1
                continue
            qsubj = str(row["qsubj"])
            last_err: str | None = None
            for attempt in range(max_retries):
                try:
                    res = classify_question(client, qsubj)
                    record = {
                        "sample_id": sid,
                        "label": res["label"],
                        "label_code": res["label_code"],
                        "reasoning": res["reasoning"],
                        "confidence": res["confidence"],
                        "scode": row.get("scode"),
                        "qtm": row["qtm"].isoformat() if hasattr(row["qtm"], "isoformat") else str(row["qtm"]),
                        "qsubj": qsubj,
                        "source_relpath": row.get("source_relpath"),
                        "excel_row": int(row["excel_row"]) if row.get("excel_row") is not None else None,
                    }
                    sink.write(json.dumps(record, ensure_ascii=False) + "\n")
                    sink.flush()
                    done.add(sid)
                    n_ok += 1
                    last_err = None
                    break
                except Exception as e:  # noqa: BLE001
                    last_err = repr(e)
                    time.sleep(sleep_base * (2**attempt))
            if last_err is not None:
                n_fail += 1
                failed_ids.append(sid)
                with failures_path.open("a", encoding="utf-8") as flog:
                    flog.write(
                        json.dumps(
                            {"sample_id": sid, "qsubj": qsubj[:500], "error": last_err},
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                if fail_on_error:
                    raise RuntimeError(f"Failed to label sample_id={sid} after retries: {last_err}")

    summary = {
        "labels_jsonl": str(out_jsonl.resolve()),
        "total_in_sample": len(df),
        "skipped_already_labeled": n_skip,
        "newly_labeled": n_ok,
        "failed_this_run": n_fail,
        "labeled_total": len(done),
        "remaining": max(0, len(df) - len(done)),
        "failures_log": str(failures_path.resolve()) if n_fail else None,
        "failed_sample_ids": failed_ids,
    }
    return summary
