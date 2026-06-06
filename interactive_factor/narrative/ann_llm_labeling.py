"""Label aggregated announcement-window text with multi-dimensional LLM scores."""

from __future__ import annotations

import json
import os
import re
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

import pandas as pd
from openai import OpenAI
from tqdm import tqdm

from interactive_factor.config import ARTIFACTS_DIR, DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL
from interactive_factor.narrative.align import normalize_scode

PROMPT_VERSION = "ann_v2_event_first"
EVENT_TYPES: tuple[str, ...] = (
    "earnings_forecast",
    "major_contract",
    "equity_change",
    "mna_restructuring",
    "litigation_arbitration",
    "regulatory_penalty",
    "financing_guarantee",
    "operations_other",
    "other",
)
EVENT_TYPES_SET = set(EVENT_TYPES)

SYSTEM_PROMPT = f"""你是一位审慎的A股临时公告文本分析助手。
请仅基于给定公司某一报告期窗口内披露的公告合集进行判断，不要编造事实。
先识别窗口内最主要的公告事件类型，再对文本表述进行打分。

event_type 必须且只能取以下枚举之一：
{", ".join(EVENT_TYPES)}

event_polarity_prior 含义：
-1 = 事件内容先验偏负面；0 = 中性/不确定；1 = 先验偏正面

所有 0-10 分整数维度（四舍五入到整数）：
- optimism: 语气乐观程度（高=更乐观）
- risk_disclosure: 风险披露充分程度（高=更充分）
- obfuscation: 表述模糊遮掩程度（高=更模糊）
- emotional_avoidance: 回避负面情绪表达程度（高=更回避）
- forward_looking: 前瞻性陈述强度（高=更前瞻）
- event_materiality: 事件潜在重要性（高=更重要）
- confidence: 你对本次判断的把握度（高=更有把握）

输出必须是严格 JSON 对象，且只包含以下键：
event_type, event_polarity_prior, event_materiality, confidence,
optimism, risk_disclosure, obfuscation, emotional_avoidance, forward_looking
"""

USER_TEMPLATE = """[股票代码]
{scode}
[报告期截止日]
{anatime}
[窗口内公告数量]
{ann_count}
[公告合集正文]
{text}
"""


def _extract_json_object(text: str) -> dict[str, Any]:
    txt = (text or "").strip()
    if not txt:
        raise ValueError("empty model output")
    m = re.search(r"\{[\s\S]*\}", txt)
    raw = m.group(0) if m else txt
    obj = json.loads(raw)
    event_type = str(obj.get("event_type") or "").strip()
    if event_type not in EVENT_TYPES_SET:
        raise ValueError(f"invalid event_type: {event_type!r}")
    event_polarity = int(round(float(obj.get("event_polarity_prior"))))
    if event_polarity not in (-1, 0, 1):
        raise ValueError(f"invalid event_polarity_prior: {event_polarity}")
    out: dict[str, Any] = {
        "event_type": event_type,
        "event_polarity_prior": event_polarity,
    }
    for k in (
        "event_materiality",
        "confidence",
        "optimism",
        "risk_disclosure",
        "obfuscation",
        "emotional_avoidance",
        "forward_looking",
    ):
        if k not in obj:
            raise ValueError(f"missing key: {k}")
        v = int(round(float(obj[k])))
        out[k] = max(0, min(10, v))
    return out


def _resolve_api_keys() -> list[str]:
    keys_env = os.environ.get("DEEPSEEK_API_KEYS", "")
    raw = keys_env.strip() if keys_env else (DEEPSEEK_API_KEY or "")
    parts = [p.strip() for p in re.split(r"[,\n;]+", raw) if p.strip()]
    uniq: list[str] = []
    for p in parts:
        if p not in uniq:
            uniq.append(p)
    return uniq


def _load_done(path: Path) -> set[str]:
    done: set[str] = set()
    if not path.is_file():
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
            key = obj.get("ann_period_key")
            if isinstance(key, str):
                done.add(key)
    return done


def _label_one_task(
    payload: dict[str, Any],
    *,
    api_key: str,
    model_name: str,
    max_retries: int,
    sleep_base: float,
    request_timeout_sec: float,
) -> tuple[bool, dict[str, Any], str | None]:
    client = OpenAI(
        api_key=api_key,
        base_url=DEEPSEEK_BASE_URL,
        timeout=float(request_timeout_sec),
        max_retries=0,
    )
    last_err: str | None = None
    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": payload["user_prompt"]},
                ],
                temperature=0.1,
                timeout=request_timeout_sec,
            )
            content = resp.choices[0].message.content or ""
            scores = _extract_json_object(content)
            usage = getattr(resp, "usage", None)
            usage_dict = usage.model_dump() if usage is not None and hasattr(usage, "model_dump") else {}
            rec = {
                "ann_period_key": payload["ann_period_key"],
                "scode": payload["scode"],
                "anatime": payload["anatime"],
                "ann_count": payload.get("ann_count"),
                "ann_text_truncated": bool(payload.get("ann_text_truncated", False)),
                **scores,
                "optimism_risk": 10 - int(scores["optimism"]),
                "risk_under_disclosure": 10 - int(scores["risk_disclosure"]),
                "obfuscation_risk": int(scores["obfuscation"]),
                "model": model_name,
                "prompt_version": PROMPT_VERSION,
                "usage": usage_dict,
                "raw_model_text": content[:8000],
            }
            return True, rec, None
        except Exception as exc:  # noqa: BLE001
            last_err = repr(exc)
            time.sleep(sleep_base * (2**attempt))
    return False, payload, last_err


def label_ann_llm(
    scope_df: pd.DataFrame | None = None,
    *,
    scope_path: Path | None = None,
    out_jsonl: Path | None = None,
    max_retries: int = 5,
    sleep_base: float = 1.5,
    fail_on_error: bool = False,
    model: str | None = None,
    max_rows: int = 0,
    workers: int = 0,
    request_timeout_sec: float = 120.0,
    heartbeat_sec: float = 20.0,
    max_stall_sec: float = 900.0,
) -> dict[str, Any]:
    api_keys = _resolve_api_keys()
    if not api_keys:
        raise RuntimeError("DEEPSEEK_API_KEY or DEEPSEEK_API_KEYS is not set")
    if scope_df is None:
        path = scope_path or (ARTIFACTS_DIR / "ann_period.parquet")
        scope_df = pd.read_parquet(path)
    df = scope_df.copy()
    df["scode"] = df["scode"].map(normalize_scode)
    df["anatime"] = pd.to_datetime(df["anatime"], errors="coerce")
    df = df.dropna(subset=["scode", "anatime", "ann_text"]).copy()
    if int(max_rows) > 0:
        df = df.head(int(max_rows)).copy()
    if out_jsonl is None:
        out_jsonl = ARTIFACTS_DIR / "labels_ann_llm.jsonl"
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    done = _load_done(out_jsonl)
    failures_path = out_jsonl.with_name(out_jsonl.stem + "_failures.jsonl")

    model_name = model or DEEPSEEK_MODEL
    n_skip = 0
    n_ok = 0
    n_fail = 0
    tasks: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        key = str(row.get("ann_period_key") or "")
        if not key:
            key = f"{row['scode']}_{pd.Timestamp(row['anatime']).date()}"
        if key in done:
            n_skip += 1
            continue
        text = str(row.get("ann_text") or "").strip()
        if not text:
            n_fail += 1
            with failures_path.open("a", encoding="utf-8") as flog:
                flog.write(
                    json.dumps(
                        {
                            "ann_period_key": key,
                            "error": "missing_ann_text",
                            "prompt_version": PROMPT_VERSION,
                            "model": model_name,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            continue
        tasks.append(
            {
                "ann_period_key": key,
                "scode": row["scode"],
                "anatime": pd.Timestamp(row["anatime"]).isoformat(),
                "ann_count": int(row.get("ann_count") or 0),
                "ann_text_truncated": bool(row.get("ann_text_truncated", False)),
                "user_prompt": USER_TEMPLATE.format(
                    scode=row["scode"],
                    anatime=str(pd.Timestamp(row["anatime"]).date()),
                    ann_count=int(row.get("ann_count") or 0),
                    text=text,
                ),
            }
        )

    max_workers = int(workers) if int(workers) > 0 else len(api_keys)
    max_workers = max(1, min(max_workers, len(tasks) if tasks else 1))
    with out_jsonl.open("a", encoding="utf-8") as sink:
        futures: list[Future[tuple[bool, dict[str, Any], str | None]]] = []
        future_payload: dict[Future[tuple[bool, dict[str, Any], str | None]], dict[str, Any]] = {}
        ex = ThreadPoolExecutor(max_workers=max_workers)
        pbar = tqdm(total=len(tasks), desc="ann-llm")
        try:
            for i, payload in enumerate(tasks):
                api_key = api_keys[i % len(api_keys)]
                fut = ex.submit(
                    _label_one_task,
                    payload,
                    api_key=api_key,
                    model_name=model_name,
                    max_retries=max_retries,
                    sleep_base=sleep_base,
                    request_timeout_sec=float(request_timeout_sec),
                )
                futures.append(fut)
                future_payload[fut] = payload

            pending: set[Future[tuple[bool, dict[str, Any], str | None]]] = set(futures)
            hb_sec = max(1.0, float(heartbeat_sec))
            stall_sec = max(hb_sec, float(max_stall_sec))
            last_done_ts = time.monotonic()

            while pending:
                done_now, pending = wait(pending, timeout=hb_sec, return_when=FIRST_COMPLETED)
                if not done_now:
                    if time.monotonic() - last_done_ts >= stall_sec:
                        break
                    continue
                for fut in done_now:
                    pbar.update(1)
                    last_done_ts = time.monotonic()
                    try:
                        ok, obj, err = fut.result()
                    except Exception as exc:  # noqa: BLE001
                        ok = False
                        obj = future_payload.get(fut, {})
                        err = repr(exc)
                    if ok:
                        sink.write(json.dumps(obj, ensure_ascii=False) + "\n")
                        sink.flush()
                        done.add(str(obj["ann_period_key"]))
                        n_ok += 1
                        continue
                    n_fail += 1
                    with failures_path.open("a", encoding="utf-8") as flog:
                        flog.write(
                            json.dumps(
                                {
                                    "ann_period_key": obj.get("ann_period_key"),
                                    "error": err,
                                    "prompt_version": PROMPT_VERSION,
                                    "model": model_name,
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                    if fail_on_error:
                        raise RuntimeError(f"Failed ann_period_key={obj.get('ann_period_key')}: {err}")
        finally:
            pbar.close()
            ex.shutdown(wait=False, cancel_futures=True)

    summary = {
        "labels_jsonl": str(out_jsonl.resolve()),
        "total_in_scope": int(len(df)),
        "api_keys_in_use": int(len(api_keys)),
        "workers": int(max_workers),
        "skipped_already_labeled": int(n_skip),
        "newly_labeled": int(n_ok),
        "failed_this_run": int(n_fail),
        "labeled_total": int(len(done)),
        "remaining": int(len(df) - len(done)),
    }
    return summary


def labels_jsonl_to_df(path: Path) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    if not rows:
        return pd.DataFrame(columns=["ann_period_key"])
    df = pd.DataFrame(rows)
    if "anatime" in df.columns:
        df["anatime"] = pd.to_datetime(df["anatime"], errors="coerce")
    if "scode" in df.columns:
        df["scode"] = df["scode"].map(normalize_scode)
    for col in (
        "event_polarity_prior",
        "event_materiality",
        "confidence",
        "optimism",
        "risk_disclosure",
        "obfuscation",
        "emotional_avoidance",
        "forward_looking",
        "optimism_risk",
        "risk_under_disclosure",
        "obfuscation_risk",
    ):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df
