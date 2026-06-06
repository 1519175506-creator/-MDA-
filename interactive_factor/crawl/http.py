"""HTTP helpers for crawlers."""

from __future__ import annotations

import random
import time
from typing import Any

import requests

_USER_AGENTS = [
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/121.0.0.0 Safari/537.36",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/120.0.0.0 Safari/537.36",
]


def make_session() -> requests.Session:
    session = requests.Session()
    session.headers.update(
        {
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
            "Connection": "keep-alive",
        }
    )
    return session


def rotate_user_agent(session: requests.Session) -> None:
    session.headers["User-Agent"] = random.choice(_USER_AGENTS)


def sleep_jitter(min_s: float = 0.3, max_s: float = 1.0) -> None:
    time.sleep(random.uniform(min_s, max_s))


def retry_get(
    session: requests.Session,
    url: str,
    *,
    timeout: float = 30.0,
    retries: int = 3,
    params: dict[str, Any] | None = None,
) -> requests.Response:
    last_err: Exception | None = None
    for attempt in range(retries):
        rotate_user_agent(session)
        try:
            resp = session.get(url, timeout=timeout, params=params)
            resp.raise_for_status()
            if resp.encoding is None or resp.encoding.lower() in ("iso-8859-1", "ascii"):
                resp.encoding = resp.apparent_encoding or "utf-8"
            return resp
        except Exception as exc:
            last_err = exc
            sleep_jitter(0.5 + attempt * 0.5, 1.5 + attempt * 0.5)
    raise RuntimeError(f"GET failed after {retries} tries: {url}") from last_err
