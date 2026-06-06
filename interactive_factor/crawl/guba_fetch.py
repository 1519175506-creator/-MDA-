"""Fetch East Money guba posts via gbapi (ArticleList)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import pandas as pd
import requests

from interactive_factor.crawl.http import retry_get, sleep_jitter

GUBA_CSV_COLUMNS = [
    "user_id",
    "post_id",
    "post_source_id",
    "post_type",
    "user_name",
    "post_publish_time",
    "stockbar_name",
    "stockbar_code",
    "forward",
    "coment_count",
    "click_count",
    "post_title",
    "url",
    "content",
]

GBAPI_LIST_URL = "https://gbapi.eastmoney.com/webarticlelist/api/Article/ArticleList"


@dataclass
class GubaPost:
    user_id: str
    post_id: str
    post_source_id: str
    post_type: int
    user_name: str
    post_publish_time: str
    stockbar_name: str
    stockbar_code: str
    forward: int
    coment_count: int
    click_count: int
    post_title: str
    url: str
    content: str

    def to_row(self) -> dict[str, Any]:
        return {
            "user_id": self.user_id,
            "post_id": self.post_id,
            "post_source_id": self.post_source_id,
            "post_type": self.post_type,
            "user_name": self.user_name,
            "post_publish_time": self.post_publish_time,
            "stockbar_name": self.stockbar_name,
            "stockbar_code": self.stockbar_code,
            "forward": self.forward,
            "coment_count": self.coment_count,
            "click_count": self.click_count,
            "post_title": self.post_title,
            "url": self.url,
            "content": self.content,
        }


def _parse_publish_time(value: str) -> pd.Timestamp | None:
    if not value or not str(value).strip():
        return None
    return pd.to_datetime(value, errors="coerce")


def _detail_content(session: requests.Session, scode: str, post_id: str) -> str:
    url = f"https://guba.eastmoney.com/news,{scode},{post_id}.html"
    resp = retry_get(session, url)
    m = re.search(
        r'<div class="stockcodec"[^>]*>(.*?)</div>',
        resp.text,
        flags=re.S,
    )
    if m:
        text = re.sub(r"<[^>]+>", "", m.group(1))
        return re.sub(r"\s+", " ", text).strip()
    m2 = re.search(r"(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2})", resp.text)
    # fallback: strip tags from newscontent region
    block = re.search(r'id="newscontent"[^>]*>(.*)', resp.text, re.S)
    if block:
        text = re.sub(r"<[^>]+>", " ", block.group(1))
        return re.sub(r"\s+", " ", text).strip()[:8000]
    return ""


def _item_to_post(item: dict[str, Any], scode: str, *, content: str) -> GubaPost:
    post_id = str(item.get("post_id") or "")
    title = str(item.get("post_title") or "").strip()
    body = content.strip() if content else title
    return GubaPost(
        user_id=str(item.get("user_id") or ""),
        post_id=post_id,
        post_source_id=str(item.get("post_source_id") or ""),
        post_type=int(item.get("post_type") or 0),
        user_name=str(item.get("user_nickname") or ""),
        post_publish_time=str(item.get("post_publish_time") or item.get("post_display_time") or ""),
        stockbar_name=str(item.get("stockbar_name") or ""),
        stockbar_code=str(item.get("stockbar_code") or scode),
        forward=int(item.get("post_forward_count") or 0),
        coment_count=int(item.get("post_comment_count") or 0),
        click_count=int(item.get("post_click_count") or 0),
        post_title=title,
        url=f"http://guba.eastmoney.com/news,{scode},{post_id}.html",
        content=body,
    )


def fetch_guba_page(
    session: requests.Session,
    scode: str,
    page: int,
    *,
    page_size: int = 80,
) -> tuple[list[dict[str, Any]], int]:
    params = {
        "code": scode,
        "ps": page_size,
        "p": page,
        "sorttype": 0,
        "plat": "web",
        "version": 200,
        "product": "guba",
    }
    session.headers["Referer"] = f"https://guba.eastmoney.com/list,{scode}.html"
    resp = retry_get(session, GBAPI_LIST_URL, params=params)
    data = resp.json()
    items = list(data.get("re") or [])
    total = int(data.get("count") or 0)
    return items, total


def crawl_guba_stock(
    session: requests.Session,
    scode: str,
    *,
    start_date: datetime,
    end_date: datetime,
    page_size: int = 80,
    max_pages: int = 0,
    fetch_detail: bool = False,
    on_page=None,
) -> list[GubaPost]:
    """Paginate ArticleList (newest first) until the oldest post on a page is before start_date.

    Stopping when any single post is older than start_date is wrong: early pages are all
    recent, so we must keep paging until the whole page's minimum timestamp falls before start_date.
    """
    start_ts = pd.Timestamp(start_date)
    end_ts = pd.Timestamp(end_date) + pd.Timedelta(days=1)
    posts: list[GubaPost] = []
    page = 1
    while True:
        if max_pages > 0 and page > max_pages:
            break
        items, total = fetch_guba_page(session, scode, page, page_size=page_size)
        if not items:
            break
        page_times: list[pd.Timestamp] = []
        for item in items:
            ts = _parse_publish_time(str(item.get("post_publish_time") or ""))
            if ts is None:
                continue
            page_times.append(ts)
            if ts >= end_ts:
                continue
            if ts < start_ts:
                continue
            content = str(item.get("post_title") or "")
            if fetch_detail:
                sleep_jitter(0.2, 0.5)
                detail = _detail_content(session, scode, str(item.get("post_id")))
                if detail:
                    content = detail
            posts.append(_item_to_post(item, scode, content=content))
        oldest_on_page = min(page_times) if page_times else None
        if on_page:
            on_page(page, len(items), len(posts), oldest_on_page, total)
        if oldest_on_page is not None and oldest_on_page < start_ts:
            break
        page += 1
        sleep_jitter()
    return posts


def posts_to_dataframe(posts: list[GubaPost]) -> pd.DataFrame:
    if not posts:
        return pd.DataFrame(columns=GUBA_CSV_COLUMNS)
    df = pd.DataFrame([p.to_row() for p in posts])
    return df[GUBA_CSV_COLUMNS]


def merge_guba_csv(existing: pd.DataFrame, new_df: pd.DataFrame) -> pd.DataFrame:
    if existing.empty:
        out = new_df
    elif new_df.empty:
        out = existing
    else:
        out = pd.concat([existing, new_df], ignore_index=True)
    if out.empty:
        return out
    out["post_id"] = out["post_id"].astype(str)
    out = out.drop_duplicates(subset=["post_id"], keep="last")
    out["post_publish_time"] = pd.to_datetime(out["post_publish_time"], errors="coerce")
    out = out.sort_values("post_publish_time", ascending=False)
    out["post_publish_time"] = out["post_publish_time"].dt.strftime("%Y-%m-%d %H:%M:%S")
    return out[GUBA_CSV_COLUMNS]
