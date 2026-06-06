from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# Intent labels (order fixed for model id2label)
LABELS: tuple[str, ...] = ("基本面", "投机", "风险", "无效")
LABEL2ID: dict[str, int] = {lab: i for i, lab in enumerate(LABELS)}
ID2LABEL: dict[int, str] = {i: lab for i, lab in enumerate(LABELS)}

# Chinese financial backbone (FinBERT-family, plan default)
DEFAULT_BASE_MODEL = "valuesimplex-ai-lab/FinBERT2-base"

RANDOM_SEED = int(os.environ.get("RANDOM_SEED", "42"))

_THIS = Path(__file__).resolve().parent
_PROJECT_INTERACTIVE = _THIS.parent

# Thesis RawData (MD&A, guba, interactive, market) lives alongside this repo
_THESIS_RAW_DEFAULT = Path(
    os.environ.get(
        "THESIS_RAW_DATA_ROOT",
        str(_PROJECT_INTERACTIVE.parent / "RawData"),
    )
).resolve()

THESIS_RAW_DATA_ROOT = _THESIS_RAW_DEFAULT

_DEFAULT_DATA = (THESIS_RAW_DATA_ROOT / "2010-2025深交所互动数据").resolve()

DATA_DIR = Path(
    os.environ.get("INTERACTIVE_DATA_DIR", str(_DEFAULT_DATA))
).resolve()

_ART = os.environ.get("INTERACTIVE_ARTIFACTS_DIR")
ARTIFACTS_DIR = Path(_ART).resolve() if _ART else (_PROJECT_INTERACTIVE / "artifacts").resolve()

# Human validation CSVs (relative to interactive_factor project root by default)
DATA_WORK_DIR = Path(os.environ.get("INTERACTIVE_DATA_WORK_DIR", str(_PROJECT_INTERACTIVE / "data"))).resolve()

DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "")
DEEPSEEK_BASE_URL = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
DEEPSEEK_MODEL = os.environ.get("DEEPSEEK_MODEL", "deepseek-v4-flash")

MIN_QSUBJ_CHARS = int(os.environ.get("MIN_QSUBJ_CHARS", "2"))
MDA_DATA_DIR = Path(
    os.environ.get("MDA_DATA_DIR", str(_THESIS_RAW_DEFAULT / "2002_2024_管理层讨论与分析"))
).resolve()
GUBA_DATA_DIR = Path(
    os.environ.get("GUBA_DATA_DIR", str(_THESIS_RAW_DEFAULT / "1990_2024股吧数据"))
).resolve()
SSE_DATA_DIR = Path(
    os.environ.get("SSE_DATA_DIR", str(_THESIS_RAW_DEFAULT / "上交所互动数据"))
).resolve()
SZSE_THESIS_DATA_DIR = Path(
    os.environ.get(
        "SZSE_THESIS_DATA_DIR",
        str(_THESIS_RAW_DEFAULT / "2010-2025深交所互动数据"),
    )
).resolve()
ANN_DATA_DIR = Path(
    os.environ.get("ANN_DATA_DIR", str(_THESIS_RAW_DEFAULT / "A股公告披露摘要"))
).resolve()
ANN_TXT_DIR = Path(os.environ.get("ANN_TXT_DIR", str(ANN_DATA_DIR / "txt"))).resolve()
ANN_INDEX_PARQUET = Path(
    os.environ.get(
        "ANN_INDEX_PARQUET",
        str(_PROJECT_INTERACTIVE.parent / "选题/data/raw_announcements/announcements_txt_index.parquet"),
    )
).resolve()
ANN_MIN_CHARS = int(os.environ.get("ANN_MIN_CHARS", "50"))
MIN_ANNOUNCEMENTS_PERIOD = int(os.environ.get("MIN_ANNOUNCEMENTS_PERIOD", "1"))
ANN_MAX_DOCS_PER_WINDOW = int(os.environ.get("ANN_MAX_DOCS_PER_WINDOW", "20"))
ANN_LLM_MAX_CHARS = int(os.environ.get("ANN_LLM_MAX_CHARS", "12000"))

# Narrative alignment: window [anatime - W days, anatime] for market text vs MD&A period end
NARRATIVE_WINDOW_DAYS = int(os.environ.get("NARRATIVE_WINDOW_DAYS", "90"))
NARRATIVE_YEAR_START = int(os.environ.get("NARRATIVE_YEAR_START", "2020"))
NARRATIVE_YEAR_END = int(os.environ.get("NARRATIVE_YEAR_END", "2024"))
MIN_QUESTIONS_PERIOD = int(os.environ.get("MIN_QUESTIONS_PERIOD", "5"))
GUBA_MAX_POSTS_PER_WINDOW = int(os.environ.get("GUBA_MAX_POSTS_PER_WINDOW", "500"))

# MD&A similarity configuration
MDA_SIM_EMBED_MODEL = os.environ.get("MDA_SIM_EMBED_MODEL", "BAAI/bge-small-zh-v1.5")
MDA_SIM_BLEND_ALPHA = float(os.environ.get("MDA_SIM_BLEND_ALPHA", "0.5"))
MDA_SIM_PRIMARY = os.environ.get("MDA_SIM_PRIMARY", "embed")

# TuShare / thesis market data for HS300 backtest
TUSHARE_TOKEN = os.environ.get("TUSHARE_TOKEN", "")
THESIS_MARKET_DIR = Path(
    os.environ.get("THESIS_MARKET_DIR", str(_THESIS_RAW_DEFAULT / "market"))
).resolve()
HS300_WEIGHT_DIR = Path(
    os.environ.get("HS300_WEIGHT_DIR", str(_THESIS_RAW_DEFAULT / "HS300_Constituents" / "tushare"))
).resolve()
MARKET_START_DATE = os.environ.get("MARKET_START_DATE", "20190101")
MARKET_END_DATE = os.environ.get("MARKET_END_DATE", "20251231")
HS300_INDEX_CODE = os.environ.get("HS300_INDEX_CODE", "000300.SH")
