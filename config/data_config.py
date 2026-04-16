SEC_BASE_URL = "https://www.sec.gov"
EDGAR_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
EDGAR_FULL_INDEX_URL = "https://www.sec.gov/files/company_tickers.json"

SEC_HEADERS = {
    "User-Agent": "FinSight RAG Academic Research brahmbhatt.h@northeastern.edu",
    "Accept-Encoding": "gzip, deflate",
}

SEC_RATE_LIMIT_DELAY = 0.15
FILING_TYPE = "10-K"
FALLBACK_YEARS = [2024, 2023, 2022]
MAX_RETRIES = 3
RETRY_DELAY = 2.0

MIN_ITEM_1A_LENGTH = 1000
MAX_ITEM_1A_LENGTH = 500000

CLEANING_CONFIG = {
    "table_strategy": "summarize",
    "remove_legal_boilerplate": True,
    "remove_page_artifacts": True,
    "normalize_headers": True,
    "header_prefix_level_2": "## ",
    "header_prefix_level_3": "### ",
    "min_paragraph_length": 50,
    "max_paragraph_length": 5000,
    "deduplicate_paragraphs": True,
    "similarity_threshold": 0.9,
    "normalize_unicode": True,
    "fix_encoding_errors": True,
}

LEGAL_BOILERPLATE_PATTERNS = [
    r"forward[- ]looking\s+statements?",
    r"safe\s+harbor",
    r"private\s+securities\s+litigation\s+reform\s+act",
    r"we\s+(?:may|could|might)\s+(?:from\s+time\s+to\s+time\s+)?update",
    r"(?:the\s+)?risk\s+factors\s+(?:described|discussed|set\s+forth)",
    r"you\s+should\s+(?:carefully\s+)?(?:consider|read|review)",
    r"(?:in\s+addition\s+to\s+)?(?:the\s+)?(?:other\s+)?information\s+(?:set\s+forth|contained|included)",
    r"this\s+(?:annual\s+report|form\s+10-k)\s+contains",
    r"cautionary\s+(?:statement|note|language)",
]

TABLE_INDICATORS = [
    r"\$[\d,]+\.?\d*\s+\$[\d,]+\.?\d*",
    r"(?:\d+\.?\d*%?\s*\|?\s*){3,}",
    r"(?:---|___|\+\+\+){2,}",
    r"^\s*\d{4}\s+\d{4}\s+\d{4}",
]

SAVE_PROGRESS_EVERY = 10
MAX_FAILURES_BEFORE_STOP = 50
