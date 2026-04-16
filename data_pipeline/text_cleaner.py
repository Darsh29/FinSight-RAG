import json, logging, re, unicodedata
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from bs4 import BeautifulSoup
from config.base_config import PROCESSED_DATA_DIR, CLEANED_DATA_DIR
from config.data_config import CLEANING_CONFIG, LEGAL_BOILERPLATE_PATTERNS, TABLE_INDICATORS, SAVE_PROGRESS_EVERY
from .utils import ProgressTracker

try:
    import ftfy
    FTFY_AVAILABLE = True
except ImportError:
    FTFY_AVAILABLE = False

try:
    from tqdm import tqdm
    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False

logger = logging.getLogger(__name__)

def deep_clean_html(text: str) -> str:
    """Remove any remaining HTML tags."""
    if "<" not in text or ">" not in text:
        return text
    try:
        soup = BeautifulSoup(text, "html.parser")
        for tag in soup(["script", "style", "head", "meta"]):
            tag.decompose()
        for tag in soup.find_all(re.compile(r"^ix:")):
            tag.unwrap()
        return soup.get_text(separator="\n")
    except Exception:
        return re.sub(r"<[^>]+>", "", text)

def detect_tables(text: str) -> List[Tuple[int, int]]:
    """Detect table regions in text."""
    table_regions = []
    for pattern in TABLE_INDICATORS:
        for match in re.finditer(pattern, text, re.MULTILINE):
            start = text.rfind("\n", 0, match.start()) + 1
            end = text.find("\n", match.end())
            if end == -1:
                end = len(text)
            table_regions.append((start, end))
    return table_regions

def handle_tables(text: str, strategy: str = "summarize") -> str:
    """Handle tables based on strategy."""
    if strategy == "keep":
        return text
    regions = detect_tables(text)
    if not regions:
        return text
    regions.sort()
    merged = []
    for start, end in regions:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    for start, end in reversed(merged):
        if strategy == "remove":
            text = text[:start] + text[end:]
        elif strategy == "summarize":
            text = text[:start] + "[TABLE REMOVED]" + text[end:]
    return text

def remove_boilerplate(text: str) -> str:
    """Remove legal boilerplate patterns."""
    for pattern in LEGAL_BOILERPLATE_PATTERNS:
        text = re.sub(rf"[^.]*{pattern}[^.]*\.", "", text, flags=re.IGNORECASE)
    return text

def normalize_headers(text: str) -> str:
    """Standardize section headers."""
    lines = text.split("\n")
    result = []
    for line in lines:
        stripped = line.strip()
        if stripped and len(stripped) < 100:
            if stripped.isupper() and not stripped.endswith("."):
                result.append(f"## {stripped.title()}")
                continue
            if re.match(r"^(?:Risks?\s+(?:Related|Relating)\s+to)", stripped, re.I):
                result.append(f"## {stripped}")
                continue
            if re.match(r"^(?:\w+\s+){0,3}Risks?$", stripped, re.I):
                result.append(f"## {stripped}")
                continue
        result.append(line)
    return "\n".join(result)

def normalize_characters(text: str) -> str:
    """Fix encoding and normalize characters."""
    if FTFY_AVAILABLE:
        text = ftfy.fix_text(text)
    text = unicodedata.normalize("NFKC", text)
    for old, new in {"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-", "\u2026": "...", "\u00a0": " ", "\xa0": " ", "\u2022": "-", "\u25cf": "-", "\ufeff": ""}.items():
        text = text.replace(old, new)
    return "".join(c for c in text if c == "\n" or c == "\t" or not unicodedata.category(c).startswith("C"))

def process_paragraphs(text: str, config: dict) -> List[str]:
    """Clean and filter paragraphs."""
    paragraphs = text.split("\n\n")
    result = []
    min_len, max_len = config.get("min_paragraph_length", 50), config.get("max_paragraph_length", 5000)
    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
        para = re.sub(r"[ \t]+", " ", para)
        para = re.sub(r"\n+", "\n", para)
        if para.startswith("##"):
            result.append(para)
            continue
        if len(para) < min_len:
            continue
        if len(para) > max_len:
            sentences = re.split(r"(?<=[.!?])\s+", para)
            current, current_len = [], 0
            for sent in sentences:
                if current_len + len(sent) > max_len and current:
                    result.append(" ".join(current))
                    current, current_len = [sent], len(sent)
                else:
                    current.append(sent)
                    current_len += len(sent)
            if current:
                result.append(" ".join(current))
        else:
            result.append(para)
    return result

def deduplicate_paragraphs(paragraphs: List[str], threshold: float = 0.9) -> List[str]:
    """Remove near-duplicate paragraphs."""
    if not paragraphs:
        return paragraphs
    result = [paragraphs[0]]
    for para in paragraphs[1:]:
        is_dup = False
        words = set(para.lower().split())
        for existing in result:
            existing_words = set(existing.lower().split())
            if not words or not existing_words:
                continue
            intersection, union = len(words & existing_words), len(words | existing_words)
            if union > 0 and intersection / union > threshold:
                is_dup = True
                break
        if not is_dup:
            result.append(para)
    return result

def clean_document(text: str, ticker: str, config: Optional[dict] = None) -> Tuple[str, Dict]:
    """Full cleaning pipeline for a document."""
    config = config or CLEANING_CONFIG
    original_len, original_words = len(text), len(text.split())
    report = {"ticker": ticker, "original_chars": original_len, "original_words": original_words, "actions": []}
    text = deep_clean_html(text)
    report["actions"].append("html_cleaned")
    text = normalize_characters(text)
    report["actions"].append("chars_normalized")
    if config.get("table_strategy", "summarize") != "keep":
        text = handle_tables(text, config["table_strategy"])
        report["actions"].append(f"tables_{config['table_strategy']}")
    if config.get("remove_legal_boilerplate", True):
        text = remove_boilerplate(text)
        report["actions"].append("boilerplate_removed")
    if config.get("normalize_headers", True):
        text = normalize_headers(text)
        report["actions"].append("headers_normalized")
    paragraphs = process_paragraphs(text, config)
    if config.get("deduplicate_paragraphs", True):
        orig_count = len(paragraphs)
        paragraphs = deduplicate_paragraphs(paragraphs, config.get("similarity_threshold", 0.9))
        report["duplicates_removed"] = orig_count - len(paragraphs)
        report["actions"].append("deduplicated")
    cleaned = "\n\n".join(paragraphs)
    report.update({"cleaned_chars": len(cleaned), "cleaned_words": len(cleaned.split()), "paragraph_count": len(paragraphs), "reduction_ratio": 1 - (len(cleaned) / original_len) if original_len > 0 else 0, "timestamp": datetime.utcnow().isoformat() + "Z"})
    return cleaned, report

def clean_single(ticker: str, progress: ProgressTracker) -> Dict[str, Any]:
    """Clean text for a single ticker."""
    ticker = ticker.upper()
    if progress.is_complete(ticker):
        return {"success": True, "ticker": ticker, "skipped": True}
    processed_dir = Path(PROCESSED_DATA_DIR) / ticker
    if not processed_dir.exists():
        progress.mark_failed(ticker, "No processed directory")
        return {"success": False, "ticker": ticker, "error": "No processed dir"}
    year_dirs = sorted([d for d in processed_dir.iterdir() if d.is_dir()], reverse=True)
    if not year_dirs:
        progress.mark_failed(ticker, "No year directory")
        return {"success": False, "ticker": ticker, "error": "No year dir"}
    year_dir, year = year_dirs[0], int(year_dirs[0].name)
    item_file = year_dir / "item_1a.txt"
    if not item_file.exists():
        progress.mark_failed(ticker, "No item_1a.txt")
        return {"success": False, "ticker": ticker, "error": "No item_1a.txt"}
    with open(item_file, "r", encoding="utf-8") as f:
        text = f.read()
    cleaned, report = clean_document(text, ticker)
    output_dir = Path(CLEANED_DATA_DIR) / ticker / str(year)
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "cleaned.txt", "w", encoding="utf-8") as f:
        f.write(cleaned)
    with open(output_dir / "cleaning_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    progress.mark_complete(ticker, {"original_chars": report["original_chars"], "cleaned_chars": report["cleaned_chars"], "reduction_ratio": report["reduction_ratio"], "year": year})
    return {"success": True, "ticker": ticker, "original_chars": report["original_chars"], "cleaned_chars": report["cleaned_chars"], "reduction": f"{report['reduction_ratio']:.1%}"}

def clean_batch(tickers: List[str], progress: Optional[ProgressTracker] = None) -> Dict[str, Any]:
    """Clean text for multiple tickers."""
    if progress is None:
        progress = ProgressTracker("cleaning")
    pending = progress.get_pending(tickers)
    logger.info(f"Cleaning: {len(pending)} pending, {len(tickers) - len(pending)} complete")
    if not pending:
        return progress.get_summary()
    success_count, fail_count = 0, 0
    iterator = tqdm(pending, desc="Cleaning") if TQDM_AVAILABLE else pending
    for i, ticker in enumerate(iterator):
        result = clean_single(ticker, progress)
        if result.get("skipped"):
            continue
        elif result["success"]:
            success_count += 1
        else:
            fail_count += 1
        if (i + 1) % SAVE_PROGRESS_EVERY == 0:
            progress.save()
    progress.save()
    logger.info(f"Cleaning: {success_count} success, {fail_count} failed")
    return progress.get_summary()
