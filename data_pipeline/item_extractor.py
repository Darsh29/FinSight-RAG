import html, json, logging, re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from bs4 import BeautifulSoup
import warnings
from bs4 import XMLParsedAsHTMLWarning
warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)
from config.base_config import RAW_DATA_DIR, PROCESSED_DATA_DIR, get_sector
from config.data_config import MIN_ITEM_1A_LENGTH, MAX_ITEM_1A_LENGTH, SAVE_PROGRESS_EVERY
from .utils import ProgressTracker
from .sec_downloader import get_cik, get_company_name

try:
    from tqdm import tqdm
    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False

logger = logging.getLogger(__name__)

def _extract_by_anchor(content: str) -> Optional[str]:
    """Extract using HTML anchors/IDs."""
    soup = BeautifulSoup(content, "html.parser")
    patterns = [{"id": re.compile(r"item1a", re.I)}, {"name": re.compile(r"item1a", re.I)}, {"id": re.compile(r"item_1a", re.I)}, {"name": re.compile(r"item_1a", re.I)}, {"id": re.compile(r"risk.?factors", re.I)}]
    start_element = None
    for pattern in patterns:
        start_element = soup.find(attrs=pattern)
        if start_element:
            break
    if not start_element:
        link = soup.find("a", href=re.compile(r"#item1a", re.I))
        if link and link.get("href"):
            anchor_id = link["href"].lstrip("#")
            start_element = soup.find(id=anchor_id) or soup.find(attrs={"name": anchor_id})
    if not start_element:
        return None
    end_patterns = [{"id": re.compile(r"item1b|item_1b|item2|item_2", re.I)}, {"name": re.compile(r"item1b|item_1b|item2|item_2", re.I)}]
    end_element = None
    for pattern in end_patterns:
        end_element = soup.find(attrs=pattern)
        if end_element:
            break
    text_parts = []
    current = start_element
    while current:
        if current == end_element:
            break
        if hasattr(current, "get_text"):
            text_parts.append(current.get_text(separator=" ", strip=True))
        current = current.find_next()
        if len(text_parts) > 10000:
            break
    return " ".join(text_parts) if text_parts else None

def _extract_by_regex(content: str) -> Optional[str]:
    """Extract using regex patterns."""
    soup = BeautifulSoup(content, "html.parser")
    text = soup.get_text(separator="\n").replace('\xa0', ' ')
    start_patterns = [r'(?:item|ITEM)\s*1A[\.\:\s\-\—\–]+(?:risk\s*factors)', r'(?:item|ITEM)\s*1A[\.\:\s\-\—\–]*\s*(?:risk\s*factors)?', r'ITEM\s+1A\b', r'Item\s+1A\b']
    end_patterns = [r'(?:item|ITEM)\s*1B[\.\:\s\-\—\–]*', r'(?:item|ITEM)\s*2[\.\:\s\-\—\–]*', r'ITEM\s+1B\b', r'ITEM\s+2\b']
    start_match = None
    for pattern in start_patterns:
        matches = list(re.finditer(pattern, text, re.IGNORECASE))
        if matches:
            start_match = matches[-1] if len(matches) > 1 else matches[0]
            break
    if not start_match:
        return None
    end_pos = len(text)
    search_text = text[start_match.end():]
    for pattern in end_patterns:
        match = re.search(pattern, search_text, re.IGNORECASE)
        if match:
            end_pos = start_match.end() + match.start()
            break
    extracted = text[start_match.start():end_pos]
    return extracted if len(extracted) >= MIN_ITEM_1A_LENGTH else None

def extract_item_1a(html_content: str) -> Tuple[Optional[str], str]:
    """Extract Item 1A from 10-K HTML."""
    for name, func in [("anchor", _extract_by_anchor), ("regex", _extract_by_regex)]:
        try:
            result = func(html_content)
            if result and len(result) >= MIN_ITEM_1A_LENGTH:
                return result, name
        except Exception:
            pass
    return None, "none"

def _basic_clean(text: str) -> str:
    """Basic text cleaning."""
    text = html.unescape(text)
    for old, new in {"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-", "\u00a0": " ", "\xa0": " "}.items():
        text = text.replace(old, new)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    lines = [line.strip() for line in text.split("\n") if not re.match(r"^\d{1,3}$", line.strip()) and not re.match(r"^-\s*\d+\s*-$", line.strip())]
    text = "\n".join(lines).strip()
    return text[:MAX_ITEM_1A_LENGTH] if len(text) > MAX_ITEM_1A_LENGTH else text

def extract_single(ticker: str, progress: ProgressTracker) -> Dict[str, Any]:
    """Extract Item 1A for a single ticker."""
    ticker = ticker.upper()
    if progress.is_complete(ticker):
        return {"success": True, "ticker": ticker, "skipped": True}
    raw_dir = Path(RAW_DATA_DIR) / ticker
    if not raw_dir.exists():
        progress.mark_failed(ticker, "No raw data directory")
        return {"success": False, "ticker": ticker, "error": "No raw data"}
    year_dirs = sorted([d for d in raw_dir.iterdir() if d.is_dir()], reverse=True)
    if not year_dirs:
        progress.mark_failed(ticker, "No year directory")
        return {"success": False, "ticker": ticker, "error": "No year dir"}
    year_dir, year = year_dirs[0], int(year_dirs[0].name)
    raw_files = list(year_dir.glob("10k_raw.*"))
    if not raw_files:
        progress.mark_failed(ticker, "No raw file")
        return {"success": False, "ticker": ticker, "error": "No raw file"}
    with open(raw_files[0], "r", encoding="utf-8", errors="ignore") as f:
        content = f.read()
    extracted, strategy = extract_item_1a(content)
    if not extracted:
        progress.mark_failed(ticker, "Extraction failed")
        return {"success": False, "ticker": ticker, "error": "Extraction failed"}
    cleaned = _basic_clean(extracted)
    if len(cleaned) < MIN_ITEM_1A_LENGTH:
        progress.mark_failed(ticker, f"Text too short ({len(cleaned)} chars)")
        return {"success": False, "ticker": ticker, "error": "Too short"}
    output_dir = Path(PROCESSED_DATA_DIR) / ticker / str(year)
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "item_1a.txt", "w", encoding="utf-8") as f:
        f.write(cleaned)
    metadata = {"ticker": ticker, "company_name": get_company_name(ticker), "sector": get_sector(ticker), "cik": get_cik(ticker) or "unknown", "year": year, "extraction_strategy": strategy, "char_count": len(cleaned), "word_count": len(cleaned.split())}
    with open(output_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    progress.mark_complete(ticker, {"char_count": len(cleaned), "word_count": len(cleaned.split()), "strategy": strategy, "year": year})
    return {"success": True, "ticker": ticker, "char_count": len(cleaned), "strategy": strategy}

def extract_batch(tickers: List[str], progress: Optional[ProgressTracker] = None) -> Dict[str, Any]:
    """Extract Item 1A for multiple tickers."""
    if progress is None:
        progress = ProgressTracker("extraction")
    pending = progress.get_pending(tickers)
    logger.info(f"Extraction: {len(pending)} pending, {len(tickers) - len(pending)} complete")
    if not pending:
        return progress.get_summary()
    success_count, fail_count, total_chars = 0, 0, 0
    iterator = tqdm(pending, desc="Extracting") if TQDM_AVAILABLE else pending
    for i, ticker in enumerate(iterator):
        result = extract_single(ticker, progress)
        if result.get("skipped"):
            continue
        elif result["success"]:
            success_count += 1
            total_chars += result.get("char_count", 0)
        else:
            fail_count += 1
        if (i + 1) % SAVE_PROGRESS_EVERY == 0:
            progress.save()
    progress.save()
    logger.info(f"Extraction: {success_count} success, {fail_count} failed")
    return progress.get_summary()
