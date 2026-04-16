import json, logging, time
from pathlib import Path
from typing import Any, Dict, List, Optional
import requests
from config.base_config import RAW_DATA_DIR, CACHE_DIR
from config.data_config import SEC_BASE_URL, SEC_HEADERS, EDGAR_FULL_INDEX_URL, EDGAR_SUBMISSIONS_URL, FALLBACK_YEARS, MAX_RETRIES, RETRY_DELAY, SAVE_PROGRESS_EVERY
from .utils import ProgressTracker, get_rate_limiter

try:
    from tqdm import tqdm
    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False

logger = logging.getLogger(__name__)
_cik_registry = None

def build_cik_registry() -> Dict[str, Any]:
    """Fetch all ticker to CIK mappings from SEC."""
    global _cik_registry
    cache_file = Path(CACHE_DIR) / "cik_registry.json"
    if cache_file.exists():
        with open(cache_file, "r", encoding="utf-8") as f:
            _cik_registry = json.load(f)
            return _cik_registry
    rate_limiter = get_rate_limiter()
    rate_limiter.wait()
    response = requests.get(EDGAR_FULL_INDEX_URL, headers=SEC_HEADERS, timeout=30)
    response.raise_for_status()
    data = response.json()
    ticker_to_cik, cik_to_ticker, cik_to_company = {}, {}, {}
    for entry in data.values():
        ticker = entry.get("ticker", "").upper().strip()
        cik_raw = entry.get("cik_str")
        company_name = entry.get("title", "")
        if ticker and cik_raw:
            cik = str(cik_raw).zfill(10)
            ticker_to_cik[ticker] = cik
            cik_to_ticker[cik] = ticker
            cik_to_company[cik] = company_name
    _cik_registry = {"ticker_to_cik": ticker_to_cik, "cik_to_ticker": cik_to_ticker, "cik_to_company": cik_to_company}
    Path(CACHE_DIR).mkdir(parents=True, exist_ok=True)
    with open(cache_file, "w", encoding="utf-8") as f:
        json.dump(_cik_registry, f, indent=2)
    return _cik_registry

def _get_registry() -> Dict[str, Any]:
    global _cik_registry
    if _cik_registry is None:
        return build_cik_registry()
    return _cik_registry

def get_cik(ticker: str) -> Optional[str]:
    """Get CIK for a ticker."""
    return _get_registry()["ticker_to_cik"].get(ticker.upper().strip())

def get_company_name(ticker: str) -> str:
    """Get company name for a ticker."""
    cik = get_cik(ticker)
    return _get_registry()["cik_to_company"].get(cik, "Unknown") if cik else "Unknown"

def get_latest_10k(ticker: str, cik: str) -> Optional[Dict[str, Any]]:
    """Get info about the latest 10-K filing."""
    rate_limiter = get_rate_limiter()
    rate_limiter.wait()
    url = EDGAR_SUBMISSIONS_URL.format(cik=cik)
    try:
        response = requests.get(url, headers=SEC_HEADERS, timeout=30)
        response.raise_for_status()
        data = response.json()
    except Exception:
        return None
    filings = data.get("filings", {}).get("recent", {})
    forms, accession_numbers = filings.get("form", []), filings.get("accessionNumber", [])
    filing_dates, primary_documents = filings.get("filingDate", []), filings.get("primaryDocument", [])
    valid_forms = {"10-K", "10-K405"}
    for target_year in FALLBACK_YEARS:
        for i, form in enumerate(forms):
            if form not in valid_forms:
                continue
            filing_year = int(filing_dates[i][:4])
            if filing_year == target_year or filing_year == target_year + 1:
                return {"accession_number": accession_numbers[i], "filing_date": filing_dates[i], "primary_document": primary_documents[i], "year": target_year, "form_type": form}
    return None

def download_10k(ticker: str, filing_info: Dict[str, Any]) -> Optional[Path]:
    """Download 10-K document."""
    cik = get_cik(ticker)
    if not cik:
        return None
    rate_limiter = get_rate_limiter()
    rate_limiter.wait()
    cik_no_zeros = str(int(cik))
    accession_no_dashes = filing_info["accession_number"].replace("-", "")
    url = f"{SEC_BASE_URL}/Archives/edgar/data/{cik_no_zeros}/{accession_no_dashes}/{filing_info['primary_document']}"
    for attempt in range(MAX_RETRIES):
        try:
            response = requests.get(url, headers=SEC_HEADERS, timeout=60)
            response.raise_for_status()
            break
        except Exception:
            if attempt < MAX_RETRIES - 1:
                time.sleep(RETRY_DELAY * (attempt + 1))
            else:
                return None
    ext = ".html" if filing_info["primary_document"].endswith((".htm", ".html")) else ".txt"
    output_dir = Path(RAW_DATA_DIR) / ticker.upper() / str(filing_info["year"])
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / f"10k_raw{ext}"
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(response.text)
    return output_file

def download_single(ticker: str, progress: ProgressTracker) -> Dict[str, Any]:
    """Download 10-K for a single ticker."""
    ticker = ticker.upper()
    if progress.is_complete(ticker):
        return {"success": True, "ticker": ticker, "skipped": True}
    cik = get_cik(ticker)
    if not cik:
        progress.mark_failed(ticker, "Not found in SEC database")
        return {"success": False, "ticker": ticker, "error": "Not found"}
    filing_info = get_latest_10k(ticker, cik)
    if not filing_info:
        progress.mark_failed(ticker, f"No 10-K found in years {FALLBACK_YEARS}")
        return {"success": False, "ticker": ticker, "error": "No 10-K found"}
    file_path = download_10k(ticker, filing_info)
    if not file_path:
        progress.mark_failed(ticker, "Download failed")
        return {"success": False, "ticker": ticker, "error": "Download failed"}
    file_size = file_path.stat().st_size
    progress.mark_complete(ticker, {"file_path": str(file_path), "file_size": file_size, "year": filing_info["year"], "filing_date": filing_info["filing_date"]})
    return {"success": True, "ticker": ticker, "path": str(file_path), "size": file_size, "year": filing_info["year"]}

def download_batch(tickers: List[str], progress: Optional[ProgressTracker] = None) -> Dict[str, Any]:
    """Download 10-Ks for multiple tickers."""
    if progress is None:
        progress = ProgressTracker("download")
    pending = progress.get_pending(tickers)
    logger.info(f"Download: {len(pending)} pending, {len(tickers) - len(pending)} complete")
    if not pending:
        return progress.get_summary()
    success_count, fail_count = 0, 0
    iterator = tqdm(pending, desc="Downloading") if TQDM_AVAILABLE else pending
    for i, ticker in enumerate(iterator):
        result = download_single(ticker, progress)
        if result.get("skipped"):
            continue
        elif result["success"]:
            success_count += 1
        else:
            fail_count += 1
        if (i + 1) % SAVE_PROGRESS_EVERY == 0:
            progress.save()
    progress.save()
    logger.info(f"Download: {success_count} success, {fail_count} failed")
    return progress.get_summary()
