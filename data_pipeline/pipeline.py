import logging, time
from pathlib import Path
from typing import Any, Dict, List, Optional
from config.base_config import SP500_TICKER_LIST, SP500_TICKERS, RAW_DATA_DIR, PROCESSED_DATA_DIR, CLEANED_DATA_DIR, setup_logging
from .sec_downloader import build_cik_registry, download_batch
from .item_extractor import extract_batch
from .text_cleaner import clean_batch
from .utils import ProgressTracker, get_cleaned_tickers

logger = setup_logging("data_pipeline")

def run_download_stage(tickers: Optional[List[str]] = None) -> Dict[str, Any]:
    """Run download stage only."""
    tickers = tickers or SP500_TICKER_LIST
    print("Stage 1: Downloading 10-K Filings")
    registry = build_cik_registry()
    print(f"CIK registry: {len(registry['ticker_to_cik'])} companies")
    progress = ProgressTracker("download")
    summary = download_batch(tickers, progress)
    print(f"Download: {summary['complete']} complete, {summary['failed']} failed")
    return summary

def run_extraction_stage(tickers: Optional[List[str]] = None) -> Dict[str, Any]:
    """Run extraction stage only."""
    if tickers is None:
        download_progress = ProgressTracker("download")
        tickers = download_progress.get_complete_tickers()
    print("Stage 2: Extracting Item 1A")
    print(f"Available: {len(tickers)} tickers")
    progress = ProgressTracker("extraction")
    summary = extract_batch(tickers, progress)
    print(f"Extraction: {summary['complete']} complete, {summary['failed']} failed")
    return summary

def run_cleaning_stage(tickers: Optional[List[str]] = None) -> Dict[str, Any]:
    """Run cleaning stage only."""
    if tickers is None:
        extract_progress = ProgressTracker("extraction")
        tickers = extract_progress.get_complete_tickers()
    print("Stage 3: Cleaning Text")
    print(f"Available: {len(tickers)} tickers")
    progress = ProgressTracker("cleaning")
    summary = clean_batch(tickers, progress)
    print(f"Cleaning: {summary['complete']} complete, {summary['failed']} failed")
    return summary

def run_full_pipeline(tickers: Optional[List[str]] = None) -> Dict[str, Any]:
    """Run complete pipeline: Download, Extract, Clean."""
    tickers = tickers or SP500_TICKER_LIST
    start_time = time.time()
    print("FinSight RAG - S&P 500 Data Pipeline")
    print(f"Total tickers: {len(tickers)}")
    download_summary = run_download_stage(tickers)
    extraction_summary = run_extraction_stage()
    cleaning_summary = run_cleaning_stage()
    elapsed = time.time() - start_time
    print(f"Pipeline Complete: {int(elapsed // 60)}m {int(elapsed % 60)}s")
    print(f"Downloaded: {download_summary['complete']}, Extracted: {extraction_summary['complete']}, Cleaned: {cleaning_summary['complete']}")
    return {"download": download_summary, "extraction": extraction_summary, "cleaning": cleaning_summary, "total_time_seconds": elapsed}

def get_pipeline_stats() -> Dict[str, Any]:
    """Get current pipeline statistics."""
    download_progress = ProgressTracker("download")
    extract_progress = ProgressTracker("extraction")
    clean_progress = ProgressTracker("cleaning")
    raw_count = len(list(Path(RAW_DATA_DIR).rglob("10k_raw.*")))
    processed_count = len(list(Path(PROCESSED_DATA_DIR).rglob("item_1a.txt")))
    cleaned_count = len(list(Path(CLEANED_DATA_DIR).rglob("cleaned.txt")))
    total_processed_chars = sum(f.stat().st_size for f in Path(PROCESSED_DATA_DIR).rglob("item_1a.txt"))
    total_cleaned_chars = sum(f.stat().st_size for f in Path(CLEANED_DATA_DIR).rglob("cleaned.txt"))
    return {
        "total_sp500_tickers": len(SP500_TICKER_LIST),
        "download": download_progress.get_summary(),
        "extraction": extract_progress.get_summary(),
        "cleaning": clean_progress.get_summary(),
        "files": {"raw": raw_count, "processed": processed_count, "cleaned": cleaned_count},
        "size": {"processed_chars": total_processed_chars, "cleaned_chars": total_cleaned_chars, "processed_mb": round(total_processed_chars / 1024 / 1024, 2), "cleaned_mb": round(total_cleaned_chars / 1024 / 1024, 2)},
    }

def validate_data() -> Dict[str, Any]:
    """Validate data integrity."""
    issues = []
    cleaned_tickers = get_cleaned_tickers()
    for ticker in cleaned_tickers:
        ticker_dir = Path(CLEANED_DATA_DIR) / ticker
        for year_dir in ticker_dir.iterdir():
            if not year_dir.is_dir():
                continue
            clean_file, report_file = year_dir / "cleaned.txt", year_dir / "cleaning_report.json"
            if not clean_file.exists():
                issues.append(f"{ticker}: missing cleaned.txt")
            elif not report_file.exists():
                issues.append(f"{ticker}: missing cleaning_report.json")
            elif clean_file.stat().st_size < 1000:
                issues.append(f"{ticker}: cleaned.txt too small")
    return {"valid": len(issues) == 0, "issues": issues, "checked_tickers": len(cleaned_tickers)}

def print_pipeline_stats():
    """Print formatted pipeline statistics."""
    stats = get_pipeline_stats()
    print("FinSight RAG - Pipeline Statistics")
    print(f"Total tickers: {stats['total_sp500_tickers']}")
    print(f"Downloaded: {stats['download']['complete']}, Extracted: {stats['extraction']['complete']}, Cleaned: {stats['cleaning']['complete']}")
    print(f"Corpus: {stats['size']['processed_mb']:.1f} MB processed, {stats['size']['cleaned_mb']:.1f} MB cleaned")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="FinSight RAG Data Pipeline")
    parser.add_argument("--stage", choices=["download", "extract", "clean", "all"], default="all")
    parser.add_argument("--stats", action="store_true")
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--tickers", nargs="+")
    args = parser.parse_args()
    if args.stats:
        print_pipeline_stats()
    elif args.validate:
        result = validate_data()
        print(f"Validation: {'PASSED' if result['valid'] else 'FAILED'}")
        for issue in result['issues']:
            print(f"  - {issue}")
    elif args.stage == "download":
        run_download_stage(args.tickers)
    elif args.stage == "extract":
        run_extraction_stage(args.tickers)
    elif args.stage == "clean":
        run_cleaning_stage(args.tickers)
    else:
        run_full_pipeline(args.tickers)
