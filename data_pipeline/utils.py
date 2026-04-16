import json, logging, time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
from config.base_config import PROGRESS_DIR, PROCESSED_DATA_DIR, CLEANED_DATA_DIR, RAW_DATA_DIR, LOGS_DIR

def ensure_directories():
    """Create all required directories."""
    for d in [PROGRESS_DIR, PROCESSED_DATA_DIR, CLEANED_DATA_DIR, RAW_DATA_DIR, LOGS_DIR]:
        Path(d).mkdir(parents=True, exist_ok=True)

class PipelineLogger:
    """Logger for data pipeline."""
    def __init__(self, name: str, log_file: str = None):
        self.logger = logging.getLogger(name)
        self.logger.setLevel(logging.INFO)
        if not self.logger.handlers:
            console = logging.StreamHandler()
            console.setLevel(logging.INFO)
            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            console.setFormatter(formatter)
            self.logger.addHandler(console)
        if log_file:
            Path(LOGS_DIR).mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(Path(LOGS_DIR) / log_file, encoding='utf-8')
            file_handler.setLevel(logging.DEBUG)
            file_handler.setFormatter(formatter)
            self.logger.addHandler(file_handler)

    def info(self, msg: str): self.logger.info(msg)
    def warning(self, msg: str): self.logger.warning(msg)
    def error(self, msg: str): self.logger.error(msg)
    def debug(self, msg: str): self.logger.debug(msg)

class ProgressTracker:
    """Tracks pipeline progress for resume capability."""
    def __init__(self, stage_name: str):
        self.stage_name = stage_name
        self.progress_file = Path(PROGRESS_DIR) / f"{stage_name}_progress.json"
        self.data = self._load()
        self.logger = logging.getLogger(f"progress.{stage_name}")

    def _load(self) -> Dict[str, Any]:
        if self.progress_file.exists():
            try:
                with open(self.progress_file, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
        return {"stage": self.stage_name, "started_at": datetime.utcnow().isoformat() + "Z", "last_updated": datetime.utcnow().isoformat() + "Z", "complete": {}, "failed": {}}

    def save(self):
        self.data["last_updated"] = datetime.utcnow().isoformat() + "Z"
        Path(PROGRESS_DIR).mkdir(parents=True, exist_ok=True)
        with open(self.progress_file, "w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=2)

    def mark_complete(self, ticker: str, metadata: Optional[Dict] = None):
        self.data["complete"][ticker.upper()] = {"timestamp": datetime.utcnow().isoformat() + "Z", **(metadata or {})}
        self.data["failed"].pop(ticker.upper(), None)

    def mark_failed(self, ticker: str, error: str):
        self.data["failed"][ticker.upper()] = {"timestamp": datetime.utcnow().isoformat() + "Z", "error": str(error)[:500]}

    def is_complete(self, ticker: str) -> bool:
        return ticker.upper() in self.data["complete"]

    def get_pending(self, ticker_list: List[str]) -> List[str]:
        complete = set(self.data["complete"].keys())
        return [t for t in ticker_list if t.upper() not in complete]

    def get_complete_tickers(self) -> List[str]:
        return list(self.data["complete"].keys())

    def get_failed_tickers(self) -> List[str]:
        return list(self.data["failed"].keys())

    def get_summary(self) -> Dict[str, Any]:
        return {"stage": self.stage_name, "complete": len(self.data["complete"]), "failed": len(self.data["failed"]), "complete_tickers": list(self.data["complete"].keys()), "failed_tickers": list(self.data["failed"].keys())}

    def reset(self):
        self.data = {"stage": self.stage_name, "started_at": datetime.utcnow().isoformat() + "Z", "last_updated": datetime.utcnow().isoformat() + "Z", "complete": {}, "failed": {}}
        self.save()

def get_processed_tickers() -> List[str]:
    """Get list of tickers with processed Item 1A."""
    tickers = []
    processed_dir = Path(PROCESSED_DATA_DIR)
    if not processed_dir.exists():
        return tickers
    for ticker_dir in processed_dir.iterdir():
        if ticker_dir.is_dir():
            for year_dir in ticker_dir.iterdir():
                if year_dir.is_dir() and (year_dir / "item_1a.txt").exists():
                    tickers.append(ticker_dir.name)
                    break
    return sorted(tickers)

def get_cleaned_tickers() -> List[str]:
    """Get list of tickers with cleaned text."""
    tickers = []
    cleaned_dir = Path(CLEANED_DATA_DIR)
    if not cleaned_dir.exists():
        return tickers
    for ticker_dir in cleaned_dir.iterdir():
        if ticker_dir.is_dir():
            for year_dir in ticker_dir.iterdir():
                if year_dir.is_dir() and (year_dir / "cleaned.txt").exists():
                    tickers.append(ticker_dir.name)
                    break
    return sorted(tickers)

def get_cleaned_text(ticker: str) -> Optional[str]:
    """Get cleaned text for a ticker."""
    ticker = ticker.upper()
    cleaned_dir = Path(CLEANED_DATA_DIR) / ticker
    if not cleaned_dir.exists():
        return None
    year_dirs = sorted([d for d in cleaned_dir.iterdir() if d.is_dir()], reverse=True)
    if not year_dirs:
        return None
    clean_file = year_dirs[0] / "cleaned.txt"
    if not clean_file.exists():
        return None
    with open(clean_file, "r", encoding="utf-8") as f:
        return f.read()

def get_processed_text(ticker: str) -> Optional[str]:
    """Get processed text for a ticker."""
    ticker = ticker.upper()
    processed_dir = Path(PROCESSED_DATA_DIR) / ticker
    if not processed_dir.exists():
        return None
    year_dirs = sorted([d for d in processed_dir.iterdir() if d.is_dir()], reverse=True)
    if not year_dirs:
        return None
    item_file = year_dirs[0] / "item_1a.txt"
    if not item_file.exists():
        return None
    with open(item_file, "r", encoding="utf-8") as f:
        return f.read()

def get_metadata(ticker: str, stage: str = "processed") -> Optional[Dict]:
    """Get metadata for a ticker."""
    ticker = ticker.upper()
    base_dir = Path(CLEANED_DATA_DIR) if stage == "cleaned" else Path(PROCESSED_DATA_DIR)
    meta_file = "cleaning_report.json" if stage == "cleaned" else "metadata.json"
    ticker_dir = base_dir / ticker
    if not ticker_dir.exists():
        return None
    year_dirs = sorted([d for d in ticker_dir.iterdir() if d.is_dir()], reverse=True)
    if not year_dirs:
        return None
    meta_path = year_dirs[0] / meta_file
    if not meta_path.exists():
        return None
    with open(meta_path, "r", encoding="utf-8") as f:
        return json.load(f)

class RateLimiter:
    """Rate limiter for SEC API requests."""
    def __init__(self, min_delay: float = 0.15):
        self.min_delay = min_delay
        self.last_request_time = 0.0

    def wait(self):
        elapsed = time.time() - self.last_request_time
        if elapsed < self.min_delay:
            time.sleep(self.min_delay - elapsed)
        self.last_request_time = time.time()

_rate_limiter = RateLimiter()

def get_rate_limiter() -> RateLimiter:
    """Get the global rate limiter."""
    return _rate_limiter
