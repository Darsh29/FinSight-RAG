import json, logging
from pathlib import Path
from typing import Any, Dict, List, Optional
from config.base_config import CHUNKS_DIR
from config.chunking_config import ACTIVE_STRATEGY, get_strategy_config, list_strategies
from data_pipeline.utils import get_cleaned_text, get_cleaned_tickers
from .base_chunker import BaseChunker
from .fixed_chunker import FixedChunker
from .semantic_chunker import SemanticChunker
from .recursive_chunker import RecursiveChunker
from .hybrid_chunker import HybridChunker

try:
    from tqdm import tqdm
    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False

logger = logging.getLogger(__name__)

def get_chunker(strategy_name: str = None) -> BaseChunker:
    """Get a chunker instance for a strategy."""
    name = strategy_name or ACTIVE_STRATEGY
    config = get_strategy_config(name)
    chunker_type = config.get("type", "fixed")
    if chunker_type == "fixed":
        return FixedChunker(config)
    elif chunker_type == "semantic":
        return SemanticChunker(config)
    elif chunker_type == "recursive":
        return RecursiveChunker(config)
    elif chunker_type == "hybrid":
        return HybridChunker(config)
    raise ValueError(f"Unknown chunker type: {chunker_type}")

def chunk_ticker(ticker: str, strategy: str = None) -> Dict[str, Any]:
    """Chunk a single ticker's document."""
    strategy = strategy or ACTIVE_STRATEGY
    text = get_cleaned_text(ticker)
    if not text:
        return {"success": False, "ticker": ticker, "error": "No cleaned text found"}
    chunker = get_chunker(strategy)
    chunks = chunker.chunk_with_ids(text, ticker.upper(), 2024)
    stats = chunker.get_stats(chunks)
    return {"success": True, "ticker": ticker, "strategy": strategy, "chunks": chunks, "stats": stats}

def save_chunks(ticker: str, chunks: List[Dict], strategy: str):
    """Save chunks to disk."""
    output_dir = Path(CHUNKS_DIR) / strategy
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / f"{ticker.upper()}.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump({"ticker": ticker.upper(), "strategy": strategy, "chunk_count": len(chunks), "chunks": chunks}, f, indent=2)

def load_chunks(ticker: str, strategy: str) -> Optional[List[Dict]]:
    """Load chunks from disk."""
    chunk_file = Path(CHUNKS_DIR) / strategy / f"{ticker.upper()}.json"
    if not chunk_file.exists():
        return None
    with open(chunk_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data.get("chunks", [])

def run_chunking(strategy: str = None, tickers: List[str] = None) -> Dict[str, Any]:
    """Run chunking for all tickers with a strategy."""
    strategy = strategy or ACTIVE_STRATEGY
    tickers = tickers or get_cleaned_tickers()
    logger.info(f"Chunking: {strategy}, {len(tickers)} tickers")
    results = []
    iterator = tqdm(tickers, desc=f"Chunking ({strategy})") if TQDM_AVAILABLE else tickers
    for ticker in iterator:
        result = chunk_ticker(ticker, strategy)
        if result["success"]:
            save_chunks(ticker, result["chunks"], strategy)
            results.append(result["stats"])
        else:
            logger.warning(f"Failed: {ticker}")
    valid_results = [r for r in results if r.get("count", 0) > 0]
    if valid_results:
        total_chunks = sum(r["count"] for r in valid_results)
        avg_size = sum(r.get("avg_size", 0) for r in valid_results) / len(valid_results)
        return {"strategy": strategy, "tickers_processed": len(valid_results), "total_chunks": total_chunks, "avg_chunk_size": avg_size, "success": True}
    return {"success": False, "error": "No tickers processed"}

def run_all_strategies(tickers: List[str] = None) -> Dict[str, Any]:
    """Run all chunking strategies."""
    tickers = tickers or get_cleaned_tickers()
    results = {}
    for strategy in list_strategies():
        logger.info(f"Strategy: {strategy}")
        result = run_chunking(strategy, tickers)
        results[strategy] = result
    return results

def compare_strategies(tickers: List[str] = None) -> Dict[str, Any]:
    """Compare all strategies on the same tickers."""
    tickers = tickers or get_cleaned_tickers()[:10]
    comparison = {}
    for strategy in list_strategies():
        stats_list = []
        for ticker in tickers:
            result = chunk_ticker(ticker, strategy)
            if result["success"]:
                stats_list.append(result["stats"])
        if stats_list:
            comparison[strategy] = {
                "avg_chunk_count": sum(s["count"] for s in stats_list) / len(stats_list),
                "avg_chunk_size": sum(s["avg_size"] for s in stats_list) / len(stats_list),
                "min_size": min(s["min_size"] for s in stats_list),
                "max_size": max(s["max_size"] for s in stats_list),
            }
    return comparison
