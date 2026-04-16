import json, statistics
from pathlib import Path
from typing import Any, Dict, List
from config.base_config import CHUNKS_DIR, CHUNKING_RESULTS_DIR

def compute_chunk_stats(chunks: List[Dict]) -> Dict[str, Any]:
    """Compute detailed statistics for chunks."""
    if not chunks:
        return {"count": 0}
    sizes = [len(c.get("text", "")) for c in chunks]
    stats = {
        "count": len(chunks),
        "total_chars": sum(sizes),
        "avg_size": statistics.mean(sizes),
        "median_size": statistics.median(sizes),
        "min_size": min(sizes),
        "max_size": max(sizes),
        "std_dev": statistics.stdev(sizes) if len(sizes) > 1 else 0,
    }
    size_buckets = {"tiny_0_200": 0, "small_200_500": 0, "medium_500_1000": 0, "large_1000_1500": 0, "xlarge_1500_plus": 0}
    for size in sizes:
        if size < 200:
            size_buckets["tiny_0_200"] += 1
        elif size < 500:
            size_buckets["small_200_500"] += 1
        elif size < 1000:
            size_buckets["medium_500_1000"] += 1
        elif size < 1500:
            size_buckets["large_1000_1500"] += 1
        else:
            size_buckets["xlarge_1500_plus"] += 1
    stats["size_distribution"] = size_buckets
    categories = {}
    for chunk in chunks:
        cat = chunk.get("risk_category", "unknown")
        categories[cat] = categories.get(cat, 0) + 1
    stats["risk_categories"] = categories
    return stats

def analyze_strategy(strategy: str) -> Dict[str, Any]:
    """Analyze results for a chunking strategy."""
    strategy_dir = Path(CHUNKS_DIR) / strategy
    if not strategy_dir.exists():
        return {"error": f"No chunks found for strategy: {strategy}"}
    all_stats = []
    all_chunks = []
    for chunk_file in strategy_dir.glob("*.json"):
        with open(chunk_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        chunks = data.get("chunks", [])
        all_chunks.extend(chunks)
        stats = compute_chunk_stats(chunks)
        stats["ticker"] = data.get("ticker")
        all_stats.append(stats)
    if not all_stats:
        return {"error": "No chunk files found"}
    return {
        "strategy": strategy,
        "tickers_analyzed": len(all_stats),
        "total_chunks": sum(s["count"] for s in all_stats),
        "overall_stats": compute_chunk_stats(all_chunks),
        "per_ticker_stats": all_stats,
    }

def analyze_chunking_results() -> Dict[str, Any]:
    """Analyze all chunking results."""
    results = {}
    for strategy_dir in Path(CHUNKS_DIR).iterdir():
        if strategy_dir.is_dir():
            results[strategy_dir.name] = analyze_strategy(strategy_dir.name)
    return results

def save_analysis(analysis: Dict, filename: str = "chunking_analysis.json"):
    """Save analysis results."""
    output_file = Path(CHUNKING_RESULTS_DIR) / filename
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(analysis, f, indent=2)
    return str(output_file)

def print_strategy_comparison(comparison: Dict):
    """Print formatted comparison of strategies."""
    print("Chunking Strategy Comparison")
    header = f"{'Strategy':<20} {'Avg Count':>12} {'Avg Size':>12} {'Min':>8} {'Max':>8}"
    print(header)
    for strategy, stats in comparison.items():
        print(f"{strategy:<20} {stats['avg_chunk_count']:>12.1f} {stats['avg_chunk_size']:>12.0f} {stats['min_size']:>8} {stats['max_size']:>8}")
