#!/usr/bin/env python3
"""Focused evaluation on top strategy combinations."""
import argparse, csv, json, statistics, sys, time, traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from config.base_config import RESULTS_DIR, CLEANED_DATA_DIR
from config.eval_config import TEST_TICKERS

FOCUSED_COMBINATIONS: List[Tuple[str, str, str]] = [
    ("hybrid", "bge", "hybrid_07"),
    ("recursive", "bge", "hybrid_07"),
    ("semantic", "bge", "hybrid_05"),
    ("hybrid", "minilm", "hybrid_07"),
    ("fixed_1000", "bge", "dense_only"),
    ("recursive", "bge", "dense_only"),
    ("hybrid", "bge", "sparse_only"),
]

FOCUSED_QUERIES: List[str] = [
    "What are the main cybersecurity and data privacy risks?",
    "What supply chain and manufacturing risks does the company face?",
    "What are the competitive and market risks?",
    "What regulatory and compliance risks are mentioned?",
]

STRATEGY_NOTES: Dict[str, str] = {
    "hybrid_bge_hybrid_07": "Best Overall - Recommended for production",
    "recursive_bge_hybrid_07": "Strong Alternative - Good for structured docs",
    "semantic_bge_hybrid_05": "Section-Aware - Best for navigating by headers",
    "hybrid_minilm_hybrid_07": "Fastest Embedding - Good speed/quality tradeoff",
    "fixed_1000_bge_dense_only": "Simple Baseline - Easy to understand",
    "recursive_bge_dense_only": "Pure Semantic - Best for concept matching",
    "hybrid_bge_sparse_only": "Keyword Focus - Best for exact term matching",
}

DEFAULT_MAX_TICKERS = 20
TOP_K = 5
EVAL_RESULTS_DIR = RESULTS_DIR / "evaluation"
EVAL_RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def check_data_availability() -> Dict[str, Any]:
    """Check available cleaned data."""
    cleaned_dir = Path(CLEANED_DATA_DIR)
    if not cleaned_dir.exists():
        return {"available": False, "count": 0, "tickers": []}
    tickers = []
    for ticker_dir in cleaned_dir.iterdir():
        if ticker_dir.is_dir():
            for year_dir in ticker_dir.iterdir():
                if year_dir.is_dir():
                    if (year_dir / "item_1a_cleaned.txt").exists() or (year_dir / "cleaned.txt").exists():
                        tickers.append(ticker_dir.name)
                        break
    return {"available": len(tickers) > 0, "count": len(tickers), "tickers": sorted(tickers)}


def get_cleaned_text(ticker: str) -> Optional[str]:
    """Get cleaned text for a ticker."""
    ticker_dir = Path(CLEANED_DATA_DIR) / ticker.upper()
    if not ticker_dir.exists():
        return None
    for year_dir in sorted(ticker_dir.iterdir(), reverse=True):
        if year_dir.is_dir():
            for filename in ["item_1a_cleaned.txt", "cleaned.txt"]:
                clean_file = year_dir / filename
                if clean_file.exists():
                    return clean_file.read_text(encoding="utf-8")
    return None


def evaluate_chunking(text: str, ticker: str, strategy: str) -> Dict[str, Any]:
    """Evaluate chunking strategy."""
    start_time = time.time()
    try:
        from chunking.chunking_pipeline import get_chunker
        chunker = get_chunker(strategy)
        chunks = chunker.chunk(text, {"ticker": ticker, "year": 2024})
        for i, chunk in enumerate(chunks):
            chunk["chunk_id"] = f"{ticker}_2024_{i:03d}"
        elapsed = time.time() - start_time
        sizes = [len(c.get("text", "")) for c in chunks]
        return {
            "success": True, "chunk_count": len(chunks), "total_chars": sum(sizes),
            "avg_size": statistics.mean(sizes) if sizes else 0,
            "min_size": min(sizes) if sizes else 0, "max_size": max(sizes) if sizes else 0,
            "latency_ms": elapsed * 1000, "chunks": chunks,
        }
    except Exception as e:
        return {"success": False, "error": str(e), "latency_ms": (time.time() - start_time) * 1000, "chunks": []}


def evaluate_embedding(chunks: List[Dict], model: str) -> Dict[str, Any]:
    """Evaluate embedding model."""
    if not chunks:
        return {"success": False, "error": "No chunks to embed", "embeddings": None}
    start_time = time.time()
    try:
        from embedding.model_embedders import get_embedder
        embedder = get_embedder(model)
        embedder.load_model()
        texts = [c.get("text", "") for c in chunks]
        embed_start = time.time()
        embeddings = embedder.embed(texts)
        embed_time = time.time() - embed_start
        return {
            "success": True, "dimension": embeddings.shape[1] if len(embeddings.shape) > 1 else 0,
            "model_load_ms": (embed_start - start_time) * 1000,
            "embedding_ms": embed_time * 1000, "ms_per_chunk": (embed_time * 1000) / len(chunks),
            "embeddings": embeddings, "embedder": embedder,
        }
    except Exception as e:
        return {"success": False, "error": str(e), "embeddings": None}


def evaluate_retrieval(query: str, chunks: List[Dict], embeddings, embedder, strategy: str) -> Dict[str, Any]:
    """Evaluate retrieval strategy."""
    if embeddings is None or not chunks:
        return {"success": False, "error": "No embeddings", "results": []}
    start_time = time.time()
    try:
        import numpy as np
        query_embedding = embedder.embed_single(query)
        if strategy == "sparse_only":
            from rank_bm25 import BM25Okapi
            tokenized = [c.get("text", "").lower().split() for c in chunks]
            bm25 = BM25Okapi(tokenized)
            scores = bm25.get_scores(query.lower().split())
            retrieval_type = "sparse"
        elif strategy.startswith("hybrid"):
            from rank_bm25 import BM25Okapi
            alpha = float(strategy.split("_")[1]) / 100 if "_" in strategy else 0.5
            dense_scores = np.dot(embeddings, query_embedding)
            tokenized = [c.get("text", "").lower().split() for c in chunks]
            bm25 = BM25Okapi(tokenized)
            sparse_scores = bm25.get_scores(query.lower().split())
            if dense_scores.max() > 0:
                dense_scores = dense_scores / dense_scores.max()
            if sparse_scores.max() > 0:
                sparse_scores = sparse_scores / sparse_scores.max()
            scores = alpha * dense_scores + (1 - alpha) * sparse_scores
            retrieval_type = "hybrid"
        else:
            scores = np.dot(embeddings, query_embedding)
            retrieval_type = "dense"
        top_indices = np.argsort(scores)[-TOP_K:][::-1]
        results = [{"chunk_id": chunks[i]["chunk_id"], "score": float(scores[i]), "text_preview": chunks[i].get("text", "")[:100]} for i in top_indices]
        elapsed = time.time() - start_time
        return {
            "success": True, "retrieval_type": retrieval_type, "top_k": len(results),
            "latency_ms": elapsed * 1000,
            "avg_score": statistics.mean([r["score"] for r in results]) if results else 0,
            "max_score": max([r["score"] for r in results]) if results else 0, "results": results,
        }
    except Exception as e:
        return {"success": False, "error": str(e), "latency_ms": (time.time() - start_time) * 1000, "results": []}


def run_single_evaluation(ticker: str, text: str, chunking: str, embedding: str, retrieval: str, queries: List[str]) -> Dict[str, Any]:
    """Run evaluation for one strategy combination."""
    result = {
        "ticker": ticker, "chunking_strategy": chunking, "embedding_model": embedding,
        "retrieval_strategy": retrieval, "timestamp": datetime.now(timezone.utc).isoformat(), "success": False,
    }
    chunk_result = evaluate_chunking(text, ticker, chunking)
    result["chunking_metrics"] = {
        "success": chunk_result["success"], "chunk_count": chunk_result.get("chunk_count", 0),
        "avg_chunk_size": chunk_result.get("avg_size", 0), "min_chunk_size": chunk_result.get("min_size", 0),
        "max_chunk_size": chunk_result.get("max_size", 0), "latency_ms": chunk_result.get("latency_ms", 0),
    }
    if not chunk_result["success"]:
        result["error"] = f"Chunking failed: {chunk_result.get('error')}"
        return result
    chunks = chunk_result["chunks"]
    embed_result = evaluate_embedding(chunks, embedding)
    result["embedding_metrics"] = {
        "success": embed_result["success"], "dimension": embed_result.get("dimension", 0),
        "model_load_ms": embed_result.get("model_load_ms", 0), "embedding_ms": embed_result.get("embedding_ms", 0),
        "ms_per_chunk": embed_result.get("ms_per_chunk", 0),
    }
    if not embed_result["success"]:
        result["error"] = f"Embedding failed: {embed_result.get('error')}"
        return result
    embeddings, embedder = embed_result["embeddings"], embed_result["embedder"]
    retrieval_metrics = []
    for query in queries:
        ret_result = evaluate_retrieval(query, chunks, embeddings, embedder, retrieval)
        retrieval_metrics.append({
            "query": query, "success": ret_result["success"],
            "latency_ms": ret_result.get("latency_ms", 0),
            "avg_score": ret_result.get("avg_score", 0), "max_score": ret_result.get("max_score", 0),
        })
    successful = [m for m in retrieval_metrics if m["success"]]
    result["retrieval_metrics"] = {
        "queries_tested": len(queries), "queries_successful": len(successful),
        "avg_latency_ms": statistics.mean([m["latency_ms"] for m in successful]) if successful else 0,
        "avg_score": statistics.mean([m["avg_score"] for m in successful]) if successful else 0,
        "max_score": max([m["max_score"] for m in successful]) if successful else 0, "per_query": retrieval_metrics,
    }
    result["overall_metrics"] = {
        "total_latency_ms": result["chunking_metrics"]["latency_ms"] + result["embedding_metrics"]["embedding_ms"] + result["retrieval_metrics"]["avg_latency_ms"],
        "chunk_count": result["chunking_metrics"]["chunk_count"],
        "retrieval_score": result["retrieval_metrics"]["avg_score"],
    }
    result["success"] = True
    return result


def format_duration(seconds: float) -> str:
    """Format duration in human-readable form."""
    if seconds < 60:
        return f"{seconds:.0f}s"
    elif seconds < 3600:
        return f"{seconds/60:.1f}m"
    return f"{seconds/3600:.1f}h"


def estimate_remaining_time(elapsed: float, completed: int, total: int) -> str:
    """Estimate remaining time."""
    if completed == 0:
        return "calculating..."
    rate = elapsed / completed
    remaining = (total - completed) * rate
    return format_duration(remaining)


def run_focused_evaluation():
    """Run focused evaluation on top strategies."""
    parser = argparse.ArgumentParser(description="FinSight RAG - Focused Evaluation Pipeline")
    parser.add_argument("--max-tickers", type=int, default=DEFAULT_MAX_TICKERS)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    output_dir = Path(args.output_dir) if args.output_dir else EVAL_RESULTS_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("FinSight RAG - Focused Strategy Evaluation")
    print("=" * 70)
    print(f"Testing {len(FOCUSED_COMBINATIONS)} strategy combinations with {len(FOCUSED_QUERIES)} queries")

    data_status = check_data_availability()
    print(f"Data Status: {data_status['count']} tickers available")
    if not data_status["available"]:
        print("ERROR: No cleaned data. Run: python scripts/run_data_pipeline.py")
        return

    available = data_status["tickers"]
    test_tickers = [t for t in TEST_TICKERS if t in available]
    for t in available:
        if t not in test_tickers:
            test_tickers.append(t)
        if len(test_tickers) >= args.max_tickers:
            break
    test_tickers = test_tickers[:args.max_tickers]
    print(f"Testing {len(test_tickers)} tickers")

    total_tests = len(FOCUSED_COMBINATIONS) * len(test_tickers)
    print(f"Total Tests: {total_tests}")
    print("-" * 70)

    all_results: List[Dict] = []
    strategy_metrics: List[Dict] = []
    failed_tests: List[Dict] = []
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    start_time = time.time()
    test_count = 0

    for combo_idx, (chunking, embedding, retrieval) in enumerate(FOCUSED_COMBINATIONS):
        strategy_key = f"{chunking}_{embedding}_{retrieval}"
        combo_num = combo_idx + 1
        print(f"\n[{combo_num}/{len(FOCUSED_COMBINATIONS)}] {strategy_key}")
        print("-" * 50)

        strategy_results = []
        combo_start_time = time.time()

        for ticker_idx, ticker in enumerate(test_tickers):
            test_count += 1
            elapsed = time.time() - start_time
            eta = estimate_remaining_time(elapsed, test_count - 1, total_tests)
            print(f"  [{test_count}/{total_tests}] {ticker}...", end=" ", flush=True)

            text = get_cleaned_text(ticker)
            if not text:
                print("SKIP (no data)")
                failed_tests.append({"ticker": ticker, "strategy": strategy_key, "error": "No cleaned data available"})
                continue

            try:
                result = run_single_evaluation(ticker, text, chunking, embedding, retrieval, FOCUSED_QUERIES)
                strategy_results.append(result)
                all_results.append(result)

                if result["success"]:
                    score = result["overall_metrics"]["retrieval_score"]
                    latency = result["overall_metrics"]["total_latency_ms"]
                    print(f"OK (score={score:.4f}, {latency:.0f}ms) [ETA: {eta}]")
                    if args.verbose:
                        for qm in result["retrieval_metrics"]["per_query"]:
                            status = "OK" if qm["success"] else "FAIL"
                            print(f"      {status} {qm['query'][:40]}... -> {qm['avg_score']:.4f}")
                else:
                    error = result.get('error', 'unknown')[:40]
                    print(f"FAIL: {error}")
                    failed_tests.append({"ticker": ticker, "strategy": strategy_key, "error": result.get('error', 'unknown')})
            except Exception as e:
                print(f"ERROR: {str(e)[:40]}")
                failed_tests.append({"ticker": ticker, "strategy": strategy_key, "error": str(e)})
                if args.verbose:
                    traceback.print_exc()

        successful = [r for r in strategy_results if r["success"]]
        combo_elapsed = time.time() - combo_start_time

        if successful:
            metrics = {
                "strategy_key": strategy_key, "chunking": chunking, "embedding": embedding, "retrieval": retrieval,
                "tickers_tested": len(strategy_results), "tickers_successful": len(successful),
                "success_rate": len(successful) / len(strategy_results) * 100 if strategy_results else 0,
                "avg_chunk_count": statistics.mean([r["chunking_metrics"]["chunk_count"] for r in successful]),
                "avg_chunk_size": statistics.mean([r["chunking_metrics"]["avg_chunk_size"] for r in successful]),
                "avg_retrieval_score": statistics.mean([r["overall_metrics"]["retrieval_score"] for r in successful]),
                "max_retrieval_score": max([r["overall_metrics"]["retrieval_score"] for r in successful]),
                "avg_total_latency_ms": statistics.mean([r["overall_metrics"]["total_latency_ms"] for r in successful]),
                "avg_chunking_latency_ms": statistics.mean([r["chunking_metrics"]["latency_ms"] for r in successful]),
                "avg_embedding_latency_ms": statistics.mean([r["embedding_metrics"]["embedding_ms"] for r in successful]),
                "avg_retrieval_latency_ms": statistics.mean([r["retrieval_metrics"]["avg_latency_ms"] for r in successful]),
            }
            strategy_metrics.append(metrics)
            print(f"\n  Strategy Complete: {len(successful)}/{len(strategy_results)} successful")
            print(f"    Avg Score: {metrics['avg_retrieval_score']:.4f} | Avg Latency: {metrics['avg_total_latency_ms']:.0f}ms | Time: {combo_elapsed:.1f}s")
        else:
            print(f"\n  Strategy Failed: No successful evaluations")

    total_elapsed = time.time() - start_time

    print("\n" + "=" * 70)
    print("SAVING RESULTS")
    print("=" * 70)

    csv_file = output_dir / f"focused_strategy_comparison_{timestamp}.csv"
    if strategy_metrics:
        fieldnames = list(strategy_metrics[0].keys())
        with open(csv_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(strategy_metrics)
        print(f"  Strategy comparison CSV: {csv_file}")

    detail_file = output_dir / f"focused_detailed_results_{timestamp}.json"
    with open(detail_file, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"  Detailed results JSON: {detail_file}")

    query_csv = output_dir / f"focused_per_query_{timestamp}.csv"
    query_rows = []
    for result in all_results:
        if result["success"]:
            for qm in result["retrieval_metrics"]["per_query"]:
                query_rows.append({
                    "ticker": result["ticker"], "chunking": result["chunking_strategy"],
                    "embedding": result["embedding_model"], "retrieval": result["retrieval_strategy"],
                    "query": qm["query"][:50], "success": qm["success"],
                    "latency_ms": round(qm["latency_ms"], 2),
                    "avg_score": round(qm["avg_score"], 4), "max_score": round(qm["max_score"], 4),
                })
    if query_rows:
        with open(query_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(query_rows[0].keys()))
            writer.writeheader()
            writer.writerows(query_rows)
        print(f"  Per-query CSV: {query_csv}")

    if strategy_metrics:
        by_score = sorted(strategy_metrics, key=lambda x: x["avg_retrieval_score"], reverse=True)
        by_latency = sorted(strategy_metrics, key=lambda x: x["avg_total_latency_ms"])
        comparison = {
            "timestamp": timestamp, "total_time_seconds": round(total_elapsed, 2),
            "total_tests": total_tests, "successful_tests": len([r for r in all_results if r["success"]]),
            "failed_tests": len(failed_tests),
            "config": {
                "combinations_tested": len(FOCUSED_COMBINATIONS), "tickers_tested": len(test_tickers),
                "queries_tested": len(FOCUSED_QUERIES), "tickers": test_tickers, "queries": FOCUSED_QUERIES,
                "combinations": [f"{c}_{e}_{r}" for c, e, r in FOCUSED_COMBINATIONS],
            },
            "best_by_score": by_score[0] if by_score else None,
            "best_by_latency": by_latency[0] if by_latency else None,
            "rankings": by_score, "failures": failed_tests[:20] if failed_tests else [],
        }
        comparison_file = output_dir / f"focused_final_comparison_{timestamp}.json"
        with open(comparison_file, "w", encoding="utf-8") as f:
            json.dump(comparison, f, indent=2)
        print(f"  Final comparison JSON: {comparison_file}")

    print("\n" + "=" * 70)
    print("RESULTS SUMMARY")
    print("=" * 70)

    if strategy_metrics:
        by_score = sorted(strategy_metrics, key=lambda x: x["avg_retrieval_score"], reverse=True)
        by_latency = sorted(strategy_metrics, key=lambda x: x["avg_total_latency_ms"])
        best_score_key = by_score[0]["strategy_key"] if by_score else None
        fastest_key = by_latency[0]["strategy_key"] if by_latency else None

        print(f"\n{'Rank':<5} {'Strategy':<30} {'Score':>8} {'Latency':>10} {'Success':>8} {'Recommendation'}")
        print("-" * 90)
        for i, s in enumerate(by_score, 1):
            key = s["strategy_key"]
            name = f"{s['chunking'][:8]}/{s['embedding'][:6]}/{s['retrieval'][:10]}"
            note = ""
            if key == best_score_key and key == fastest_key:
                note = "Best Overall + Fastest"
            elif key == best_score_key:
                note = "Best Overall"
            elif key == fastest_key:
                note = "Fastest"
            print(f"{i:<5} {name:<30} {s['avg_retrieval_score']:>8.4f} {s['avg_total_latency_ms']:>8.0f}ms {s['success_rate']:>7.1f}% {note}")

        best = by_score[0]
        print("\n" + "=" * 70)
        print("BEST STRATEGY (by retrieval score)")
        print("=" * 70)
        print(f"  Chunking: {best['chunking']}")
        print(f"  Embedding: {best['embedding']}")
        print(f"  Retrieval: {best['retrieval']}")
        print(f"  Avg Score: {best['avg_retrieval_score']:.4f}")
        print(f"  Avg Latency: {best['avg_total_latency_ms']:.0f}ms")

    if failed_tests:
        print(f"\nFAILURES ({len(failed_tests)} total)")
        print("-" * 70)
        error_counts: Dict[str, int] = {}
        for f in failed_tests:
            error = f["error"][:50] if f["error"] else "Unknown"
            error_counts[error] = error_counts.get(error, 0) + 1
        for error, count in sorted(error_counts.items(), key=lambda x: -x[1])[:5]:
            print(f"  {count}x: {error}")

    print("\n" + "=" * 70)
    print(f"Total evaluation time: {format_duration(total_elapsed)}")
    print(f"Average time per test: {total_elapsed/total_tests:.2f}s")
    print("=" * 70)


if __name__ == "__main__":
    run_focused_evaluation()
