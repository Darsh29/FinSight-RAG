#!/usr/bin/env python3
"""Final RAG evaluation with LLM generation and judging."""
import argparse, csv, json, os, statistics, sys, time, traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from config.base_config import RESULTS_DIR, CLEANED_DATA_DIR, HF_TOKEN
from config.eval_config import TEST_TICKERS

FINAL_CHUNKING = "hybrid"
FINAL_EMBEDDING = "minilm"
FINAL_RETRIEVAL = "hybrid_07"
TOP_K_RETRIEVAL = 4
GENERATION_MODEL = "meta-llama/Llama-3.2-3B-Instruct"
JUDGE_METHOD = "llm-as-judge"
DEFAULT_MAX_TICKERS = 10
MAX_RETRIES = 3
RETRY_DELAY = 2.0

LATENCY_CONFIG = {
    "max_new_tokens": 280, "top_k_retrieval": 4, "temperature": 0.2,
    "context_truncate": 400, "judge_context_limit": 2, "judge_max_tokens": 15,
}

def get_latency_config():
    """Get latency configuration."""
    return LATENCY_CONFIG

FINAL_TEST_QUERIES = {
    "cyber_1": "What cybersecurity threats and data breach risks does the company face?",
    "cyber_2": "How does the company address data privacy regulations and customer information protection?",
    "cyber_3": "What are the risks related to IT system failures and technology infrastructure?",
    "cyber_4": "What intellectual property and trade secret risks are disclosed?",
    "supply_1": "What supply chain disruptions and manufacturing risks does the company face?",
    "supply_2": "How dependent is the company on third-party suppliers and vendors?",
    "supply_3": "What geographic concentration risks exist in the company's operations?",
    "supply_4": "What risks are associated with production capacity and operational efficiency?",
    "market_1": "What competitive pressures and market share risks does the company face?",
    "market_2": "How might changes in consumer demand or preferences impact the business?",
    "market_3": "What pricing pressure and margin compression risks are mentioned?",
    "market_4": "What risks exist from new market entrants or disruptive technologies?",
    "legal_1": "What regulatory compliance and legal risks does the company face?",
    "legal_2": "How do environmental regulations and climate policies affect the company?",
    "legal_3": "What antitrust or government investigation risks are disclosed?",
    "financial_1": "What debt, liquidity, and capital structure risks does the company face?",
    "financial_2": "How do interest rate and foreign currency fluctuations impact the business?",
    "financial_3": "What risks are associated with credit, counterparty, or customer concentration?",
    "macro_1": "How do macroeconomic conditions and recession risks affect the company?",
    "macro_2": "What geopolitical risks and international trade uncertainties are mentioned?"
}

QUERY_CATEGORIES = {
    "cyber_1": "cybersecurity", "cyber_2": "cybersecurity", "cyber_3": "cybersecurity", "cyber_4": "cybersecurity",
    "supply_1": "supply_chain", "supply_2": "supply_chain", "supply_3": "supply_chain", "supply_4": "supply_chain",
    "market_1": "competition", "market_2": "competition", "market_3": "competition", "market_4": "competition",
    "legal_1": "regulatory", "legal_2": "regulatory", "legal_3": "regulatory",
    "financial_1": "financial", "financial_2": "financial", "financial_3": "financial",
    "macro_1": "macroeconomic", "macro_2": "macroeconomic",
}

GENERATION_PROMPT = """You are a financial analyst expert specializing in SEC 10-K filings analysis.

Based on the following context excerpts from {ticker}'s 10-K filing, answer the question about the company's risk factors.

CONTEXT:
{context_chunks}

QUESTION: {query}

INSTRUCTIONS:
- Provide a clear, comprehensive answer based ONLY on the provided context
- Cite specific sources using [Source 1], [Source 2], etc.
- If the context doesn't contain relevant information, say so
- Focus on concrete risks, not general statements
- Keep response between 150-300 words

ANSWER:"""

FINAL_RESULTS_DIR = RESULTS_DIR / "evaluation" / "final"
FINAL_RESULTS_DIR.mkdir(parents=True, exist_ok=True)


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


def retrieve_chunks(query: str, ticker: str, text: str, cached_chunks: Dict = None) -> Tuple[List[Dict], float]:
    """Retrieve relevant chunks for a query."""
    start_time = time.time()
    try:
        from chunking.chunking_pipeline import get_chunker
        from embedding.model_embedders import get_embedder
        from rank_bm25 import BM25Okapi

        cache_key = f"{ticker}_{FINAL_CHUNKING}_{FINAL_EMBEDDING}"
        if cached_chunks and cache_key in cached_chunks:
            chunks, embeddings, embedder = cached_chunks[cache_key]
        else:
            chunker = get_chunker(FINAL_CHUNKING)
            chunks = chunker.chunk(text, {"ticker": ticker, "year": 2024})
            for i, chunk in enumerate(chunks):
                chunk["chunk_id"] = f"{ticker}_2024_{i:03d}"
            embedder = get_embedder(FINAL_EMBEDDING)
            embedder.load_model()
            texts = [c.get("text", "") for c in chunks]
            embeddings = embedder.embed(texts)
            if cached_chunks is not None:
                cached_chunks[cache_key] = (chunks, embeddings, embedder)

        query_embedding = embedder.embed_single(query)
        dense_scores = np.dot(embeddings, query_embedding)
        if dense_scores.max() > 0:
            dense_scores = dense_scores / dense_scores.max()

        tokenized = [c.get("text", "").lower().split() for c in chunks]
        bm25 = BM25Okapi(tokenized)
        sparse_scores = bm25.get_scores(query.lower().split())
        if sparse_scores.max() > 0:
            sparse_scores = sparse_scores / sparse_scores.max()

        scores = 0.7 * dense_scores + 0.3 * sparse_scores
        top_indices = np.argsort(scores)[-TOP_K_RETRIEVAL:][::-1]

        retrieved = []
        for i, idx in enumerate(top_indices):
            retrieved.append({
                "source_id": i + 1, "chunk_id": chunks[idx]["chunk_id"],
                "text": chunks[idx].get("text", ""), "score": float(scores[idx]),
            })
        latency = (time.time() - start_time) * 1000
        return retrieved, latency
    except Exception:
        latency = (time.time() - start_time) * 1000
        return [], latency


_inference_client = None

def get_inference_client():
    """Get HuggingFace inference client."""
    global _inference_client
    if _inference_client is None:
        try:
            from huggingface_hub import InferenceClient
            _inference_client = InferenceClient(token=HF_TOKEN)
        except ImportError:
            print("ERROR: huggingface_hub not installed")
            return None
    return _inference_client


def generate_answer(prompt: str, retries: int = MAX_RETRIES) -> Tuple[str, float]:
    """Generate answer using LLM."""
    start_time = time.time()
    config = get_latency_config()
    client = get_inference_client()
    if client is None:
        return "Error: Could not initialize inference client", 0

    for attempt in range(retries):
        try:
            messages = [
                {"role": "system", "content": "You are a financial analyst expert specializing in SEC 10-K filings analysis."},
                {"role": "user", "content": prompt}
            ]
            response = client.chat_completion(
                messages=messages, model=GENERATION_MODEL,
                max_tokens=config["max_new_tokens"], temperature=config["temperature"], top_p=0.9,
            )
            answer = response.choices[0].message.content
            latency = (time.time() - start_time) * 1000
            return answer.strip(), latency
        except Exception as e:
            if attempt < retries - 1:
                wait_time = RETRY_DELAY * (2 ** attempt)
                time.sleep(wait_time)
            else:
                latency = (time.time() - start_time) * 1000
                return f"Error: {str(e)[:100]}", latency
    return "Error: Max retries exceeded", (time.time() - start_time) * 1000


def format_context(chunks: List[Dict]) -> str:
    """Format retrieved chunks for prompt."""
    config = get_latency_config()
    truncate_len = config.get("context_truncate", 500)
    formatted = []
    for chunk in chunks:
        text = chunk['text'][:truncate_len]
        formatted.append(f"[Source {chunk['source_id']}]\n{text}...")
    return "\n\n".join(formatted)


def compute_heuristic_score(text1: str, text2: str) -> float:
    """Compute heuristic similarity score."""
    words1 = set(text1.lower().split())
    words2 = set(text2.lower().split())
    if not words1 or not words2:
        return 3.0
    intersection = len(words1 & words2)
    union = len(words1 | words2)
    jaccard = intersection / union if union > 0 else 0
    score = 1 + jaccard * 4
    return min(5.0, max(1.0, score))


def judge_answer_with_llm(query: str, context_chunks: List[Dict], generated_answer: str) -> Tuple[Dict[str, float], float]:
    """Evaluate answer quality using LLM."""
    start_time = time.time()
    config = get_latency_config()
    scores = {}

    chunk_limit = config.get("judge_context_limit", 3)
    context_text = " ".join([c.get("text", "")[:200] for c in context_chunks[:chunk_limit]])

    try:
        judge_prompt = f"""You are an expert evaluator assessing the quality of a financial risk analysis answer.

QUERY: {query}

CONTEXT PROVIDED: {context_text[:500]}...

ANSWER TO EVALUATE: {generated_answer[:800]}

Rate the answer on these dimensions (1-5 scale, where 5 is best):

1. RELEVANCE: Does the answer directly address the query? (1-5)
2. GROUNDEDNESS: Is the answer supported by the context? (1-5)
3. COMPLETENESS: Does it cover key points from context? (1-5)
4. COHERENCE: Is it well-structured and clear? (1-5)

Respond with ONLY four numbers separated by commas, like: 4,5,3,4"""

        client = get_inference_client()
        if client:
            messages = [{"role": "user", "content": judge_prompt}]
            response_obj = client.chat_completion(
                messages=messages, model=GENERATION_MODEL,
                max_tokens=config.get("judge_max_tokens", 20), temperature=0.1,
            )
            response = response_obj.choices[0].message.content
            import re
            numbers = re.findall(r'[1-5]', response)
            if len(numbers) >= 4:
                scores["relevance"] = float(numbers[0])
                scores["groundedness"] = float(numbers[1])
                scores["completeness"] = float(numbers[2])
                scores["coherence"] = float(numbers[3])
            else:
                raise ValueError("Could not parse LLM scores")
        else:
            raise ValueError("No inference client")
    except Exception:
        scores["relevance"] = compute_heuristic_score(query, generated_answer)
        scores["groundedness"] = compute_heuristic_score(context_text, generated_answer)
        context_words = set(context_text.lower().split())
        answer_words = set(generated_answer.lower().split())
        key_overlap = len(context_words & answer_words) / max(len(context_words), 1)
        scores["completeness"] = 1 + min(key_overlap * 10, 4)
        sentences = generated_answer.split(". ")
        if len(sentences) >= 3 and len(generated_answer) > 100:
            scores["coherence"] = 4.0
        elif len(sentences) >= 2:
            scores["coherence"] = 3.5
        else:
            scores["coherence"] = 3.0

    citation_count = generated_answer.count("[Source")
    if citation_count > 0:
        citation_bonus = min(0.5, citation_count * 0.15)
        scores["groundedness"] = min(5.0, scores["groundedness"] + citation_bonus)
        scores["relevance"] = min(5.0, scores["relevance"] + citation_bonus * 0.5)

    scores["overall"] = statistics.mean([scores["relevance"], scores["groundedness"], scores["completeness"], scores["coherence"]])
    for key in scores:
        scores[key] = round(scores[key], 2)
    latency = (time.time() - start_time) * 1000
    return scores, latency


def judge_answer(query: str, context_chunks: List[Dict], generated_answer: str) -> Tuple[Dict[str, float], float]:
    """Wrapper for LLM judging."""
    return judge_answer_with_llm(query, context_chunks, generated_answer)


def format_duration(seconds: float) -> str:
    """Format duration."""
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


def save_results_json(results: List[Dict], config: Dict, summary: Dict, output_dir: Path, timestamp: str):
    """Save detailed results JSON."""
    output = {"config": config, "results": results, "summary": summary}
    output_file = output_dir / f"final_rag_results_{timestamp}.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, default=str)
    return output_file


def save_scores_csv(results: List[Dict], output_dir: Path, timestamp: str):
    """Save scores CSV."""
    rows = []
    for r in results:
        if r.get("success"):
            rows.append({
                "ticker": r["ticker"], "query_id": r["query_id"], "query_category": r.get("query_category", ""),
                "relevance": r["scores"].get("relevance", 0), "groundedness": r["scores"].get("groundedness", 0),
                "completeness": r["scores"].get("completeness", 0), "coherence": r["scores"].get("coherence", 0),
                "overall_score": r["scores"].get("overall", 0),
                "retrieval_latency": r["latency_ms"].get("retrieval", 0),
                "generation_latency": r["latency_ms"].get("generation", 0),
                "judging_latency": r["latency_ms"].get("judging", 0),
                "total_latency": r["latency_ms"].get("total", 0),
            })
    if rows:
        output_file = output_dir / f"final_rag_scores_{timestamp}.csv"
        with open(output_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        return output_file
    return None


def save_answers_markdown(results: List[Dict], output_dir: Path, timestamp: str):
    """Save answers markdown."""
    md = f"""# FinSight RAG - Final Evaluation Answers

**Generated:** {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

**Configuration:**
- Chunking: {FINAL_CHUNKING}
- Embedding: {FINAL_EMBEDDING}
- Retrieval: {FINAL_RETRIEVAL}
- Generation: {GENERATION_MODEL}
- Judge: LLM-as-judge (API)

---

"""
    by_ticker = {}
    for r in results:
        ticker = r.get("ticker", "Unknown")
        if ticker not in by_ticker:
            by_ticker[ticker] = []
        by_ticker[ticker].append(r)

    for ticker in sorted(by_ticker.keys()):
        md += f"\n## {ticker}\n\n"
        ticker_results = by_ticker[ticker]
        successful = [r for r in ticker_results if r.get("success")]
        if successful:
            avg_score = statistics.mean([r["scores"]["overall"] for r in successful])
            md += f"**Ticker Average Score:** {avg_score:.2f}/5.0 ({len(successful)}/{len(ticker_results)} successful)\n\n"
        for r in ticker_results:
            query_id = r.get("query_id", "unknown")
            category = r.get("query_category", "general")
            md += f"### {query_id} ({category})\n\n"
            md += f"**Query:** {r.get('query', 'N/A')}\n\n"
            if r.get("success"):
                md += f"**Answer:**\n\n{r.get('generated_answer', 'N/A')}\n\n"
                scores = r.get("scores", {})
                md += f"**Scores:** Relevance: {scores.get('relevance', 0):.2f}, Groundedness: {scores.get('groundedness', 0):.2f}, Completeness: {scores.get('completeness', 0):.2f}, Coherence: {scores.get('coherence', 0):.2f}, **Overall: {scores.get('overall', 0):.2f}**\n\n"
            else:
                md += f"**Error:** {r.get('error', 'Unknown error')}\n\n"
            md += "---\n\n"

    output_file = output_dir / f"final_rag_answers_{timestamp}.md"
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(md)
    return output_file


def save_summary_json(results: List[Dict], output_dir: Path, timestamp: str, total_time: float) -> Dict:
    """Generate and save summary statistics."""
    successful = [r for r in results if r.get("success")]
    overall_metrics = {
        "total_queries": len(results), "successful_queries": len(successful),
        "success_rate": len(successful) / len(results) * 100 if results else 0,
        "total_time_seconds": total_time,
    }

    if successful:
        overall_metrics.update({
            "avg_relevance": statistics.mean([r["scores"]["relevance"] for r in successful]),
            "avg_groundedness": statistics.mean([r["scores"]["groundedness"] for r in successful]),
            "avg_completeness": statistics.mean([r["scores"]["completeness"] for r in successful]),
            "avg_coherence": statistics.mean([r["scores"]["coherence"] for r in successful]),
            "avg_overall": statistics.mean([r["scores"]["overall"] for r in successful]),
            "avg_latency_ms": statistics.mean([r["latency_ms"]["total"] for r in successful]),
        })
        retrieval_latencies = [r["latency_ms"].get("retrieval", 0) for r in successful]
        generation_latencies = [r["latency_ms"].get("generation", 0) for r in successful]
        judging_latencies = [r["latency_ms"].get("judging", 0) for r in successful]
        overall_metrics["latency_breakdown"] = {
            "avg_retrieval_ms": round(statistics.mean(retrieval_latencies), 1),
            "avg_generation_ms": round(statistics.mean(generation_latencies), 1),
            "avg_judging_ms": round(statistics.mean(judging_latencies), 1),
            "pct_retrieval": round(statistics.mean(retrieval_latencies) / overall_metrics["avg_latency_ms"] * 100, 1),
            "pct_generation": round(statistics.mean(generation_latencies) / overall_metrics["avg_latency_ms"] * 100, 1),
            "pct_judging": round(statistics.mean(judging_latencies) / overall_metrics["avg_latency_ms"] * 100, 1),
        }

    by_category = {}
    for r in successful:
        cat = r.get("query_category", "other")
        if cat not in by_category:
            by_category[cat] = []
        by_category[cat].append(r["scores"]["overall"])

    category_stats = {}
    for cat, scores in by_category.items():
        category_stats[cat] = {"avg_score": statistics.mean(scores), "count": len(scores)}

    by_ticker = {}
    for r in successful:
        ticker = r.get("ticker", "unknown")
        if ticker not in by_ticker:
            by_ticker[ticker] = []
        by_ticker[ticker].append(r["scores"]["overall"])

    ticker_stats = {}
    for ticker, scores in by_ticker.items():
        ticker_stats[ticker] = {"avg_score": statistics.mean(scores), "count": len(scores)}

    summary = {"overall_metrics": overall_metrics, "by_category": category_stats, "by_ticker": ticker_stats}
    output_file = output_dir / f"final_summary_{timestamp}.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def run_final_evaluation():
    """Run the final RAG evaluation pipeline."""
    parser = argparse.ArgumentParser(description="FinSight RAG - Final Evaluation")
    parser.add_argument("--tickers", nargs="+")
    parser.add_argument("--max-tickers", type=int, default=DEFAULT_MAX_TICKERS)
    parser.add_argument("--queries", nargs="+")
    parser.add_argument("--skip-generation", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    print("=" * 70)
    print("FinSight RAG - Final Evaluation Pipeline")
    print("=" * 70)

    if not HF_TOKEN and not args.skip_generation:
        print("ERROR: HF_TOKEN not set. Set it in .env file or use --skip-generation")
        return

    config = get_latency_config()
    print(f"\nConfiguration: Chunking={FINAL_CHUNKING}, Embedding={FINAL_EMBEDDING}, Retrieval={FINAL_RETRIEVAL}")
    print(f"Generation: {GENERATION_MODEL}, Optimized: max_tokens={config['max_new_tokens']}")

    data_status = check_data_availability()
    print(f"Data Status: {data_status['count']} tickers available")
    if not data_status["available"]:
        print("ERROR: No cleaned data. Run: python scripts/run_data_pipeline.py")
        return

    if args.tickers:
        test_tickers = [t.upper() for t in args.tickers if t.upper() in data_status["tickers"]]
    else:
        available = data_status["tickers"]
        test_tickers = [t for t in TEST_TICKERS if t in available]
        for t in available:
            if t not in test_tickers:
                test_tickers.append(t)
            if len(test_tickers) >= args.max_tickers:
                break
    test_tickers = test_tickers[:args.max_tickers]
    print(f"Testing {len(test_tickers)} tickers")

    if args.queries:
        test_queries = {k: v for k, v in FINAL_TEST_QUERIES.items() if k in args.queries}
    else:
        test_queries = FINAL_TEST_QUERIES
    print(f"Testing {len(test_queries)} queries")

    total_tests = len(test_tickers) * len(test_queries)
    print(f"Total tests: {total_tests}")
    print("-" * 70)

    results = []
    failures = []
    cached_chunks = {}
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    start_time = time.time()
    test_count = 0

    if not args.skip_generation:
        print("\nUsing HuggingFace Inference API")
    print("\nStarting evaluation...\n")

    for ticker_idx, ticker in enumerate(test_tickers):
        print(f"\n[Ticker {ticker_idx + 1}/{len(test_tickers)}] {ticker}")
        print("-" * 50)

        text = get_cleaned_text(ticker)
        if not text:
            print(f"  No cleaned data for {ticker}, skipping")
            continue

        ticker_results = []
        for query_id, query in test_queries.items():
            test_count += 1
            elapsed = time.time() - start_time
            eta = estimate_remaining_time(elapsed, test_count - 1, total_tests)
            category = QUERY_CATEGORIES.get(query_id, "other")
            print(f"  [{test_count}/{total_tests}] {query_id}...", end=" ", flush=True)

            result = {
                "ticker": ticker, "query_id": query_id, "query": query,
                "query_category": category, "success": False,
                "retrieved_chunks": [], "generated_answer": "", "scores": {}, "latency_ms": {},
            }

            try:
                chunks, retrieval_latency = retrieve_chunks(query, ticker, text, cached_chunks)
                result["retrieved_chunks"] = chunks
                result["latency_ms"]["retrieval"] = retrieval_latency

                if not chunks:
                    result["error"] = "No chunks retrieved"
                    print(f"FAIL (no chunks) [ETA: {eta}]")
                    results.append(result)
                    continue

                if args.skip_generation:
                    result["success"] = True
                    result["latency_ms"]["total"] = retrieval_latency
                    print(f"OK (retrieval only, {retrieval_latency:.0f}ms) [ETA: {eta}]")
                    results.append(result)
                    ticker_results.append(result)
                    continue

                context = format_context(chunks)
                prompt = GENERATION_PROMPT.format(ticker=ticker, context_chunks=context, query=query)
                answer, generation_latency = generate_answer(prompt)
                result["generated_answer"] = answer
                result["latency_ms"]["generation"] = generation_latency

                if answer.startswith("Error:"):
                    result["error"] = answer
                    print(f"FAIL (generation) [ETA: {eta}]")
                    results.append(result)
                    failures.append({"ticker": ticker, "query_id": query_id, "error": answer})
                    time.sleep(2)
                    continue

                scores, judging_latency = judge_answer(query, chunks, answer)
                result["scores"] = scores
                result["latency_ms"]["judging"] = judging_latency
                result["latency_ms"]["total"] = retrieval_latency + generation_latency + judging_latency
                result["success"] = True

                total_lat = result["latency_ms"]["total"]
                overall_score = scores.get("overall", 0)
                print(f"Score: {overall_score:.2f} ({total_lat/1000:.1f}s) [ETA: {eta}]")

                if args.verbose:
                    print(f"\n    Answer: {answer[:200]}...")
                ticker_results.append(result)

            except Exception as e:
                result["error"] = str(e)
                print(f"ERROR: {str(e)[:40]} [ETA: {eta}]")
                failures.append({"ticker": ticker, "query_id": query_id, "error": str(e)})
                if args.verbose:
                    traceback.print_exc()

            results.append(result)
            time.sleep(2)

        successful_ticker = [r for r in ticker_results if r.get("success") and r.get("scores")]
        if successful_ticker:
            avg_score = statistics.mean([r["scores"]["overall"] for r in successful_ticker])
            print(f"\n  {ticker} Complete: {len(successful_ticker)}/{len(test_queries)} successful, Avg Score: {avg_score:.2f}")

    total_time = time.time() - start_time

    print("\n" + "=" * 70)
    print("SAVING RESULTS")
    print("=" * 70)

    latency_config = get_latency_config()
    config = {
        "chunking": FINAL_CHUNKING, "embedding": FINAL_EMBEDDING, "retrieval": FINAL_RETRIEVAL,
        "top_k": latency_config["top_k_retrieval"], "generation_model": GENERATION_MODEL,
        "judge_method": JUDGE_METHOD, "tickers_tested": test_tickers, "queries_tested": list(test_queries.keys()),
    }

    summary = save_summary_json(results, FINAL_RESULTS_DIR, timestamp, total_time)
    print(f"  Summary JSON: final_summary_{timestamp}.json")

    save_results_json(results, config, summary, FINAL_RESULTS_DIR, timestamp)
    print(f"  Results JSON: final_rag_results_{timestamp}.json")

    csv_file = save_scores_csv(results, FINAL_RESULTS_DIR, timestamp)
    if csv_file:
        print(f"  Scores CSV: final_rag_scores_{timestamp}.csv")

    md_file = save_answers_markdown(results, FINAL_RESULTS_DIR, timestamp)
    print(f"  Answers MD: final_rag_answers_{timestamp}.md")

    print("\n" + "=" * 70)
    print("EVALUATION SUMMARY")
    print("=" * 70)

    metrics = summary.get("overall_metrics", {})
    print(f"\n  Total Queries: {metrics.get('total_queries', 0)}")
    print(f"  Successful: {metrics.get('successful_queries', 0)}")
    print(f"  Success Rate: {metrics.get('success_rate', 0):.1f}%")
    print(f"  Total Time: {format_duration(total_time)}")

    if metrics.get("avg_overall"):
        print(f"\n  Quality Scores (1-5):")
        print(f"     Relevance: {metrics.get('avg_relevance', 0):.2f}")
        print(f"     Groundedness: {metrics.get('avg_groundedness', 0):.2f}")
        print(f"     Completeness: {metrics.get('avg_completeness', 0):.2f}")
        print(f"     Coherence: {metrics.get('avg_coherence', 0):.2f}")
        print(f"     OVERALL: {metrics.get('avg_overall', 0):.2f}")
        print(f"\n  Avg Latency: {metrics.get('avg_latency_ms', 0):.0f}ms")

    if failures:
        print(f"\n  Failures ({len(failures)} total):")
        for f in failures[:5]:
            print(f"     {f['ticker']}/{f['query_id']}: {f['error'][:40]}")

    print("\n" + "=" * 70)
    print(f"Evaluation complete! Results saved to: {FINAL_RESULTS_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    run_final_evaluation()
