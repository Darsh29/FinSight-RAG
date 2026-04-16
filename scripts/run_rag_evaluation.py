#!/usr/bin/env python3
import sys, argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from rag import run_rag, compute_metrics
from rag.rag_pipeline import save_result
from config.rag_config import ACTIVE_LLM, list_llm_models

def main():
    parser = argparse.ArgumentParser(description="RAG Evaluation")
    parser.add_argument("--ticker")
    parser.add_argument("--tickers")
    parser.add_argument("--model")
    parser.add_argument("--query")
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--list-models", action="store_true")
    args = parser.parse_args()

    if args.list_models:
        print("Available models:")
        for m in list_llm_models():
            print(f"{'* ' if m == ACTIVE_LLM else '  '}{m}")
        return

    if not args.ticker and not args.tickers:
        print("Specify --ticker or --tickers")
        return

    tickers = [args.ticker] if args.ticker else [t.strip() for t in args.tickers.split(",")]
    model = args.model or ACTIVE_LLM

    print(f"RAG Evaluation - Model: {model}, Tickers: {', '.join(tickers)}")
    results = []

    for ticker in tickers:
        print(f"[{ticker}] Processing...")
        result = run_rag(ticker=ticker, query_type="specific_query" if args.query else "risk_summary", query=args.query, llm_model=model)
        if result.get("success"):
            metrics = compute_metrics(result)
            print(f"[{ticker}] Latency: {metrics['latency_seconds']:.1f}s, Coverage: {metrics['citation_coverage']:.0f}%")
            if args.save:
                print(f"[{ticker}] Saved: {save_result(result)}")
            results.append(result)
        else:
            print(f"[{ticker}] Error: {result.get('error')}")

    if len(results) > 1:
        from rag.evaluator import aggregate_metrics
        agg = aggregate_metrics(results)
        print(f"Summary: {agg.get('count', 0)}/{len(tickers)} success, Avg latency: {agg.get('avg_latency', 0):.1f}s, Avg coverage: {agg.get('avg_citation_coverage', 0):.0f}%")

if __name__ == "__main__":
    main()
