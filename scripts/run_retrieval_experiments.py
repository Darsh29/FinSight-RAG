#!/usr/bin/env python3
import sys, argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from retrieval import retrieve
from retrieval.retrieval_pipeline import compare_strategies
from config.retrieval_config import ACTIVE_RETRIEVAL, list_retrieval_strategies

def main():
    parser = argparse.ArgumentParser(description="Retrieval Experiments")
    parser.add_argument("--query", required=True)
    parser.add_argument("--strategy")
    parser.add_argument("--ticker")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()

    if args.list:
        print("Available strategies:")
        for s in list_retrieval_strategies():
            print(f"{'* ' if s == ACTIVE_RETRIEVAL else '  '}{s}")
        return

    if args.compare:
        print(f"Comparing: '{args.query}'")
        results = compare_strategies(args.query, args.ticker)
        for strategy, chunks in results.items():
            print(f"{strategy}: {len(chunks)} results")
            for i, chunk in enumerate(chunks[:3]):
                print(f"  {i+1}. [{chunk.get('score', 0):.3f}] {chunk['text'][:80]}...")
    else:
        strategy = args.strategy or ACTIVE_RETRIEVAL
        print(f"Query: '{args.query}', Strategy: {strategy}")
        results = retrieve(args.query, strategy=strategy, ticker=args.ticker, top_k=args.top_k)
        print(f"Results: {len(results)}")
        for i, chunk in enumerate(results):
            print(f"[{i+1}] {chunk.get('score', 0):.4f} - {chunk['text'][:150]}...")

if __name__ == "__main__":
    main()
