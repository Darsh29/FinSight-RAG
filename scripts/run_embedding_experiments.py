#!/usr/bin/env python3
import sys, argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from embedding import run_embedding, run_all_models, get_embedding_stats
from config.embedding_config import ACTIVE_EMBEDDING, list_embedding_models
from config.chunking_config import ACTIVE_STRATEGY

def main():
    parser = argparse.ArgumentParser(description="Embedding Experiments")
    parser.add_argument("--model")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--chunking")
    parser.add_argument("--tickers", nargs="+")
    parser.add_argument("--stats", action="store_true")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()

    if args.list:
        print("Available models:")
        for m in list_embedding_models():
            print(f"{'* ' if m == ACTIVE_EMBEDDING else '  '}{m}")
        return

    if args.stats:
        model = args.model or ACTIVE_EMBEDDING
        strategy = args.chunking or ACTIVE_STRATEGY
        stats = get_embedding_stats(model, strategy)
        print(f"Stats ({model}, {strategy}): {stats.get('count', 0)} chunks, {stats.get('unique_tickers', 0)} tickers")
        return

    if args.all:
        print("Running all models...")
        results = run_all_models(args.chunking, args.tickers)
        print("Results:")
        for model, result in results.items():
            print(f"  {model}: {result.get('total_chunks', 0)} chunks")
    else:
        model = args.model or ACTIVE_EMBEDDING
        strategy = args.chunking or ACTIVE_STRATEGY
        print(f"Running: {model}, {strategy}")
        result = run_embedding(model, strategy, args.tickers)
        print(f"Result: {result.get('total_chunks', 0)} chunks, store: {result.get('store_count', 0)}")

if __name__ == "__main__":
    main()
