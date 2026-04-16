#!/usr/bin/env python3
import sys, argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from chunking import run_chunking, run_all_strategies, compare_strategies
from chunking.chunking_analysis import print_strategy_comparison
from config.chunking_config import ACTIVE_STRATEGY, list_strategies

def main():
    parser = argparse.ArgumentParser(description="Chunking Experiments")
    parser.add_argument("--strategy")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--tickers", nargs="+")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()

    if args.list:
        print("Available strategies:")
        for s in list_strategies():
            print(f"{'* ' if s == ACTIVE_STRATEGY else '  '}{s}")
        return

    if args.compare:
        print("Comparing strategies...")
        print_strategy_comparison(compare_strategies(args.tickers))
    elif args.all:
        print("Running all strategies...")
        results = run_all_strategies(args.tickers)
        print("Results:")
        for strategy, result in results.items():
            print(f"  {strategy}: {result.get('total_chunks', 0)} chunks")
    else:
        strategy = args.strategy or ACTIVE_STRATEGY
        print(f"Running: {strategy}")
        result = run_chunking(strategy, args.tickers)
        print(f"Result: {result.get('total_chunks', 0)} chunks")

if __name__ == "__main__":
    main()
