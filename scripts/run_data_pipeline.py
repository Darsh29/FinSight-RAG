#!/usr/bin/env python3
import sys, argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from data_pipeline import run_full_pipeline, run_download_stage, run_extraction_stage, run_cleaning_stage, validate_data
from data_pipeline.pipeline import print_pipeline_stats

def main():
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
        print(f"Checked: {result['checked_tickers']} tickers")
        for issue in result['issues'][:10]:
            print(f"  - {issue}")
    elif args.stage == "download":
        run_download_stage(args.tickers)
    elif args.stage == "extract":
        run_extraction_stage(args.tickers)
    elif args.stage == "clean":
        run_cleaning_stage(args.tickers)
    else:
        run_full_pipeline(args.tickers)

if __name__ == "__main__":
    main()
