METRICS = {
    "retrieval": [
        "ndcg@5", "ndcg@10", "map@5", "map@10", "mrr",
        "hit_rate@5", "hit_rate@10", "precision@5", "precision@10", "recall@5", "recall@10",
    ],
    "chunking": [
        "avg_chunk_size", "median_chunk_size", "min_chunk_size", "max_chunk_size",
        "chunk_size_std", "total_chunks", "chunks_per_document", "coverage", "boundary_quality",
    ],
    "embedding": ["avg_similarity", "cluster_quality", "embedding_time"],
    "generation": [
        "citation_coverage", "valid_citations", "latency_seconds",
        "input_tokens", "output_tokens", "total_tokens",
    ],
}

EVAL_CONFIG = {
    "results_format": "json",
    "auto_save": True,
    "include_timestamp": True,
    "include_config_snapshot": True,
    "sample_size": None,
    "sectors_to_evaluate": None,
    "baseline_strategy": {
        "chunking": "fixed_1000",
        "embedding": "bge",
        "retrieval": "hybrid_07",
    },
}

TEST_QUERIES = {
    "competition": "What are the main competition risks?",
    "regulatory": "What regulatory and compliance risks does the company face?",
    "cybersecurity": "What are the cybersecurity and data protection risks?",
    "supply_chain": "What supply chain risks are mentioned?",
    "economic": "What macroeconomic risks could affect the business?",
    "technology": "What technology and innovation risks exist?",
    "legal": "What litigation and legal risks are disclosed?",
    "operational": "What operational risks are identified?",
    "financial": "What financial and liquidity risks are mentioned?",
    "talent": "What workforce and talent-related risks exist?",
}

TEST_TICKERS = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA",
    "JPM", "BAC", "GS",
    "JNJ", "PFE", "UNH",
    "XOM", "CVX",
]

REPORT_CONFIG = {
    "generate_latex": True,
    "generate_markdown": True,
    "include_plots": True,
    "plot_format": "png",
    "dpi": 300,
}
