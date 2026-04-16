RETRIEVAL_STRATEGIES = {
    "dense_only": {
        "type": "dense",
        "top_k": 10,
        "description": "Vector similarity search only",
    },
    "sparse_only": {
        "type": "sparse",
        "top_k": 10,
        "description": "BM25 keyword search only",
    },
    "hybrid_03": {
        "type": "hybrid",
        "alpha": 0.3,
        "top_k": 10,
        "fusion": "rrf",
        "rrf_k": 60,
        "description": "Hybrid alpha=0.3 (sparse-heavy)",
    },
    "hybrid_05": {
        "type": "hybrid",
        "alpha": 0.5,
        "top_k": 10,
        "fusion": "rrf",
        "rrf_k": 60,
        "description": "Hybrid alpha=0.5 (balanced)",
    },
    "hybrid_07": {
        "type": "hybrid",
        "alpha": 0.7,
        "top_k": 10,
        "fusion": "rrf",
        "rrf_k": 60,
        "description": "Hybrid alpha=0.7 (dense-heavy)",
    },
    "hybrid_09": {
        "type": "hybrid",
        "alpha": 0.9,
        "top_k": 10,
        "fusion": "rrf",
        "rrf_k": 60,
        "description": "Hybrid alpha=0.9 (mostly dense)",
    },
    "hybrid_rerank": {
        "type": "hybrid",
        "alpha": 0.7,
        "top_k": 20,
        "fusion": "rrf",
        "rrf_k": 60,
        "rerank": True,
        "rerank_model": "cross-encoder/ms-marco-MiniLM-L-6-v2",
        "rerank_top_k": 10,
        "description": "Hybrid with cross-encoder reranking",
    },
    "dense_rerank": {
        "type": "dense",
        "top_k": 20,
        "rerank": True,
        "rerank_model": "cross-encoder/ms-marco-MiniLM-L-6-v2",
        "rerank_top_k": 10,
        "description": "Dense retrieval with reranking",
    },
}

ACTIVE_RETRIEVAL = "hybrid_07"

BM25_CONFIG = {
    "k1": 1.5,
    "b": 0.75,
    "epsilon": 0.25,
}

RERANK_MODELS = {
    "ms-marco-mini": {
        "name": "cross-encoder/ms-marco-MiniLM-L-6-v2",
        "max_length": 512,
        "description": "Fast, good quality",
    },
    "ms-marco-base": {
        "name": "cross-encoder/ms-marco-TinyBERT-L-6-v2",
        "max_length": 512,
        "description": "Very fast",
    },
}

def get_retrieval_config(strategy_name: str = None) -> dict:
    """Get configuration for a retrieval strategy."""
    name = strategy_name or ACTIVE_RETRIEVAL
    if name not in RETRIEVAL_STRATEGIES:
        raise ValueError(f"Unknown strategy: {name}. Available: {list(RETRIEVAL_STRATEGIES.keys())}")
    return RETRIEVAL_STRATEGIES[name]

def list_retrieval_strategies() -> list:
    """List all available retrieval strategies."""
    return list(RETRIEVAL_STRATEGIES.keys())
