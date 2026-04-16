import logging
from typing import Dict, List
from config.retrieval_config import RETRIEVAL_STRATEGIES, ACTIVE_RETRIEVAL, get_retrieval_config
from config.embedding_config import ACTIVE_EMBEDDING
from config.chunking_config import ACTIVE_STRATEGY
from .base_retriever import BaseRetriever
from .dense_retriever import DenseRetriever
from .sparse_retriever import SparseRetriever
from .hybrid_retriever import HybridRetriever

logger = logging.getLogger(__name__)

def get_retriever(strategy_name: str = None, embedding_model: str = None, chunking_strategy: str = None) -> BaseRetriever:
    """Get a retriever instance."""
    name = strategy_name or ACTIVE_RETRIEVAL
    config = get_retrieval_config(name)
    model = embedding_model or ACTIVE_EMBEDDING
    strategy = chunking_strategy or ACTIVE_STRATEGY
    retriever_type = config.get("type", "hybrid")
    if retriever_type == "dense":
        return DenseRetriever(config, model, strategy)
    elif retriever_type == "sparse":
        return SparseRetriever(config, model, strategy)
    elif retriever_type == "hybrid":
        return HybridRetriever(config, model, strategy)
    raise ValueError(f"Unknown retriever type: {retriever_type}")

def retrieve(query: str, strategy: str = None, embedding_model: str = None, chunking_strategy: str = None, top_k: int = None, ticker: str = None) -> List[Dict]:
    """Retrieve relevant chunks for a query."""
    return get_retriever(strategy, embedding_model, chunking_strategy).retrieve(query, top_k, ticker)

def retrieve_batch(queries: List[str], strategy: str = None, embedding_model: str = None, chunking_strategy: str = None, top_k: int = None, ticker: str = None) -> List[List[Dict]]:
    """Retrieve for multiple queries."""
    return get_retriever(strategy, embedding_model, chunking_strategy).retrieve_batch(queries, top_k, ticker)

def compare_strategies(query: str, ticker: str = None) -> Dict[str, List[Dict]]:
    """Compare all retrieval strategies on a query."""
    results = {}
    for strategy_name in RETRIEVAL_STRATEGIES.keys():
        try:
            results[strategy_name] = get_retriever(strategy_name).retrieve(query, ticker=ticker)
        except Exception:
            results[strategy_name] = []
    return results
