from typing import Dict, List
import logging
from .base_retriever import BaseRetriever
from embedding import get_embedder, get_vector_store

logger = logging.getLogger(__name__)

class DenseRetriever(BaseRetriever):
    """Dense retrieval using vector similarity."""

    def __init__(self, config: dict, embedding_model: str = None, chunking_strategy: str = None):
        super().__init__(config)
        from config.embedding_config import ACTIVE_EMBEDDING
        from config.chunking_config import ACTIVE_STRATEGY
        self.embedding_model = embedding_model or ACTIVE_EMBEDDING
        self.chunking_strategy = chunking_strategy or ACTIVE_STRATEGY
        self.embedder = None
        self.store = None

    def _ensure_initialized(self):
        """Lazy initialization."""
        if self.embedder is None:
            self.embedder = get_embedder(self.embedding_model)
        if self.store is None:
            self.store = get_vector_store(self.embedding_model, self.chunking_strategy)

    def retrieve(self, query: str, top_k: int = None, ticker: str = None) -> List[Dict]:
        """Retrieve using vector similarity."""
        self._ensure_initialized()
        top_k = top_k or self.top_k
        query_embedding = self.embedder.embed_single(query).tolist()
        where = {"ticker": ticker.upper()} if ticker else None
        return self.store.query(query_embedding, top_k, where)
