import re
from typing import Dict, List
import logging
from .base_retriever import BaseRetriever

logger = logging.getLogger(__name__)

class SparseRetriever(BaseRetriever):
    """Sparse retrieval using BM25."""

    def __init__(self, config: dict, embedding_model: str = None, chunking_strategy: str = None):
        super().__init__(config)
        from config.embedding_config import ACTIVE_EMBEDDING
        from config.chunking_config import ACTIVE_STRATEGY
        self.embedding_model = embedding_model or ACTIVE_EMBEDDING
        self.chunking_strategy = chunking_strategy or ACTIVE_STRATEGY
        self.bm25 = None
        self.documents = None
        self.doc_ids = None

    def _tokenize(self, text: str) -> List[str]:
        """Tokenize text for BM25."""
        return re.findall(r'\b\w+\b', text.lower())

    def _build_index(self):
        """Build BM25 index from vector store."""
        from embedding import get_vector_store
        from rank_bm25 import BM25Okapi
        store = get_vector_store(self.embedding_model, self.chunking_strategy)
        self.documents = store.get_all_documents()
        if not self.documents:
            return
        tokenized = [self._tokenize(doc["text"]) for doc in self.documents]
        self.doc_ids = [doc["chunk_id"] for doc in self.documents]
        self.bm25 = BM25Okapi(tokenized)

    def retrieve(self, query: str, top_k: int = None, ticker: str = None) -> List[Dict]:
        """Retrieve using BM25."""
        if self.bm25 is None:
            self._build_index()
        if not self.documents:
            return []
        top_k = top_k or self.top_k
        scores = self.bm25.get_scores(self._tokenize(query))
        results = []
        for i, score in enumerate(scores):
            doc = self.documents[i]
            if ticker and doc.get("metadata", {}).get("ticker", "").upper() != ticker.upper():
                continue
            results.append({"chunk_id": doc["chunk_id"], "text": doc["text"], "metadata": doc.get("metadata", {}), "score": float(score), "retrieval_method": "sparse"})
        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:top_k]
