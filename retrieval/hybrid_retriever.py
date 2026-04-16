from typing import Dict, List
import logging
from .base_retriever import BaseRetriever
from .dense_retriever import DenseRetriever
from .sparse_retriever import SparseRetriever

logger = logging.getLogger(__name__)

class HybridRetriever(BaseRetriever):
    """Hybrid retrieval combining dense and sparse."""

    def __init__(self, config: dict, embedding_model: str = None, chunking_strategy: str = None):
        super().__init__(config)
        self.alpha = config.get("alpha", 0.7)
        self.fusion = config.get("fusion", "rrf")
        self.rrf_k = config.get("rrf_k", 60)
        dense_config = {"type": "dense", "top_k": config.get("top_k", 10) * 2}
        sparse_config = {"type": "sparse", "top_k": config.get("top_k", 10) * 2}
        self.dense_retriever = DenseRetriever(dense_config, embedding_model, chunking_strategy)
        self.sparse_retriever = SparseRetriever(sparse_config, embedding_model, chunking_strategy)
        self.rerank = config.get("rerank", False)
        self.rerank_model = config.get("rerank_model")
        self.rerank_top_k = config.get("rerank_top_k", 10)
        self.reranker = None

    def _reciprocal_rank_fusion(self, dense_results: List[Dict], sparse_results: List[Dict]) -> List[Dict]:
        """Combine results using Reciprocal Rank Fusion."""
        scores, all_docs = {}, {}
        for rank, result in enumerate(dense_results):
            chunk_id = result["chunk_id"]
            scores[chunk_id] = scores.get(chunk_id, 0) + self.alpha * (1 / (self.rrf_k + rank + 1))
            all_docs[chunk_id] = result
        for rank, result in enumerate(sparse_results):
            chunk_id = result["chunk_id"]
            scores[chunk_id] = scores.get(chunk_id, 0) + (1 - self.alpha) * (1 / (self.rrf_k + rank + 1))
            if chunk_id not in all_docs:
                all_docs[chunk_id] = result
        results = []
        for chunk_id, rrf_score in sorted(scores.items(), key=lambda x: x[1], reverse=True):
            doc = all_docs[chunk_id].copy()
            doc["score"] = rrf_score
            doc["retrieval_method"] = "hybrid"
            results.append(doc)
        return results

    def _rerank(self, query: str, results: List[Dict]) -> List[Dict]:
        """Rerank results using cross-encoder."""
        if self.reranker is None:
            from sentence_transformers import CrossEncoder
            self.reranker = CrossEncoder(self.rerank_model)
        pairs = [(query, r["text"]) for r in results]
        scores = self.reranker.predict(pairs)
        for result, score in zip(results, scores):
            result["rerank_score"] = float(score)
        results.sort(key=lambda x: x.get("rerank_score", 0), reverse=True)
        return results[:self.rerank_top_k]

    def retrieve(self, query: str, top_k: int = None, ticker: str = None) -> List[Dict]:
        """Hybrid retrieval."""
        top_k = top_k or self.top_k
        dense_results = self.dense_retriever.retrieve(query, top_k * 2, ticker)
        sparse_results = self.sparse_retriever.retrieve(query, top_k * 2, ticker)
        if self.fusion == "rrf":
            results = self._reciprocal_rank_fusion(dense_results, sparse_results)
        else:
            all_results = dense_results + sparse_results
            seen = set()
            results = []
            for r in sorted(all_results, key=lambda x: x["score"], reverse=True):
                if r["chunk_id"] not in seen:
                    seen.add(r["chunk_id"])
                    results.append(r)
        results = results[:top_k * 2 if self.rerank else top_k]
        if self.rerank and results:
            results = self._rerank(query, results)
        return results[:top_k]
