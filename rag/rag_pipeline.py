import json, time, logging
from pathlib import Path
from typing import Any, Dict, List, Optional
from config.base_config import RAG_RESULTS_DIR
from config.rag_config import CONTEXT_CONFIG, get_prompt
from config.retrieval_config import ACTIVE_RETRIEVAL
from config.embedding_config import ACTIVE_EMBEDDING
from config.chunking_config import ACTIVE_STRATEGY
from retrieval import retrieve
from .llm_client import generate
from .citation_manager import CitationManager, build_context

logger = logging.getLogger(__name__)

class RAGPipeline:
    """Main RAG pipeline."""

    def __init__(self, llm_model: str = None, retrieval_strategy: str = None, embedding_model: str = None, chunking_strategy: str = None):
        from config.rag_config import ACTIVE_LLM
        self.llm_model = llm_model or ACTIVE_LLM
        self.retrieval_strategy = retrieval_strategy or ACTIVE_RETRIEVAL
        self.embedding_model = embedding_model or ACTIVE_EMBEDDING
        self.chunking_strategy = chunking_strategy or ACTIVE_STRATEGY

    def retrieve(self, query: str, ticker: str = None, top_k: int = None) -> List[Dict]:
        """Retrieve relevant chunks."""
        return retrieve(query=query, strategy=self.retrieval_strategy, embedding_model=self.embedding_model, chunking_strategy=self.chunking_strategy, top_k=top_k or 8, ticker=ticker)

    def generate(self, prompt: str) -> str:
        """Generate response."""
        return generate(prompt, self.llm_model)

    def run(self, ticker: str, query_type: str = "risk_summary", query: str = None) -> Dict[str, Any]:
        """Run full RAG pipeline."""
        start_time = time.time()
        ticker = ticker.upper()
        citation_manager = CitationManager(ticker)
        if query_type == "risk_summary":
            search_query = f"What are the key risk factors for {ticker}?"
        elif query_type == "specific_query" and query:
            search_query = query
        else:
            search_query = query or "risk factors"
        chunks = self.retrieve(search_query, ticker)
        if not chunks:
            return {"success": False, "error": f"No chunks found for {ticker}", "ticker": ticker}
        context = build_context(chunks, citation_manager, CONTEXT_CONFIG["max_context_length"])
        if query_type == "risk_summary":
            prompt = get_prompt("risk_summary", ticker=ticker, context=context)
        elif query_type == "specific_query":
            prompt = get_prompt("specific_query", ticker=ticker, context=context, query=query)
        else:
            prompt = get_prompt("risk_summary", ticker=ticker, context=context)
        response = self.generate(prompt)
        elapsed = time.time() - start_time
        coverage = citation_manager.get_coverage(response)
        return {
            "success": True, "ticker": ticker, "query_type": query_type, "response": response,
            "citations": citation_manager.to_dict(), "source_list": citation_manager.get_source_list(),
            "metrics": {"latency_seconds": round(elapsed, 2), "chunks_retrieved": len(chunks), "context_length": len(context), "response_length": len(response), **coverage},
            "config": {"llm_model": self.llm_model, "retrieval_strategy": self.retrieval_strategy, "embedding_model": self.embedding_model, "chunking_strategy": self.chunking_strategy},
        }

def run_rag(ticker: str, query_type: str = "risk_summary", query: str = None, **kwargs) -> Dict[str, Any]:
    """Convenience function to run RAG pipeline."""
    return RAGPipeline(**kwargs).run(ticker, query_type, query)

def save_result(result: Dict, filename: str = None):
    """Save result to disk."""
    if not result.get("success"):
        return
    ticker = result.get("ticker", "unknown")
    config = result.get("config", {})
    output_dir = Path(RAG_RESULTS_DIR) / f"{config.get('llm_model', 'default')}_{config.get('retrieval_strategy', 'default')}_{config.get('embedding_model', 'default')}"
    output_dir.mkdir(parents=True, exist_ok=True)
    if filename is None:
        filename = f"{ticker}_{result.get('query_type', 'query')}.json"
    with open(output_dir / filename, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    return str(output_dir / filename)
