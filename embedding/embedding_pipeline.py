import json, logging
from pathlib import Path
from typing import Any, Dict, List, Optional
from config.base_config import CHUNKS_DIR
from config.embedding_config import ACTIVE_EMBEDDING, get_embedding_config, list_embedding_models
from config.chunking_config import ACTIVE_STRATEGY
from .base_embedder import BaseEmbedder
from .model_embedders import BGEEmbedder, MiniLMEmbedder, FinBERTEmbedder, E5Embedder
from .vector_store import get_vector_store

try:
    from tqdm import tqdm
    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False

logger = logging.getLogger(__name__)

def get_embedder(model_name: str = None) -> BaseEmbedder:
    """Get an embedder instance."""
    name = model_name or ACTIVE_EMBEDDING
    config = get_embedding_config(name)
    model_path = config.get("name", "")
    if "bge" in model_path.lower():
        return BGEEmbedder(config)
    elif "minilm" in model_path.lower():
        return MiniLMEmbedder(config)
    elif "finbert" in model_path.lower():
        return FinBERTEmbedder(config)
    elif "e5" in model_path.lower():
        return E5Embedder(config)
    from .model_embedders import SentenceTransformerEmbedder
    return SentenceTransformerEmbedder(config)

def load_chunks(ticker: str, strategy: str) -> Optional[List[Dict]]:
    """Load chunks for a ticker."""
    chunk_file = Path(CHUNKS_DIR) / strategy / f"{ticker.upper()}.json"
    if not chunk_file.exists():
        return None
    with open(chunk_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data.get("chunks", [])

def embed_ticker(ticker: str, model: str = None, chunking_strategy: str = None) -> Dict[str, Any]:
    """Embed a single ticker's chunks."""
    model = model or ACTIVE_EMBEDDING
    strategy = chunking_strategy or ACTIVE_STRATEGY
    chunks = load_chunks(ticker, strategy)
    if not chunks:
        return {"success": False, "ticker": ticker, "error": "No chunks found"}
    embedder = get_embedder(model)
    store = get_vector_store(model, strategy)
    texts = [c.get("text", "") for c in chunks]
    embeddings = embedder.embed_batch(texts)
    for chunk, embedding in zip(chunks, embeddings):
        chunk["embedding"] = embedding.tolist()
    store.add_chunks(chunks)
    return {"success": True, "ticker": ticker, "model": model, "strategy": strategy, "chunks_embedded": len(chunks)}

def run_embedding(model: str = None, chunking_strategy: str = None, tickers: List[str] = None) -> Dict[str, Any]:
    """Run embedding for all tickers."""
    model = model or ACTIVE_EMBEDDING
    strategy = chunking_strategy or ACTIVE_STRATEGY
    if tickers is None:
        chunk_dir = Path(CHUNKS_DIR) / strategy
        if not chunk_dir.exists():
            return {"success": False, "error": f"No chunks for strategy: {strategy}"}
        tickers = [f.stem for f in chunk_dir.glob("*.json")]
    logger.info(f"Embedding: {len(tickers)} tickers, model: {model}")
    success_count, total_chunks = 0, 0
    iterator = tqdm(tickers, desc=f"Embedding ({model})") if TQDM_AVAILABLE else tickers
    for ticker in iterator:
        result = embed_ticker(ticker, model, strategy)
        if result["success"]:
            success_count += 1
            total_chunks += result["chunks_embedded"]
        else:
            logger.warning(f"Failed: {ticker}")
    store = get_vector_store(model, strategy)
    return {"success": True, "model": model, "chunking_strategy": strategy, "tickers_embedded": success_count, "total_chunks": total_chunks, "store_count": store.count()}

def run_all_models(chunking_strategy: str = None, tickers: List[str] = None) -> Dict[str, Any]:
    """Run embedding with all models."""
    results = {}
    for model in list_embedding_models():
        logger.info(f"Embedding with {model}")
        results[model] = run_embedding(model, chunking_strategy, tickers)
    return results

def get_embedding_stats(model: str = None, chunking_strategy: str = None) -> Dict[str, Any]:
    """Get statistics for embeddings."""
    model = model or ACTIVE_EMBEDDING
    strategy = chunking_strategy or ACTIVE_STRATEGY
    return get_vector_store(model, strategy).get_stats()
