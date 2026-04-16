import logging
from pathlib import Path
from typing import Any, Dict, List, Optional
from config.base_config import EMBEDDINGS_DIR
from config.embedding_config import CHROMA_SETTINGS, get_collection_name

logger = logging.getLogger(__name__)

class VectorStore:
    """ChromaDB vector store wrapper."""

    def __init__(self, collection_name: str, embedding_dimension: int = 384):
        self.collection_name = collection_name
        self.dimension = embedding_dimension
        self.client = None
        self.collection = None

    def _get_client(self):
        if self.client is None:
            import chromadb
            from chromadb.config import Settings
            persist_dir = Path(EMBEDDINGS_DIR) / "chroma"
            persist_dir.mkdir(parents=True, exist_ok=True)
            self.client = chromadb.PersistentClient(path=str(persist_dir), settings=Settings(anonymized_telemetry=False))
        return self.client

    def get_or_create_collection(self):
        if self.collection is None:
            client = self._get_client()
            distance = CHROMA_SETTINGS.get("distance_metric", "cosine")
            self.collection = client.get_or_create_collection(name=self.collection_name, metadata={"hnsw:space": distance})
        return self.collection

    def add_chunks(self, chunks: List[Dict]):
        """Add chunks with embeddings to the store."""
        collection = self.get_or_create_collection()
        ids = [c["chunk_id"] for c in chunks]
        embeddings = [c["embedding"] for c in chunks]
        documents = [c["text"] for c in chunks]
        metadatas = []
        for chunk in chunks:
            meta = {}
            for key, value in chunk.get("metadata", {}).items():
                if isinstance(value, (str, int, float, bool)):
                    meta[key] = value
            meta["char_count"] = chunk.get("char_count", len(chunk.get("text", "")))
            if "risk_category" in chunk:
                meta["risk_category"] = chunk["risk_category"]
            if "section_header" in chunk:
                meta["section_header"] = chunk["section_header"]
            metadatas.append(meta)
        collection.upsert(ids=ids, embeddings=embeddings, documents=documents, metadatas=metadatas)

    def query(self, embedding: List[float], top_k: int = 10, where: Optional[Dict] = None) -> List[Dict]:
        """Query the store."""
        collection = self.get_or_create_collection()
        results = collection.query(query_embeddings=[embedding], n_results=top_k, where=where, include=["documents", "metadatas", "distances"])
        formatted = []
        for i in range(len(results["ids"][0])):
            formatted.append({
                "chunk_id": results["ids"][0][i],
                "text": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "distance": results["distances"][0][i],
                "score": 1 - results["distances"][0][i],
            })
        return formatted

    def get_all_documents(self) -> List[Dict]:
        """Get all documents from the collection."""
        collection = self.get_or_create_collection()
        results = collection.get(include=["documents", "metadatas"])
        docs = []
        for i, doc_id in enumerate(results["ids"]):
            docs.append({"chunk_id": doc_id, "text": results["documents"][i], "metadata": results["metadatas"][i]})
        return docs

    def delete_collection(self):
        """Delete the collection."""
        client = self._get_client()
        try:
            client.delete_collection(self.collection_name)
            self.collection = None
        except Exception:
            pass

    def count(self) -> int:
        """Get number of items in collection."""
        return self.get_or_create_collection().count()

    def get_stats(self) -> Dict[str, Any]:
        """Get collection statistics."""
        collection = self.get_or_create_collection()
        count = collection.count()
        docs = self.get_all_documents()
        tickers = set()
        for doc in docs:
            ticker = doc.get("metadata", {}).get("ticker")
            if ticker:
                tickers.add(ticker)
        return {"collection_name": self.collection_name, "count": count, "unique_tickers": len(tickers), "tickers": sorted(tickers)}

_stores: Dict[str, VectorStore] = {}

def get_vector_store(embedding_model: str = None, chunking_strategy: str = None) -> VectorStore:
    """Get or create a vector store."""
    from config.embedding_config import ACTIVE_EMBEDDING, get_embedding_config
    from config.chunking_config import ACTIVE_STRATEGY
    model = embedding_model or ACTIVE_EMBEDDING
    strategy = chunking_strategy or ACTIVE_STRATEGY
    collection_name = get_collection_name(model, strategy)
    if collection_name not in _stores:
        config = get_embedding_config(model)
        _stores[collection_name] = VectorStore(collection_name, config["dimension"])
    return _stores[collection_name]
