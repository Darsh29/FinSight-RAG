from abc import ABC, abstractmethod
from typing import Dict, List
import numpy as np
import logging

logger = logging.getLogger(__name__)

class BaseEmbedder(ABC):
    """Abstract base class for embedders."""

    def __init__(self, config: dict):
        """Initialize embedder with configuration."""
        self.config = config
        self.name = config.get("name", "unknown")
        self.dimension = config.get("dimension", 384)
        self.normalize = config.get("normalize", True)
        self.batch_size = config.get("batch_size", 32)
        self.model = None

    @abstractmethod
    def load_model(self):
        """Load the embedding model."""
        pass

    @abstractmethod
    def _embed_raw(self, texts: List[str]) -> np.ndarray:
        """Generate raw embeddings."""
        pass

    def embed(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings for texts."""
        if self.model is None:
            self.load_model()
        embeddings = self._embed_raw(texts)
        if self.normalize:
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            embeddings = embeddings / (norms + 1e-10)
        return embeddings

    def embed_single(self, text: str) -> np.ndarray:
        """Embed a single text."""
        return self.embed([text])[0]

    def embed_batch(self, texts: List[str], show_progress: bool = False) -> np.ndarray:
        """Embed texts in batches."""
        if self.model is None:
            self.load_model()
        all_embeddings = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i:i + self.batch_size]
            embeddings = self.embed(batch)
            all_embeddings.append(embeddings)
        return np.vstack(all_embeddings) if all_embeddings else np.array([])

    def embed_chunks(self, chunks: List[Dict]) -> List[Dict]:
        """Add embeddings to chunks."""
        texts = [c.get("text", "") for c in chunks]
        embeddings = self.embed_batch(texts)
        for chunk, embedding in zip(chunks, embeddings):
            chunk["embedding"] = embedding.tolist()
        return chunks
