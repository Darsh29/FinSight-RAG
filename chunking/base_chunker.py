from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import logging

logger = logging.getLogger(__name__)

@dataclass
class Chunk:
    """Represents a single text chunk with metadata."""
    chunk_id: str
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    chunk_index: int = 0
    total_chunks: int = 0

    @property
    def char_count(self) -> int:
        return len(self.text)

    @property
    def word_count(self) -> int:
        return len(self.text.split())

    def to_dict(self) -> Dict:
        return {
            "chunk_id": self.chunk_id,
            "text": self.text,
            "metadata": self.metadata,
            "chunk_index": self.chunk_index,
            "total_chunks": self.total_chunks,
        }

class BaseChunker(ABC):
    """Abstract base class for chunkers."""

    def __init__(self, config: dict):
        """Initialize chunker with configuration."""
        self.config = config
        self.name = config.get("type", "base")

    @abstractmethod
    def chunk(self, text: str, metadata: Optional[Dict] = None) -> List[Dict]:
        """Chunk a single document."""
        pass

    def chunk_with_ids(self, text: str, ticker: str, year: int) -> List[Dict]:
        """Chunk document and add IDs."""
        base_metadata = {"ticker": ticker, "year": year}
        chunks = self.chunk(text, base_metadata)
        for i, chunk in enumerate(chunks):
            chunk["chunk_id"] = f"{ticker}_{year}_{i:03d}"
            chunk["chunk_index"] = i
            chunk["total_chunks"] = len(chunks)
        return chunks

    def get_stats(self, chunks: List[Dict]) -> Dict[str, Any]:
        """Compute statistics for chunks."""
        if not chunks:
            return {"count": 0, "total_chars": 0, "avg_size": 0, "min_size": 0, "max_size": 0, "strategy": self.name}
        sizes = [len(c.get("text", "")) for c in chunks]
        return {
            "count": len(chunks),
            "total_chars": sum(sizes),
            "avg_size": sum(sizes) / len(sizes),
            "min_size": min(sizes),
            "max_size": max(sizes),
            "strategy": self.name,
        }
