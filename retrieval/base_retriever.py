from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List
import logging

logger = logging.getLogger(__name__)

@dataclass
class RetrievalResult:
    """Represents a single retrieval result."""
    chunk_id: str
    text: str
    score: float
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {"chunk_id": self.chunk_id, "text": self.text, "score": self.score, "metadata": self.metadata}

class BaseRetriever(ABC):
    """Abstract base class for retrievers."""

    def __init__(self, config: dict):
        """Initialize retriever."""
        self.config = config
        self.top_k = config.get("top_k", 10)
        self.name = config.get("type", "base")

    @abstractmethod
    def retrieve(self, query: str, top_k: int = None, ticker: str = None) -> List[Dict]:
        """Retrieve relevant chunks for a query."""
        pass

    def retrieve_batch(self, queries: List[str], top_k: int = None, ticker: str = None) -> List[List[Dict]]:
        """Retrieve for multiple queries."""
        return [self.retrieve(q, top_k, ticker) for q in queries]
