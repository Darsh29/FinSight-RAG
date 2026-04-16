from typing import List
import numpy as np
import logging
from .base_embedder import BaseEmbedder

logger = logging.getLogger(__name__)

class SentenceTransformerEmbedder(BaseEmbedder):
    """Base class for sentence-transformer models."""

    def load_model(self):
        """Load sentence-transformers model."""
        from sentence_transformers import SentenceTransformer
        logger.info(f"Loading: {self.name}")
        self.model = SentenceTransformer(self.name)

    def _embed_raw(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings."""
        return self.model.encode(texts, batch_size=self.batch_size, show_progress_bar=False, convert_to_numpy=True)

class BGEEmbedder(SentenceTransformerEmbedder):
    """BGE embedding model."""
    def __init__(self, config: dict = None):
        if config is None:
            config = {"name": "BAAI/bge-small-en-v1.5", "dimension": 384, "normalize": True, "batch_size": 32}
        super().__init__(config)

class MiniLMEmbedder(SentenceTransformerEmbedder):
    """MiniLM embedding model."""
    def __init__(self, config: dict = None):
        if config is None:
            config = {"name": "sentence-transformers/all-MiniLM-L6-v2", "dimension": 384, "normalize": True, "batch_size": 64}
        super().__init__(config)

class FinBERTEmbedder(BaseEmbedder):
    """FinBERT embedding model."""
    def __init__(self, config: dict = None):
        if config is None:
            config = {"name": "ProsusAI/finbert", "dimension": 768, "normalize": False, "batch_size": 16}
        super().__init__(config)
        self.tokenizer = None

    def load_model(self):
        """Load FinBERT model."""
        from transformers import AutoTokenizer, AutoModel
        import torch
        logger.info(f"Loading FinBERT: {self.name}")
        self.tokenizer = AutoTokenizer.from_pretrained(self.name)
        self.model = AutoModel.from_pretrained(self.name)
        self.model.eval()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

    def _embed_raw(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings using FinBERT."""
        import torch
        embeddings = []
        with torch.no_grad():
            for text in texts:
                inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=512, padding=True)
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                outputs = self.model(**inputs)
                attention_mask = inputs["attention_mask"]
                token_embeddings = outputs.last_hidden_state
                input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
                sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
                sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
                embedding = (sum_embeddings / sum_mask).cpu().numpy()
                embeddings.append(embedding[0])
        return np.array(embeddings)

class E5Embedder(SentenceTransformerEmbedder):
    """E5 embedding model with prefix support."""
    def __init__(self, config: dict = None):
        if config is None:
            config = {"name": "intfloat/e5-small-v2", "dimension": 384, "normalize": True, "batch_size": 32, "query_prefix": "query: ", "passage_prefix": "passage: "}
        super().__init__(config)
        self.query_prefix = config.get("query_prefix", "query: ")
        self.passage_prefix = config.get("passage_prefix", "passage: ")

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed_single(self.query_prefix + query)

    def embed_passage(self, passage: str) -> np.ndarray:
        return self.embed_single(self.passage_prefix + passage)

    def embed_passages(self, passages: List[str]) -> np.ndarray:
        return self.embed([self.passage_prefix + p for p in passages])

def get_embedder(model_name: str = "bge", config: dict = None) -> BaseEmbedder:
    """Factory function to get embedder by name."""
    embedders = {"bge": BGEEmbedder, "minilm": MiniLMEmbedder, "finbert": FinBERTEmbedder, "e5": E5Embedder}
    model_name = model_name.lower()
    if model_name not in embedders:
        raise ValueError(f"Unknown embedder: {model_name}")
    return embedders[model_name](config)
