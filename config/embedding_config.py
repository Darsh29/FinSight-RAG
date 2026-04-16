from .base_config import EMBEDDINGS_DIR

EMBEDDING_MODELS = {
    "bge": {
        "name": "BAAI/bge-small-en-v1.5",
        "dimension": 384,
        "normalize": True,
        "description": "Best general-purpose retrieval model",
        "batch_size": 32,
    },
    "bge-base": {
        "name": "BAAI/bge-base-en-v1.5",
        "dimension": 768,
        "normalize": True,
        "description": "Larger BGE model for better quality",
        "batch_size": 16,
    },
    "minilm": {
        "name": "sentence-transformers/all-MiniLM-L6-v2",
        "dimension": 384,
        "normalize": True,
        "description": "Fast, good baseline",
        "batch_size": 64,
    },
    "mpnet": {
        "name": "sentence-transformers/all-mpnet-base-v2",
        "dimension": 768,
        "normalize": True,
        "description": "Higher quality, slower",
        "batch_size": 16,
    },
    "finbert": {
        "name": "ProsusAI/finbert",
        "dimension": 768,
        "normalize": False,
        "description": "Finance domain-adapted",
        "batch_size": 16,
    },
    "e5": {
        "name": "intfloat/e5-small-v2",
        "dimension": 384,
        "normalize": True,
        "description": "E5 embeddings for retrieval",
        "batch_size": 32,
        "query_prefix": "query: ",
        "passage_prefix": "passage: ",
    },
}

ACTIVE_EMBEDDING = "minilm"

CHROMA_SETTINGS = {
    "persist_directory": str(EMBEDDINGS_DIR),
    "collection_prefix": "finsight",
    "distance_metric": "cosine",
}

def get_collection_name(embedding_model: str = None, chunking_strategy: str = None) -> str:
    """Generate collection name from model and strategy."""
    model = embedding_model or ACTIVE_EMBEDDING
    strategy = chunking_strategy or "default"
    prefix = CHROMA_SETTINGS["collection_prefix"]
    return f"{prefix}_{model}_{strategy}"

def get_embedding_config(model_name: str = None) -> dict:
    """Get configuration for an embedding model."""
    name = model_name or ACTIVE_EMBEDDING
    if name not in EMBEDDING_MODELS:
        raise ValueError(f"Unknown model: {name}. Available: {list(EMBEDDING_MODELS.keys())}")
    return EMBEDDING_MODELS[name]

def list_embedding_models() -> list:
    """List all available embedding models."""
    return list(EMBEDDING_MODELS.keys())
