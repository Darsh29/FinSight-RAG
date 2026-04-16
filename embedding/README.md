# Embedding Module

**Text Embeddings and Vector Storage**

This module handles generating text embeddings using various models and storing them in ChromaDB for efficient retrieval.

---

## 📋 Overview

The embedding pipeline:

```
Chunks → Embedding Model → Vector Store (ChromaDB)
```

| Model | Dimension | Speed | Quality | Best For |
|-------|-----------|-------|---------|----------|
| `bge` | 384 | Fast | Excellent | **Recommended** |
| `minilm` | 384 | Fastest | Good | Quick experiments |
| `mpnet` | 768 | Slow | Excellent | High quality |
| `finbert` | 768 | Slow | Good | Finance domain |
| `e5` | 384 | Fast | Excellent | Retrieval tasks |

---

## 🚀 Quick Start

### Run Embedding Pipeline

```bash
python scripts/run_embedding_experiments.py
```

### Embed Specific Ticker

```python
from embedding import embed_ticker, get_embedder

# Using default model
result = embed_ticker("AAPL")
print(f"Embedded {result['chunks_embedded']} chunks")

# Using specific model
result = embed_ticker("AAPL", model="bge", chunking_strategy="hybrid")
```

### Get Embedder Directly

```python
from embedding import get_embedder

embedder = get_embedder("bge")
embedder.load_model()

# Embed single text
embedding = embedder.embed_single("What are the competition risks?")
print(f"Dimension: {len(embedding)}")

# Embed batch
texts = ["Risk one...", "Risk two...", "Risk three..."]
embeddings = embedder.embed_batch(texts)
print(f"Shape: {embeddings.shape}")  # (3, 384)
```

---

## 📦 Available Models

### BGE (Recommended)

BAAI General Embedding - best for retrieval tasks.

```python
embedder = get_embedder("bge")
```

**Config:**
```python
"bge": {
    "name": "BAAI/bge-small-en-v1.5",
    "dimension": 384,
    "normalize": True,
    "batch_size": 32,
}
```

### MiniLM

Fast and lightweight baseline.

```python
embedder = get_embedder("minilm")
```

**Config:**
```python
"minilm": {
    "name": "sentence-transformers/all-MiniLM-L6-v2",
    "dimension": 384,
    "normalize": True,
    "batch_size": 64,
}
```

### MPNet

Higher quality, larger model.

```python
embedder = get_embedder("mpnet")
```

**Config:**
```python
"mpnet": {
    "name": "sentence-transformers/all-mpnet-base-v2",
    "dimension": 768,
    "normalize": True,
    "batch_size": 16,
}
```

### FinBERT

Finance domain-adapted BERT.

```python
embedder = get_embedder("finbert")
```

**Config:**
```python
"finbert": {
    "name": "ProsusAI/finbert",
    "dimension": 768,
    "normalize": False,
    "batch_size": 16,
}
```

### E5

E5 embeddings with query/passage prefixes.

```python
embedder = get_embedder("e5")
```

**Config:**
```python
"e5": {
    "name": "intfloat/e5-small-v2",
    "dimension": 384,
    "normalize": True,
    "batch_size": 32,
    "query_prefix": "query: ",
    "passage_prefix": "passage: ",
}
```

---

## 🗄️ Vector Store

ChromaDB is used for vector storage and retrieval.

### Get Store

```python
from embedding import get_vector_store

store = get_vector_store("bge", "hybrid")
```

### Add Chunks

```python
chunks = [
    {"chunk_id": "AAPL_2024_001", "text": "...", "embedding": [...], ...},
    {"chunk_id": "AAPL_2024_002", "text": "...", "embedding": [...], ...},
]
store.add_chunks(chunks)
```

### Search

```python
# Get query embedding
embedder = get_embedder("bge")
query_embedding = embedder.embed_single("What are the competition risks?")

# Search
results = store.search(query_embedding, top_k=5)

for result in results:
    print(f"Score: {result['score']:.4f}")
    print(f"Text: {result['text'][:100]}...")
```

### Filter by Ticker

```python
results = store.search(
    query_embedding, 
    top_k=5,
    where={"ticker": "AAPL"}
)
```

### Get Stats

```python
stats = store.get_stats()
print(f"Total chunks: {stats['count']}")
print(f"Tickers: {stats['unique_tickers']}")
```

---

## 📁 Storage Structure

```
data/
├── embeddings/           # ChromaDB storage
│   └── chroma.sqlite3    # ChromaDB database
│
└── chunks/{strategy}/    # Source chunks
    ├── AAPL.json
    ├── MSFT.json
    └── ...
```

Collections are named: `finsight_{model}_{chunking_strategy}`

---

## ⚙️ Configuration

Edit `config/embedding_config.py`:

### Change Active Model

```python
ACTIVE_EMBEDDING = "bge"
```

### ChromaDB Settings

```python
CHROMA_SETTINGS = {
    "persist_directory": str(EMBEDDINGS_DIR),
    "collection_prefix": "finsight",
    "distance_metric": "cosine",  # cosine, l2, ip
}
```

### Reduce Memory Usage

```python
# Lower batch size for less memory
"batch_size": 8,
```

---

## 📊 Run All Models

Compare embeddings across models:

```python
from embedding import run_all_models

results = run_all_models(
    chunking_strategy="hybrid",
    tickers=["AAPL", "MSFT", "GOOGL"]
)

for model, result in results.items():
    print(f"{model}: {result['total_chunks']} chunks embedded")
```

---

## 🔧 Custom Embedder

Extend `BaseEmbedder`:

```python
from embedding.base_embedder import BaseEmbedder
import numpy as np

class MyEmbedder(BaseEmbedder):
    def __init__(self, config: dict):
        super().__init__(config)
        self.model = None
    
    def load_model(self):
        # Load your model
        pass
    
    def embed_batch(self, texts: list) -> np.ndarray:
        # Return shape (len(texts), dimension)
        pass
    
    def embed_single(self, text: str) -> np.ndarray:
        return self.embed_batch([text])[0]
```

---

## 📈 Performance Tips

1. **Batch Processing**: Always use `embed_batch()` for multiple texts
2. **GPU Acceleration**: Install `torch` with CUDA for faster embedding
3. **Memory**: Reduce `batch_size` if running out of memory
4. **Caching**: Embeddings are stored in ChromaDB, no need to re-embed

---

## ⚠️ Troubleshooting

### Out of Memory

Reduce batch size:
```python
"batch_size": 8,  # Lower for less memory
```

Or process fewer tickers at once:
```python
run_embedding(tickers=["AAPL", "MSFT"])  # Process subset
```

### Model Download Failed

Models are downloaded from HuggingFace. Check:
- Internet connection
- HF_TOKEN in `.env` for gated models
- Disk space for model cache

### ChromaDB Errors

If database becomes corrupted:
```bash
rm -rf data/embeddings/chroma.sqlite3
rm -rf data/embeddings/*.bin
```
Then re-run embedding.

### Dimension Mismatch

Ensure you're using the same embedding model for both indexing and querying:
```python
# Must match!
store = get_vector_store("bge", "hybrid")
embedder = get_embedder("bge")
```

