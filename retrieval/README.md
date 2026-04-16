# Retrieval Module

**Dense, Sparse, and Hybrid Retrieval Strategies**

This module provides configurable retrieval strategies for finding relevant chunks given a query.

---

## 📋 Overview

Three retrieval approaches:

| Strategy | Method | Pros | Cons |
|----------|--------|------|------|
| **Dense** | Vector similarity | Semantic understanding | May miss keywords |
| **Sparse** | BM25 keyword | Exact matches | No semantics |
| **Hybrid** | Combined | Best of both | More complex |

---

## 🚀 Quick Start

### Basic Retrieval

```python
from retrieval import retrieve

# Using default strategy (hybrid_07)
results = retrieve("What are the cybersecurity risks?", ticker="AAPL")

for result in results:
    print(f"Score: {result['score']:.4f}")
    print(f"Chunk: {result['chunk_id']}")
    print(f"Text: {result['text'][:100]}...")
    print()
```

### Specify Strategy

```python
results = retrieve(
    query="What are the competition risks?",
    strategy="dense_only",
    embedding_model="bge",
    chunking_strategy="hybrid",
    top_k=10,
    ticker="AAPL"
)
```

### Batch Retrieval

```python
from retrieval import retrieve_batch

queries = [
    "What are the competition risks?",
    "What regulatory challenges exist?",
    "What are the cybersecurity threats?",
]

all_results = retrieve_batch(queries, ticker="AAPL")

for query, results in zip(queries, all_results):
    print(f"\nQuery: {query}")
    for r in results[:3]:
        print(f"  - {r['score']:.4f}: {r['text'][:50]}...")
```

---

## 📦 Available Strategies

### Dense Retrieval

Vector similarity search using embeddings.

```python
from retrieval import get_retriever

retriever = get_retriever("dense_only")
results = retriever.retrieve("cybersecurity risks", top_k=10)
```

**How it works:**
1. Embed the query using the same model used for chunks
2. Compute cosine similarity with all chunk embeddings
3. Return top-k most similar chunks

**Config:**
```python
"dense_only": {
    "type": "dense",
    "top_k": 10,
}
```

### Sparse Retrieval (BM25)

Keyword-based search using BM25 algorithm.

```python
retriever = get_retriever("sparse_only")
results = retriever.retrieve("SEC compliance regulatory", top_k=10)
```

**How it works:**
1. Tokenize query and all chunks
2. Compute BM25 scores based on term frequency
3. Return top-k highest scoring chunks

**Config:**
```python
"sparse_only": {
    "type": "sparse",
    "top_k": 10,
}
```

### Hybrid Retrieval

Combines dense and sparse with configurable weighting.

```python
# 70% dense, 30% sparse (recommended)
retriever = get_retriever("hybrid_07")
results = retriever.retrieve("competition market share risks", top_k=10)
```

**Available Hybrid Configs:**

| Strategy | Alpha | Dense Weight | Sparse Weight |
|----------|-------|--------------|---------------|
| `hybrid_03` | 0.3 | 30% | 70% |
| `hybrid_05` | 0.5 | 50% | 50% |
| `hybrid_07` | 0.7 | 70% | 30% |
| `hybrid_09` | 0.9 | 90% | 10% |

**How it works:**
1. Get dense scores via vector similarity
2. Get sparse scores via BM25
3. Normalize both score sets
4. Combine using Reciprocal Rank Fusion (RRF)
5. Return top-k combined results

**Config:**
```python
"hybrid_07": {
    "type": "hybrid",
    "alpha": 0.7,
    "top_k": 10,
    "fusion": "rrf",
    "rrf_k": 60,
}
```

### With Reranking

Use a cross-encoder to rerank initial results.

```python
retriever = get_retriever("hybrid_rerank")
results = retriever.retrieve("supply chain risks", top_k=10)
```

**How it works:**
1. Retrieve top-20 using hybrid
2. Score each (query, chunk) pair with cross-encoder
3. Return top-10 after reranking

**Config:**
```python
"hybrid_rerank": {
    "type": "hybrid",
    "alpha": 0.7,
    "top_k": 20,
    "rerank": True,
    "rerank_model": "cross-encoder/ms-marco-MiniLM-L-6-v2",
    "rerank_top_k": 10,
}
```

---

## 📊 Compare Strategies

```python
from retrieval import compare_strategies

results = compare_strategies(
    query="What are the major risks?",
    ticker="AAPL"
)

for strategy, chunks in results.items():
    print(f"\n{strategy}: {len(chunks)} results")
    if chunks:
        print(f"  Top score: {chunks[0]['score']:.4f}")
```

---

## 📁 Result Format

Each result is a dictionary:

```python
{
    "chunk_id": "AAPL_2024_005",
    "text": "Full chunk text...",
    "score": 0.8234,
    "ticker": "AAPL",
    "year": 2024,
    "section_header": "Competition Risks",
    "metadata": {...}
}
```

---

## ⚙️ Configuration

Edit `config/retrieval_config.py`:

### Change Active Strategy

```python
ACTIVE_RETRIEVAL = "hybrid_07"
```

### BM25 Parameters

```python
BM25_CONFIG = {
    "k1": 1.5,       # Term frequency saturation
    "b": 0.75,       # Length normalization
    "epsilon": 0.25,
}
```

### Add Custom Strategy

```python
RETRIEVAL_STRATEGIES["my_hybrid"] = {
    "type": "hybrid",
    "alpha": 0.6,
    "top_k": 15,
    "fusion": "rrf",
    "rrf_k": 60,
    "description": "Custom balanced hybrid",
}
```

---

## 🔧 Custom Retriever

Extend `BaseRetriever`:

```python
from retrieval.base_retriever import BaseRetriever

class MyRetriever(BaseRetriever):
    def __init__(self, config, embedding_model, chunking_strategy):
        super().__init__(config, embedding_model, chunking_strategy)
        
    def retrieve(self, query: str, top_k: int = None, 
                 ticker: str = None) -> list:
        # Your retrieval logic
        results = []
        # ...
        return results
```

---

## 📈 Performance Tips

1. **Use hybrid**: Generally best for mixed queries
2. **Increase top_k for reranking**: Retrieve more, then filter
3. **Filter by ticker**: Reduces search space significantly
4. **Use appropriate alpha**: 
   - Keyword-heavy queries: lower alpha (0.3-0.5)
   - Semantic queries: higher alpha (0.7-0.9)

---

## 🔍 Filtering

### By Ticker

```python
results = retrieve("risks", ticker="AAPL")
```

### By Metadata

```python
from retrieval import get_retriever

retriever = get_retriever("hybrid_07")
results = retriever.retrieve(
    "technology risks",
    top_k=10,
    where={"sector": "technology"}
)
```

---

## ⚠️ Troubleshooting

### No Results

Check that:
1. Embeddings exist for the ticker/strategy
2. ChromaDB collection has data
3. Query is meaningful

```python
from embedding import get_vector_store

store = get_vector_store("bge", "hybrid")
print(f"Total chunks: {store.count()}")
```

### Poor Quality Results

- Try different retrieval strategy
- Adjust alpha for hybrid
- Enable reranking for better precision
- Check if query matches document vocabulary

### Slow Retrieval

- Reduce top_k
- Filter by ticker
- Use simpler strategy (dense or sparse only)
- Avoid reranking for large-scale queries

