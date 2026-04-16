# Chunking Module

**Text Chunking Strategies for RAG**

This module provides multiple text chunking strategies for splitting SEC 10-K risk factor documents into chunks suitable for embedding and retrieval.

---

## 📋 Overview

Chunking is critical for RAG performance. Different strategies work better for different use cases:

| Strategy | Best For | Pros | Cons |
|----------|----------|------|------|
| `fixed_512` | Quick experiments | Simple, predictable | May split sentences |
| `fixed_1000` | Baseline | Good balance | No semantic awareness |
| `semantic` | Document structure | Preserves sections | Variable sizes |
| `recursive` | General use | Respects boundaries | May create small chunks |
| `hybrid` | Production | Best of both | More complex |

---

## 🚀 Quick Start

### Run Chunking Pipeline

```bash
python scripts/run_chunking_experiments.py
```

### Chunk Individual Ticker

```python
from chunking import chunk_ticker, get_chunker

# Using default strategy
result = chunk_ticker("AAPL")
print(f"Created {len(result['chunks'])} chunks")
print(f"Avg size: {result['stats']['avg_size']:.0f} chars")

# Using specific strategy
result = chunk_ticker("AAPL", strategy="semantic")
```

### Get Chunker Directly

```python
from chunking import get_chunker

chunker = get_chunker("hybrid")

text = open("cleaned.txt").read()
chunks = chunker.chunk(text, {"ticker": "AAPL", "year": 2024})

for i, chunk in enumerate(chunks):
    print(f"Chunk {i}: {len(chunk['text'])} chars")
```

---

## 📦 Available Strategies

### Fixed-Size Chunking

Simple character-based splitting with overlap.

```python
from chunking import get_chunker

# 512 characters with 50 overlap
chunker = get_chunker("fixed_512")
chunks = chunker.chunk(text, metadata)

# 1000 characters with 100 overlap  
chunker = get_chunker("fixed_1000")
chunks = chunker.chunk(text, metadata)
```

**Config:**
```python
"fixed_512": {
    "type": "fixed",
    "chunk_size": 512,
    "overlap": 50,
}
```

### Semantic Chunking

Splits on section headers (## and ###).

```python
chunker = get_chunker("semantic")
chunks = chunker.chunk(text, metadata)
```

**Features:**
- Recognizes `##` and `###` headers
- Preserves section integrity
- Merges small sections
- Splits large sections

**Config:**
```python
"semantic": {
    "type": "semantic",
    "min_chunk_size": 100,
    "max_chunk_size": 2000,
    "merge_small": True,
    "split_large": True,
}
```

### Recursive Chunking

Uses a hierarchy of separators to split text.

```python
chunker = get_chunker("recursive")
chunks = chunker.chunk(text, metadata)
```

**Separator Hierarchy:**
1. `\n## ` - Section headers
2. `\n### ` - Subsection headers
3. `\n\n` - Paragraph breaks
4. `\n` - Line breaks
5. `. ` - Sentences
6. ` ` - Words (last resort)

**Config:**
```python
"recursive": {
    "type": "recursive",
    "chunk_size": 1000,
    "overlap": 200,
    "separators": ["\n## ", "\n### ", "\n\n", "\n", ". ", " "],
}
```

### Hybrid Chunking

Combines semantic and recursive approaches.

```python
chunker = get_chunker("hybrid")
chunks = chunker.chunk(text, metadata)
```

**Process:**
1. First split by semantic boundaries (sections)
2. If sections too large, apply recursive splitting
3. Add context from previous chunk
4. Merge small adjacent chunks

**Config:**
```python
"hybrid": {
    "type": "hybrid",
    "semantic_first": True,
    "fallback": "recursive",
    "max_chunk_size": 1500,
    "min_chunk_size": 100,
    "overlap": 200,
    "context_window": 100,
}
```

---

## 📁 Output Format

Each chunk is a dictionary:

```python
{
    "chunk_id": "AAPL_2024_001",      # Unique identifier
    "text": "...",                     # Chunk content
    "ticker": "AAPL",                  # Source ticker
    "year": 2024,                      # Filing year
    "char_count": 847,                 # Character count
    "word_count": 142,                 # Word count
    "section_header": "Competition",   # Section if available
    "chunk_index": 1,                  # Position in document
    "strategy": "hybrid",              # Strategy used
}
```

Chunks are saved to `data/chunks/{strategy}/{TICKER}.json`.

---

## 📊 Compare Strategies

```python
from chunking import compare_strategies

# Compare on subset of tickers
comparison = compare_strategies(tickers=["AAPL", "MSFT", "GOOGL"])

for strategy, stats in comparison.items():
    print(f"{strategy}:")
    print(f"  Avg chunks: {stats['avg_chunk_count']:.1f}")
    print(f"  Avg size: {stats['avg_chunk_size']:.0f} chars")
    print(f"  Size range: {stats['min_size']} - {stats['max_size']}")
```

---

## ⚙️ Configuration

Edit `config/chunking_config.py`:

### Change Active Strategy

```python
ACTIVE_STRATEGY = "hybrid"  # Used when no strategy specified
```

### Add Custom Strategy

```python
CHUNKING_STRATEGIES["my_custom"] = {
    "type": "fixed",
    "chunk_size": 800,
    "overlap": 100,
    "description": "Custom 800-char chunks",
}
```

### Risk Categories

Chunks can be classified by risk type:

```python
RISK_CATEGORIES = {
    "competition": ["competition", "competitive", "competitors"],
    "regulatory": ["regulatory", "regulation", "compliance"],
    "cybersecurity": ["cybersecurity", "cyber", "data breach"],
    # ... more categories
}
```

---

## 🔧 Creating Custom Chunkers

Extend `BaseChunker`:

```python
from chunking.base_chunker import BaseChunker

class MyChunker(BaseChunker):
    def __init__(self, config: dict):
        super().__init__(config)
        self.my_param = config.get("my_param", 100)
    
    def chunk(self, text: str, metadata: dict) -> list:
        chunks = []
        # Your chunking logic here
        # ...
        return self._add_metadata(chunks, metadata)
```

---

## 📈 Statistics

Get chunking statistics:

```python
from chunking import get_chunker

chunker = get_chunker("hybrid")
chunks = chunker.chunk(text, metadata)
stats = chunker.get_stats(chunks)

print(f"Count: {stats['count']}")
print(f"Total chars: {stats['total_chars']}")
print(f"Avg size: {stats['avg_size']:.0f}")
print(f"Min/Max: {stats['min_size']} / {stats['max_size']}")
print(f"Std dev: {stats['std_size']:.1f}")
```

---

## 💡 Best Practices

1. **For search quality**: Use `hybrid` or `semantic` to preserve section context
2. **For speed**: Use `fixed_512` for faster embedding
3. **For long documents**: Use `recursive` with larger chunk sizes
4. **For evaluation**: Run all strategies and compare retrieval scores

---

## ⚠️ Troubleshooting

### Very Small Chunks
Increase `min_chunk_size` or enable `merge_small`:
```python
"min_chunk_size": 200,
"merge_small": True,
```

### Very Large Chunks
Decrease `max_chunk_size` or enable `split_large`:
```python
"max_chunk_size": 1500,
"split_large": True,
```

### Missing Sections
Semantic chunking requires `##` headers. Run the text cleaner with header normalization enabled.

