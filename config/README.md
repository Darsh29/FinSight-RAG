# Config Module

**Centralized Configuration for FinSight RAG**

All pipeline settings are defined here. Change strategies without modifying code.

---

## 📁 Configuration Files

| File | Purpose |
|------|---------|
| `base_config.py` | Paths, logging, S&P 500 tickers |
| `data_config.py` | SEC EDGAR settings, cleaning config |
| `chunking_config.py` | Chunking strategies |
| `embedding_config.py` | Embedding models, ChromaDB |
| `retrieval_config.py` | Retrieval strategies, BM25 |
| `rag_config.py` | LLM models, prompts |
| `eval_config.py` | Evaluation settings, test queries |

---

## 🚀 Quick Configuration

### Change Active Strategy

Edit the `ACTIVE_*` variable in each config file:

```python
# config/chunking_config.py
ACTIVE_STRATEGY = "hybrid"  # Options: fixed_512, fixed_1000, semantic, recursive, hybrid

# config/embedding_config.py
ACTIVE_EMBEDDING = "bge"  # Options: bge, minilm, mpnet, finbert, e5

# config/retrieval_config.py
ACTIVE_RETRIEVAL = "hybrid_07"  # Options: dense_only, sparse_only, hybrid_03/05/07/09

# config/rag_config.py
ACTIVE_LLM = "llama-3.2-3b"  # Options: llama-3.2-1b/3b, llama-3.1-8b, mistral-7b
```

---

## 📦 base_config.py

### Directory Structure

```python
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"

# Data subdirectories
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
CLEANED_DATA_DIR = DATA_DIR / "cleaned"
CHUNKS_DIR = DATA_DIR / "chunks"
EMBEDDINGS_DIR = DATA_DIR / "embeddings"
```

### S&P 500 Tickers

```python
SP500_TICKERS = {
    "technology": ["AAPL", "MSFT", "NVDA", ...],
    "financials": ["JPM", "BAC", "GS", ...],
    "healthcare": ["UNH", "JNJ", "PFE", ...],
    # ... 11 sectors total
}

# Helper functions
from config.base_config import (
    SP500_TICKER_LIST,    # Flat list of all tickers
    get_sector,           # Get sector for a ticker
    get_sector_tickers,   # Get tickers in a sector
)
```

### Logging

```python
from config.base_config import setup_logging

logger = setup_logging("my_module")
logger.info("Pipeline started")
```

### Environment Variables

```python
HF_TOKEN = os.getenv("HF_TOKEN", "")
HF_TOKEN_AVAILABLE = bool(HF_TOKEN)
```

---

## 📦 data_config.py

### SEC EDGAR Settings

```python
SEC_BASE_URL = "https://www.sec.gov"
SEC_HEADERS = {
    "User-Agent": "Your Name your@email.com",
}
SEC_RATE_LIMIT_DELAY = 0.1  # 10 requests/second

FALLBACK_YEARS = [2024, 2023, 2022]  # Years to try for filings
```

### Cleaning Configuration

```python
CLEANING_CONFIG = {
    "table_strategy": "summarize",    # "keep", "remove", "summarize"
    "remove_legal_boilerplate": True,
    "normalize_headers": True,
    "deduplicate_paragraphs": True,
    "min_paragraph_length": 50,
    "max_paragraph_length": 5000,
    "similarity_threshold": 0.9,
}
```

### Boilerplate Patterns

```python
LEGAL_BOILERPLATE_PATTERNS = [
    r"forward.?looking\s+statements?",
    r"safe\s+harbor",
    r"private\s+securities\s+litigation",
]
```

---

## 📦 chunking_config.py

### Strategy Definitions

```python
CHUNKING_STRATEGIES = {
    "fixed_512": {
        "type": "fixed",
        "chunk_size": 512,
        "overlap": 50,
    },
    "semantic": {
        "type": "semantic",
        "min_chunk_size": 100,
        "max_chunk_size": 2000,
    },
    "hybrid": {
        "type": "hybrid",
        "semantic_first": True,
        "fallback": "recursive",
        "max_chunk_size": 1500,
    },
}
```

### Section Patterns

```python
SEMANTIC_SECTION_PATTERNS = [
    r'^## .+$',                  # Headers
    r'^(?:Risks?\s+Related)',    # Risk sections
]
```

### Risk Categories

```python
RISK_CATEGORIES = {
    "competition": ["competition", "competitive", "competitors"],
    "regulatory": ["regulatory", "regulation", "compliance"],
    "cybersecurity": ["cybersecurity", "cyber", "data breach"],
    # ... more categories
}
```

---

## 📦 embedding_config.py

### Model Definitions

```python
EMBEDDING_MODELS = {
    "bge": {
        "name": "BAAI/bge-small-en-v1.5",
        "dimension": 384,
        "normalize": True,
        "batch_size": 32,
    },
    "minilm": {
        "name": "sentence-transformers/all-MiniLM-L6-v2",
        "dimension": 384,
        "normalize": True,
        "batch_size": 64,
    },
    # ... more models
}
```

### ChromaDB Settings

```python
CHROMA_SETTINGS = {
    "persist_directory": str(EMBEDDINGS_DIR),
    "collection_prefix": "finsight",
    "distance_metric": "cosine",
}
```

---

## 📦 retrieval_config.py

### Strategy Definitions

```python
RETRIEVAL_STRATEGIES = {
    "dense_only": {
        "type": "dense",
        "top_k": 10,
    },
    "sparse_only": {
        "type": "sparse",
        "top_k": 10,
    },
    "hybrid_07": {
        "type": "hybrid",
        "alpha": 0.7,
        "top_k": 10,
        "fusion": "rrf",
        "rrf_k": 60,
    },
}
```

### BM25 Parameters

```python
BM25_CONFIG = {
    "k1": 1.5,
    "b": 0.75,
    "epsilon": 0.25,
}
```

### Reranking Models

```python
RERANK_MODELS = {
    "ms-marco-mini": {
        "name": "cross-encoder/ms-marco-MiniLM-L-6-v2",
        "max_length": 512,
    },
}
```

---

## 📦 rag_config.py

### LLM Models

```python
LLM_MODELS = {
    "llama-3.2-3b": {
        "name": "meta-llama/Llama-3.2-3B-Instruct",
        "max_tokens": 1024,
        "temperature": 0.3,
        "requires_auth": True,
    },
    # ... more models
}
```

### Generation Parameters

```python
GENERATION_CONFIG = {
    "temperature": 0.3,
    "top_p": 0.9,
    "repetition_penalty": 1.1,
    "do_sample": True,
}
```

### Context Settings

```python
CONTEXT_CONFIG = {
    "max_context_length": 4000,
    "include_chunk_headers": True,
    "chunk_separator": "\n\n---\n\n",
}
```

### Prompt Templates

```python
PROMPT_TEMPLATES = {
    "risk_summary": '''You are a financial analyst...
    
    CONTEXT FROM 10-K FILING:
    {context}
    
    ...''',
    "specific_query": '''...{query}...''',
}
```

---

## 📦 eval_config.py

### Test Queries

```python
TEST_QUERIES = {
    "competition": "What are the main competition risks?",
    "regulatory": "What regulatory risks does the company face?",
    "cybersecurity": "What are the cybersecurity risks?",
    # ... more queries
}
```

### Test Tickers

```python
TEST_TICKERS = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA",  # Tech
    "JPM", "BAC", "GS",                        # Finance
    "JNJ", "PFE", "UNH",                       # Healthcare
]
```

### Evaluation Settings

```python
EVAL_CONFIG = {
    "results_format": "json",
    "auto_save": True,
    "baseline_strategy": {
        "chunking": "fixed_1000",
        "embedding": "bge",
        "retrieval": "hybrid_07",
    },
}
```

---

## 🔧 Usage Examples

### Get Configuration

```python
from config.chunking_config import get_strategy_config, list_strategies
from config.embedding_config import get_embedding_config, list_embedding_models
from config.retrieval_config import get_retrieval_config, list_retrieval_strategies
from config.rag_config import get_llm_config, list_llm_models

# Get specific config
chunk_config = get_strategy_config("hybrid")
embed_config = get_embedding_config("bge")
ret_config = get_retrieval_config("hybrid_07")
llm_config = get_llm_config("llama-3.2-3b")

# List all options
print(list_strategies())  # ['fixed_512', 'semantic', ...]
print(list_embedding_models())  # ['bge', 'minilm', ...]
```

### Get Prompt

```python
from config.rag_config import get_prompt

prompt = get_prompt(
    "risk_summary",
    ticker="AAPL",
    context="Context text here..."
)
```

---

## ➕ Adding Custom Configurations

### Add New Chunking Strategy

```python
# In chunking_config.py
CHUNKING_STRATEGIES["my_strategy"] = {
    "type": "fixed",
    "chunk_size": 750,
    "overlap": 75,
    "description": "Custom 750-char chunks",
}
```

### Add New Embedding Model

```python
# In embedding_config.py
EMBEDDING_MODELS["my_model"] = {
    "name": "my-org/my-model",
    "dimension": 512,
    "normalize": True,
    "batch_size": 16,
}
```

### Add New LLM

```python
# In rag_config.py
LLM_MODELS["my_llm"] = {
    "name": "my-org/my-llm",
    "max_tokens": 2048,
    "temperature": 0.3,
    "requires_auth": True,
}
```

---

## 🌍 Environment Variables

Create `.env` in project root:

```env
# Required for LLM access
HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxxx

# Optional: Override SEC user agent
SEC_USER_AGENT="Your Name your@email.com"
```

Access in code:

```python
import os
from dotenv import load_dotenv

load_dotenv()
token = os.getenv("HF_TOKEN")
```

