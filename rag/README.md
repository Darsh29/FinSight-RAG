# RAG Module

**Retrieval-Augmented Generation Pipeline**

This module orchestrates the full RAG pipeline: retrieve relevant chunks, build context, generate response with citations.

---

## 📋 Overview

The RAG pipeline flow:

```
Query → Retrieve Chunks → Build Context → Generate (LLM) → Response with Citations
```

---

## 🚀 Quick Start

### Basic Usage

```python
from rag import run_rag

# Risk summary for a ticker
result = run_rag(ticker="AAPL", query_type="risk_summary")

if result["success"]:
    print(result["response"])
    print(f"\nLatency: {result['metrics']['latency_seconds']}s")
    print(f"Citations: {result['metrics']['citation_count']}")
```

### Custom Query

```python
result = run_rag(
    ticker="NVDA",
    query_type="specific_query",
    query="What are the AI chip competition risks?",
    llm_model="llama-3.2-3b",
    retrieval_strategy="hybrid_07",
    embedding_model="bge",
)

print(result["response"])
```

---

## 📦 Components

### RAG Pipeline Class

```python
from rag import RAGPipeline

pipeline = RAGPipeline(
    llm_model="llama-3.2-3b",
    retrieval_strategy="hybrid_07",
    embedding_model="bge",
    chunking_strategy="hybrid",
)

# Retrieve chunks
chunks = pipeline.retrieve("competition risks", ticker="AAPL", top_k=8)

# Full pipeline
result = pipeline.run(
    ticker="AAPL",
    query_type="risk_summary",
)
```

### LLM Client

Interfaces with HuggingFace Inference API.

```python
from rag.llm_client import generate

response = generate(
    prompt="Summarize the following risk factors...",
    model="llama-3.2-3b"
)
print(response)
```

**Available Models:**

| Model | Size | Quality | Speed |
|-------|------|---------|-------|
| `llama-3.2-1b` | 1B | Basic | Fastest |
| `llama-3.2-3b` | 3B | Good | Fast |
| `llama-3.1-8b` | 8B | Excellent | Medium |
| `mistral-7b` | 7B | Excellent | Medium |
| `gemma-2-2b` | 2B | Good | Fast |
| `gemma-2-9b` | 9B | Excellent | Slower |

### Citation Manager

Tracks and validates source citations.

```python
from rag.citation_manager import CitationManager, build_context

# Create manager for a ticker
manager = CitationManager("AAPL")

# Build context from chunks
chunks = [...]  # Retrieved chunks
context = build_context(chunks, manager, max_length=4000)

# After generation, validate citations
coverage = manager.get_coverage(response_text)
print(f"Citation coverage: {coverage['coverage_percent']}%")

# Get formatted source list
sources = manager.get_source_list()
print(sources)
```

---

## 📝 Query Types

### Risk Summary

Generates a comprehensive risk overview.

```python
result = run_rag(ticker="AAPL", query_type="risk_summary")
```

**Output format:**
```
## Overview
[2-3 sentences summarizing the overall risk landscape]

## Key Risk Factors
• [Risk 1] [Source 1]
• [Risk 2] [Source 2]
...
```

### Specific Query

Answers a custom question.

```python
result = run_rag(
    ticker="AAPL",
    query_type="specific_query",
    query="What supply chain risks does the company face?"
)
```

### Comparative Analysis

Compare risks across multiple companies (coming soon).

---

## 📊 Response Format

```python
{
    "success": True,
    "ticker": "AAPL",
    "query_type": "risk_summary",
    "response": "## Overview\n...",
    "citations": {
        "1": {"chunk_id": "AAPL_2024_005", "text": "..."},
        "2": {"chunk_id": "AAPL_2024_012", "text": "..."},
    },
    "source_list": "## Sources\n[1] AAPL_2024_005: ...\n...",
    "metrics": {
        "latency_seconds": 3.45,
        "chunks_retrieved": 8,
        "context_length": 3856,
        "response_length": 1247,
        "citation_count": 6,
        "coverage_percent": 85.7,
    },
    "config": {
        "llm_model": "llama-3.2-3b",
        "retrieval_strategy": "hybrid_07",
        "embedding_model": "bge",
        "chunking_strategy": "hybrid",
    }
}
```

---

## 💾 Save Results

```python
from rag import run_rag, save_result

result = run_rag(ticker="AAPL", query_type="risk_summary")
path = save_result(result)
print(f"Saved to: {path}")
```

Results saved to: `results/rag/{config}/TICKER_query_type.json`

---

## ⚙️ Configuration

Edit `config/rag_config.py`:

### Change Active LLM

```python
ACTIVE_LLM = "llama-3.2-3b"
```

### Generation Parameters

```python
GENERATION_CONFIG = {
    "temperature": 0.3,      # Lower = more deterministic
    "top_p": 0.9,           # Nucleus sampling
    "repetition_penalty": 1.1,
    "do_sample": True,
}
```

### Context Settings

```python
CONTEXT_CONFIG = {
    "max_context_length": 4000,     # Max chars for LLM
    "include_chunk_headers": True,
    "chunk_separator": "\n\n---\n\n",
}
```

### Citation Settings

```python
CITATION_CONFIG = {
    "format": "bracket",      # [Source 1], [Source 2]
    "require_citations": True,
    "validate_citations": True,
}
```

---

## 📋 Prompt Templates

Prompts are defined in `config/rag_config.py`:

### Risk Summary Prompt

```python
PROMPT_TEMPLATES["risk_summary"] = '''
You are a financial analyst expert...

CONTEXT FROM 10-K FILING:
{context}

INSTRUCTIONS:
1. Write a 2-3 sentence overview...
2. Identify 6-8 KEY risk factors...
...
'''
```

### Custom Query Prompt

```python
PROMPT_TEMPLATES["specific_query"] = '''
CONTEXT FROM {ticker}'s 10-K FILING:
{context}

QUESTION: {query}

INSTRUCTIONS:
- Answer directly using only the provided context
- Include citations in [Source N] format
...
'''
```

### Create Custom Prompt

```python
from config.rag_config import get_prompt

# Get formatted prompt
prompt = get_prompt(
    "specific_query",
    ticker="AAPL",
    context="...",
    query="What are the competition risks?"
)
```

---

## 🔧 Environment Setup

### HuggingFace Token

Required for LLM access. Create `.env` file:

```env
HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxxx
```

Get token from: https://huggingface.co/settings/tokens

### Verify Setup

```python
from config.base_config import HF_TOKEN_AVAILABLE
from config.rag_config import get_available_llms

print(f"HF Token configured: {HF_TOKEN_AVAILABLE}")
print(f"Available LLMs: {get_available_llms()}")
```

---

## 📈 Evaluation

Run evaluation across configurations:

```python
from rag.evaluator import evaluate_rag

results = evaluate_rag(
    tickers=["AAPL", "MSFT", "GOOGL"],
    query_types=["risk_summary", "specific_query"],
    llm_models=["llama-3.2-3b", "mistral-7b"],
)

# Results include latency, citation coverage, etc.
```

---

## ⚠️ Troubleshooting

### "HF_TOKEN not set"

Create `.env` file with your HuggingFace token:
```env
HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxxx
```

### "Model not available"

Some models require accepting license on HuggingFace:
1. Go to model page (e.g., meta-llama/Llama-3.2-3B-Instruct)
2. Accept the license agreement
3. Try again

### Slow Generation

- Use smaller model (`llama-3.2-1b` or `gemma-2-2b`)
- Reduce `max_context_length`
- Retrieve fewer chunks

### No Citations in Response

- Prompt explicitly requires citations
- If LLM ignores, try lower temperature
- Use a different model

### Context Too Long

Reduce chunks retrieved or max context:
```python
result = pipeline.run(ticker="AAPL", top_k=5)  # Fewer chunks
```

Or in config:
```python
CONTEXT_CONFIG = {
    "max_context_length": 3000,  # Reduce from 4000
}
```

