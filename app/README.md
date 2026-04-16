# App Module

**FinSight Q&A Dashboard**

Simple, focused interface for SEC 10-K risk factor analysis.

---

## 🚀 Quick Start

```bash
cd finsight-rag
streamlit run app/qa_app.py
```

Opens at `http://localhost:8501`

---

## 📱 Dashboard Features

### Query Options

- **Ticker Selection**: Choose from processed S&P 500 companies
- **Risk Summary**: Auto-generated comprehensive risk overview
- **Custom Question**: Ask specific questions about risk factors

### Output

- **Structured Response**: Formatted analysis with citations
- **Performance Metrics**: Latency, citation coverage, chunks used
- **Source Viewer**: Expandable section showing retrieved chunks
- **JSON Export**: Download full results

---

## ⚙️ Fixed Configuration

The dashboard uses the optimal configuration from evaluation:

| Component | Setting |
|-----------|---------|
| **LLM Model** | llama-3.2-3b |
| **Chunking** | hybrid |
| **Embedding** | minilm |
| **Retrieval** | hybrid_07 |

---

## 🔧 Requirements

### HuggingFace Token

Create `.env` file in project root:

```env
HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxxx
```

### Processed Data

Run data pipeline first:

```bash
python scripts/run_data_pipeline.py
```

### Embeddings

Run embedding pipeline:

```bash
python scripts/run_embedding_experiments.py
```

---

## 💡 Example Questions

- "What are the main competition risks?"
- "What regulatory challenges does the company face?"
- "What are the cybersecurity and data protection risks?"
- "How might supply chain disruptions affect the business?"
- "What macroeconomic factors could impact revenue?"

---

## 🎨 UI

- Dark theme with teal accents
- Two-column layout (input / output)
- Responsive design
- Minimal, focused interface

---

## 📁 File Structure

```
app/
├── README.md     # This file
├── __init__.py   # Package init
└── qa_app.py     # Streamlit dashboard
```
