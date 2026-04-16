"""FinSight RAG Q&A Dashboard."""
import os, time, sys
from pathlib import Path
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent))

from config.base_config import HF_TOKEN_AVAILABLE, HF_TOKEN
from data_pipeline.utils import get_cleaned_tickers

CONFIG = {
    "chunking": "hybrid",
    "embedding": "minilm",
    "retrieval": "hybrid_07",
    "retrieval_alpha": 0.7,
    "top_k": 4,
    "llm_model": "meta-llama/Llama-3.2-3B-Instruct",
    "max_new_tokens": 280,
    "temperature": 0.2,
}

GENERATION_PROMPT = """You are a financial analyst expert analyzing SEC 10-K filings.
Based on the following context from {ticker}'s 10-K filing, answer the question.

CONTEXT:
{context}

QUESTION: {question}

INSTRUCTIONS:
Provide your answer in the following EXACT format:

**Overview**
[2-3 sentence summary of the key points]

**Key Points**
- [First key point - one clear sentence]
- [Second key point - one clear sentence]
- [Third key point - one clear sentence]
- [Fourth key point - one clear sentence]
- [Fifth key point - one clear sentence]
- [Sixth key point - one clear sentence]

Rules:
- Use ONLY information from the provided context
- Each bullet must be a single, clear sentence
- Include 6-8 bullet points
- Do not use sub-bullets or nested lists
- Keep each bullet under 30 words

ANSWER:
"""

st.set_page_config(
    page_title="FinSight RAG",
    page_icon="F",
    layout="centered",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@300;400;500;600;700&family=IBM+Plex+Mono:wght@400;500&display=swap');
    :root {
        --bg-primary: #0d1117;
        --bg-secondary: #161b22;
        --bg-card: #21262d;
        --accent: #58a6ff;
        --accent-hover: #79b8ff;
        --accent-dim: #1f3a5f;
        --text-primary: #f0f6fc;
        --text-secondary: #8b949e;
        --text-muted: #6e7681;
        --border: #30363d;
        --success: #3fb950;
        --warning: #d29922;
        --error: #f85149;
    }
    .stApp { background: var(--bg-primary); }
    #MainMenu, footer, header {visibility: hidden;}
    .stDeployButton {display: none;}
    .main .block-container { padding: 2rem 2.5rem; max-width: 900px; }
    .app-header { text-align: center; padding: 1.5rem 0 2rem; border-bottom: 1px solid var(--border); margin-bottom: 2rem; }
    .app-title { font-family: 'IBM Plex Sans', sans-serif; font-size: 2rem; font-weight: 700; color: var(--text-primary); margin: 0; letter-spacing: -0.02em; }
    .app-title-icon { color: var(--accent); margin-right: 0.5rem; }
    .app-subtitle { font-family: 'IBM Plex Sans', sans-serif; font-size: 0.95rem; color: var(--text-secondary); margin-top: 0.5rem; font-weight: 400; }
    .question-section { margin-bottom: 1.5rem; }
    .section-label { font-family: 'IBM Plex Mono', monospace; font-size: 0.75rem; font-weight: 500; color: var(--accent); text-transform: uppercase; letter-spacing: 0.1em; margin-bottom: 0.75rem; }
    .stTextInput > div > div > input { background: var(--bg-secondary) !important; border: 1px solid var(--border) !important; border-radius: 8px !important; color: var(--text-primary) !important; font-family: 'IBM Plex Sans', sans-serif !important; font-size: 1rem !important; padding: 0.875rem 1rem !important; }
    .stTextInput > div > div > input:focus { border-color: var(--accent) !important; box-shadow: 0 0 0 3px var(--accent-dim) !important; }
    .stTextInput > div > div > input::placeholder { color: var(--text-muted) !important; }
    .stSelectbox > div > div { background: var(--bg-secondary) !important; border: 1px solid var(--border) !important; border-radius: 8px !important; }
    .stSelectbox [data-baseweb="select"] { background: var(--bg-secondary) !important; }
    .stButton > button { background: var(--accent) !important; color: var(--bg-primary) !important; border: none !important; border-radius: 8px !important; padding: 0.75rem 2rem !important; font-family: 'IBM Plex Sans', sans-serif !important; font-weight: 600 !important; font-size: 0.95rem !important; transition: all 0.2s ease !important; width: 100%; }
    .stButton > button:hover { background: var(--accent-hover) !important; transform: translateY(-1px) !important; }
    .answer-container { background: var(--bg-card); border: 1px solid var(--border); border-radius: 12px; padding: 1.75rem; margin-top: 1.5rem; }
    .answer-header { display: flex; align-items: center; gap: 0.5rem; margin-bottom: 1rem; padding-bottom: 0.75rem; border-bottom: 1px solid var(--border); }
    .answer-ticker { font-family: 'IBM Plex Mono', monospace; font-size: 0.85rem; font-weight: 500; color: var(--accent); background: var(--accent-dim); padding: 0.35rem 0.75rem; border-radius: 4px; }
    .answer-label { font-family: 'IBM Plex Sans', sans-serif; font-size: 0.9rem; color: var(--text-secondary); }
    .answer-content { font-family: 'IBM Plex Sans', sans-serif; color: var(--text-primary); line-height: 1.7; font-size: 0.95rem; }
    .answer-content h2, .answer-content strong { color: var(--accent); font-weight: 600; }
    .answer-content ul { margin: 0.75rem 0; padding-left: 1.25rem; }
    .answer-content li { margin: 0.5rem 0; color: var(--text-primary); }
    .metrics-row { display: flex; gap: 1rem; margin-top: 1.25rem; padding-top: 1rem; border-top: 1px solid var(--border); }
    .metric-box { flex: 1; text-align: center; padding: 0.75rem; background: var(--bg-secondary); border-radius: 8px; border: 1px solid var(--border); }
    .metric-value { font-family: 'IBM Plex Mono', monospace; font-size: 1.25rem; font-weight: 500; color: var(--accent); }
    .metric-label { font-family: 'IBM Plex Sans', sans-serif; font-size: 0.7rem; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.05em; margin-top: 0.25rem; }
    .streamlit-expanderHeader { font-family: 'IBM Plex Sans', sans-serif !important; font-size: 0.9rem !important; color: var(--text-secondary) !important; background: var(--bg-secondary) !important; border-radius: 8px !important; border: 1px solid var(--border) !important; }
    .streamlit-expanderContent { background: var(--bg-secondary) !important; border: 1px solid var(--border) !important; border-top: none !important; border-radius: 0 0 8px 8px !important; }
    section[data-testid="stSidebar"] { background: var(--bg-secondary) !important; border-right: 1px solid var(--border); }
    section[data-testid="stSidebar"] .block-container { padding: 2rem 1.5rem; }
    .sidebar-header { font-family: 'IBM Plex Sans', sans-serif; font-size: 1rem; font-weight: 600; color: var(--text-primary); margin-bottom: 1rem; }
    .config-info { font-family: 'IBM Plex Mono', monospace; font-size: 0.75rem; color: var(--text-muted); margin-top: 0.5rem; }
    .example-section { margin-top: 2rem; padding-top: 1.5rem; border-top: 1px solid var(--border); }
    .example-label { font-family: 'IBM Plex Sans', sans-serif; font-size: 0.85rem; color: var(--text-secondary); margin-bottom: 0.75rem; }
    .stButton > button[kind="secondary"] { background: var(--bg-secondary) !important; color: var(--text-secondary) !important; border: 1px solid var(--border) !important; font-size: 0.8rem !important; padding: 0.5rem 0.75rem !important; }
    .stButton > button[kind="secondary"]:hover { border-color: var(--accent) !important; color: var(--accent) !important; background: var(--bg-secondary) !important; }
    .stAlert { background: var(--bg-secondary) !important; border: 1px solid var(--border) !important; border-radius: 8px !important; }
    hr { border-color: var(--border) !important; margin: 1.5rem 0 !important; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_available_tickers():
    """Get list of processed tickers."""
    return get_cleaned_tickers()


@st.cache_resource
def load_embedder():
    """Load MiniLM embedder."""
    from embedding.model_embedders import get_embedder
    embedder = get_embedder("minilm")
    embedder.load_model()
    return embedder


@st.cache_resource
def get_hf_client():
    """Get HuggingFace Inference Client."""
    from huggingface_hub import InferenceClient
    return InferenceClient(token=HF_TOKEN)


def run_rag_query(ticker: str, question: str, config: dict) -> dict:
    """Run RAG query with fixed configuration."""
    start = time.time()
    from retrieval import retrieve

    retrieved = retrieve(
        query=question,
        strategy=config["retrieval"],
        embedding_model=config["embedding"],
        chunking_strategy=config["chunking"],
        top_k=config["top_k"],
        ticker=ticker.upper(),
    )

    if not retrieved:
        return {"answer": "No relevant information found for this query.", "sources": [], "latency": time.time() - start}

    context = "\n\n".join([f"[Source {i+1}] {r['text']}" for i, r in enumerate(retrieved)])
    prompt = GENERATION_PROMPT.format(ticker=ticker.upper(), context=context, question=question)
    client = get_hf_client()

    try:
        response = client.chat_completion(
            messages=[{"role": "user", "content": prompt}],
            model=config["llm_model"],
            max_tokens=config["max_new_tokens"],
            temperature=config["temperature"],
        )
        answer = response.choices[0].message.content
    except Exception:
        answer = client.text_generation(prompt, model=config["llm_model"], max_new_tokens=config["max_new_tokens"], temperature=config["temperature"])

    return {"answer": answer, "sources": retrieved, "latency": time.time() - start}


def main():
    """Main application."""
    st.markdown("""
        <div class="app-header">
            <h1 class="app-title"><span class="app-title-icon">F</span>FinSight RAG</h1>
            <p class="app-subtitle">AI-Powered SEC 10-K Risk Factor Analysis</p>
        </div>
    """, unsafe_allow_html=True)

    if not HF_TOKEN_AVAILABLE:
        st.error("HuggingFace token not configured. Add HF_TOKEN to your .env file.")
        st.stop()

    available_tickers = get_available_tickers()
    if not available_tickers:
        st.warning("No processed tickers available. Run the data pipeline first.")
        st.code("python scripts/run_data_pipeline.py", language="bash")
        st.stop()

    from embedding import get_vector_store
    try:
        store = get_vector_store(embedding_model=CONFIG["embedding"], chunking_strategy=CONFIG["chunking"])
        if store.count() == 0:
            st.warning("Vector store is empty. Run the embedding pipeline first.")
            st.code("python scripts/run_embedding_experiments.py", language="bash")
            st.stop()
    except Exception as e:
        st.error(f"Could not connect to vector store: {e}")
        st.stop()

    with st.sidebar:
        st.markdown('<div class="sidebar-header">Select Company</div>', unsafe_allow_html=True)
        ticker = st.selectbox("Ticker", options=available_tickers, index=0, label_visibility="collapsed")
        st.divider()
        st.markdown('<div class="sidebar-header">Configuration</div>', unsafe_allow_html=True)
        st.markdown(f"""
            <div class="config-info">
                <p>Model: Llama 3.2-3B</p>
                <p>Embedding: MiniLM</p>
                <p>Retrieval: Hybrid (a=0.7)</p>
                <p>Top-K: {CONFIG["top_k"]}</p>
            </div>
        """, unsafe_allow_html=True)

    if "question" not in st.session_state:
        st.session_state["question"] = ""

    st.markdown('<div class="section-label">Ask a Question</div>', unsafe_allow_html=True)
    question = st.text_input("Question", value=st.session_state.get("question", ""), placeholder="e.g., What are the main cybersecurity risks?", label_visibility="collapsed")
    ask_button = st.button("Ask", type="primary", use_container_width=True)

    if ask_button and question:
        if len(question.strip()) < 10:
            st.warning("Please enter a more detailed question (at least 10 characters).")
        else:
            with st.spinner("Analyzing SEC filings..."):
                try:
                    result = run_rag_query(ticker, question.strip(), CONFIG)
                    st.markdown("---")
                    st.markdown(f"""
                        <div class="answer-header">
                            <span class="answer-ticker">{ticker}</span>
                            <span class="answer-label">Analysis Result</span>
                        </div>
                    """, unsafe_allow_html=True)
                    st.markdown("### Answer")
                    st.markdown(result["answer"])

                    if result["sources"]:
                        with st.expander("View Sources"):
                            for i, source in enumerate(result["sources"], 1):
                                text_preview = source.get("text", "")[:300]
                                st.markdown(f"**[Source {i}]**")
                                st.markdown(f"{text_preview}...")
                                if i < len(result["sources"]):
                                    st.divider()

                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("Latency", f"{result['latency']:.1f}s")
                    with col2:
                        st.metric("Sources", len(result["sources"]))
                except Exception as e:
                    st.error(f"Error: {str(e)}")

    st.markdown("---")
    st.markdown('<div class="example-label">Try these example questions:</div>', unsafe_allow_html=True)
    examples = [
        "What are the main cybersecurity risks?",
        "What supply chain risks does the company face?",
        "What regulatory and compliance risks are mentioned?",
    ]
    cols = st.columns(len(examples))
    for col, example in zip(cols, examples):
        if col.button(example, key=f"ex_{example[:20]}", use_container_width=True):
            st.session_state["question"] = example
            st.rerun()


if __name__ == "__main__":
    main()
