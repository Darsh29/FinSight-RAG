import logging
from typing import Dict
from huggingface_hub import InferenceClient
from config.base_config import HF_TOKEN, HF_TOKEN_AVAILABLE
from config.rag_config import LLM_MODELS, ACTIVE_LLM, GENERATION_CONFIG, get_llm_config

logger = logging.getLogger(__name__)
_clients: Dict[str, InferenceClient] = {}
HFInferenceClient = InferenceClient

def get_llm_client(model_name: str = None) -> InferenceClient:
    """Get or create an Inference API client."""
    name = model_name or ACTIVE_LLM
    if name in _clients:
        return _clients[name]
    if not HF_TOKEN_AVAILABLE:
        raise ValueError("HF_TOKEN required")
    config = get_llm_config(name)
    client = InferenceClient(model=config["name"], token=HF_TOKEN)
    _clients[name] = client
    return client

def generate(prompt: str, model_name: str = None, max_tokens: int = None, temperature: float = None) -> str:
    """Generate text using HuggingFace Inference API."""
    name = model_name or ACTIVE_LLM
    config = get_llm_config(name)
    max_tokens = max_tokens or config.get("max_tokens", 1024)
    temperature = temperature or config.get("temperature", GENERATION_CONFIG["temperature"])
    client = get_llm_client(name)
    try:
        response = client.chat_completion(messages=[{"role": "user", "content": prompt}], max_tokens=max_tokens, temperature=temperature, top_p=GENERATION_CONFIG.get("top_p", 0.9))
        return response.choices[0].message.content
    except Exception:
        return client.text_generation(prompt, max_new_tokens=max_tokens, temperature=temperature, do_sample=True)

def check_model_availability(model_name: str = None) -> Dict:
    """Check if a model is available."""
    name = model_name or ACTIVE_LLM
    if name not in LLM_MODELS:
        return {"available": False, "reason": f"Unknown model: {name}"}
    if not HF_TOKEN_AVAILABLE:
        return {"available": False, "reason": "HF_TOKEN not set"}
    try:
        client = get_llm_client(name)
        client.chat_completion(messages=[{"role": "user", "content": "Hi"}], max_tokens=5)
        return {"available": True, "reason": "OK"}
    except Exception as e:
        return {"available": False, "reason": str(e)}

def get_client(model_name: str = None) -> InferenceClient:
    """Alias for get_llm_client."""
    return get_llm_client(model_name)
