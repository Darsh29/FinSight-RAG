from .base_config import HF_TOKEN, HF_TOKEN_AVAILABLE

LLM_MODELS = {
    "llama-3.2-1b": {
        "name": "meta-llama/Llama-3.2-1B-Instruct",
        "max_tokens": 1024,
        "temperature": 0.3,
        "requires_auth": True,
        "description": "Llama 3.2 1B - Fastest",
    },
    "llama-3.2-3b": {
        "name": "meta-llama/Llama-3.2-3B-Instruct",
        "max_tokens": 1024,
        "temperature": 0.3,
        "requires_auth": True,
        "description": "Llama 3.2 3B - Recommended",
    },
    "llama-3.1-8b": {
        "name": "meta-llama/Llama-3.1-8B-Instruct",
        "max_tokens": 2048,
        "temperature": 0.3,
        "requires_auth": True,
        "description": "Llama 3.1 8B - High quality",
    },
    "mistral-7b": {
        "name": "mistralai/Mistral-7B-Instruct-v0.3",
        "max_tokens": 2048,
        "temperature": 0.3,
        "requires_auth": True,
        "description": "Mistral 7B",
    },
    "gemma-2-2b": {
        "name": "google/gemma-2-2b-it",
        "max_tokens": 1024,
        "temperature": 0.3,
        "requires_auth": True,
        "description": "Gemma 2 2B - Efficient",
    },
    "gemma-2-9b": {
        "name": "google/gemma-2-9b-it",
        "max_tokens": 2048,
        "temperature": 0.3,
        "requires_auth": True,
        "description": "Gemma 2 9B - High quality",
    },
}

ACTIVE_LLM = "llama-3.2-3b"

GENERATION_CONFIG = {
    "temperature": 0.3,
    "top_p": 0.9,
    "repetition_penalty": 1.1,
    "do_sample": True,
}

CONTEXT_CONFIG = {
    "max_context_length": 4000,
    "include_chunk_headers": True,
    "chunk_separator": "\n\n---\n\n",
}

CITATION_CONFIG = {
    "format": "bracket",
    "require_citations": True,
    "validate_citations": True,
}

PROMPT_TEMPLATES = {
    "risk_summary": '''You are a financial analyst expert at analyzing SEC 10-K filings.

Analyze {ticker}'s Item 1A Risk Factors and create a comprehensive summary.

CONTEXT FROM 10-K FILING:
{context}

INSTRUCTIONS:
1. Write a 2-3 sentence overview summarizing the company's overall risk profile
2. Identify and list 6-8 KEY risk factors as bullet points
3. Each bullet point MUST end with a citation in [Source N] format
4. Focus on material risks that could significantly impact the business
5. Group similar risks together and prioritize by significance

FORMAT YOUR RESPONSE EXACTLY LIKE THIS:

## Overview
[2-3 sentences summarizing the overall risk landscape]

## Key Risk Factors

- [First major risk description - be specific and concise] [Source 1]
- [Second major risk description] [Source 2]
- [Third major risk description] [Source 3]
- [Fourth major risk description] [Source 4]
- [Fifth major risk description] [Source 5]
- [Sixth major risk description] [Source 6]

IMPORTANT:
- Only use information directly from the provided context
- Every bullet point MUST have a [Source N] citation
- Be specific about risks, not generic
- Use professional financial language''',

    "comparative": '''You are a financial analyst comparing risk factors across companies.

CONTEXT - Risk factors from multiple companies:
{context}

TASK:
Compare and contrast the risk profiles of these companies.

FORMAT YOUR RESPONSE:

## Common Risks (Shared Across Companies)
- [Risk shared by multiple companies] [Sources: TICKER1-1, TICKER2-3]

## Unique Risks by Company
### [TICKER1]
- [Unique risk] [Source: TICKER1-2]

### [TICKER2]
- [Unique risk] [Source: TICKER2-1]

## Risk Profile Comparison
[Brief analysis of which company has higher/lower risk exposure and why]

Include citations for all claims.''',

    "specific_query": '''You are a financial analyst answering questions about company risk factors.

CONTEXT FROM {ticker}'s 10-K FILING:
{context}

QUESTION: {query}

INSTRUCTIONS:
- Answer the question directly using only the provided context
- Include specific details and examples from the filing
- Cite your sources using [Source N] format
- If the context doesn't contain relevant information, say so

ANSWER:''',
}

def get_llm_config(model_name: str = None) -> dict:
    """Get configuration for an LLM model."""
    name = model_name or ACTIVE_LLM
    if name not in LLM_MODELS:
        raise ValueError(f"Unknown model: {name}. Available: {list(LLM_MODELS.keys())}")
    return LLM_MODELS[name]

def list_llm_models() -> list:
    """List all available LLM models."""
    return list(LLM_MODELS.keys())

def get_available_llms() -> list:
    """List LLMs available with current config."""
    if not HF_TOKEN_AVAILABLE:
        return []
    return list(LLM_MODELS.keys())

def get_prompt(template_name: str, **kwargs) -> str:
    """Get a formatted prompt template."""
    if template_name not in PROMPT_TEMPLATES:
        raise ValueError(f"Unknown template: {template_name}")
    return PROMPT_TEMPLATES[template_name].format(**kwargs)
