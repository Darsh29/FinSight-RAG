CHUNKING_STRATEGIES = {
    "fixed_512": {
        "type": "fixed",
        "chunk_size": 512,
        "overlap": 50,
        "description": "Fixed 512-char chunks with 50-char overlap",
    },
    "fixed_1000": {
        "type": "fixed",
        "chunk_size": 1000,
        "overlap": 100,
        "description": "Fixed 1000-char chunks with 100-char overlap",
    },
    "fixed_1500": {
        "type": "fixed",
        "chunk_size": 1500,
        "overlap": 150,
        "description": "Fixed 1500-char chunks with 150-char overlap",
    },
    "semantic": {
        "type": "semantic",
        "min_chunk_size": 100,
        "max_chunk_size": 2000,
        "merge_small": True,
        "split_large": True,
        "description": "Section-based using ## and ### headers",
    },
    "recursive": {
        "type": "recursive",
        "chunk_size": 1000,
        "overlap": 200,
        "separators": ["\n## ", "\n### ", "\n\n", "\n", ". ", " "],
        "description": "Recursive splitting with separator hierarchy",
    },
    "recursive_large": {
        "type": "recursive",
        "chunk_size": 1500,
        "overlap": 200,
        "separators": ["\n## ", "\n### ", "\n\n", "\n", ". ", " "],
        "description": "Recursive splitting with larger chunks",
    },
    "hybrid": {
        "type": "hybrid",
        "semantic_first": True,
        "fallback": "recursive",
        "max_chunk_size": 1500,
        "min_chunk_size": 100,
        "overlap": 200,
        "context_window": 100,
        "separators": ["\n## ", "\n### ", "\n\n", "\n", ". ", " "],
        "description": "Semantic first, recursive fallback for large sections",
    },
    "late": {
        "type": "late",
        "boundary_detection": "sentence",
        "min_chunk_size": 200,
        "max_chunk_size": 1500,
        "embedding_threshold": 0.3,
        "description": "Late chunking - boundary detection after embedding",
    },
}

ACTIVE_STRATEGY = "hybrid"
ACTIVE_CHUNKING_STRATEGY = ACTIVE_STRATEGY

SEMANTIC_SECTION_PATTERNS = [
    r'^## .+$',
    r'^### .+$',
    r'^(?:Risks?\s+(?:Related|Relating)\s+to)',
    r'^(?:Our\s+)?(?:\w+\s+){1,3}Risks?$',
]

RISK_CATEGORIES = {
    "competition": ["competition", "competitive", "competitors", "market share"],
    "regulatory": ["regulatory", "regulation", "compliance", "government", "law"],
    "cybersecurity": ["cybersecurity", "cyber", "data breach", "security", "hacking"],
    "supply_chain": ["supply chain", "supplier", "manufacturing", "logistics"],
    "financial": ["financial", "liquidity", "credit", "debt", "capital"],
    "operational": ["operational", "operations", "infrastructure", "facilities"],
    "technology": ["technology", "technological", "innovation", "obsolescence"],
    "legal": ["litigation", "lawsuit", "legal", "intellectual property", "patent"],
    "macroeconomic": ["economic", "recession", "inflation", "interest rate", "gdp"],
    "talent": ["employees", "talent", "workforce", "labor", "human capital"],
}

def get_strategy_config(strategy_name: str = None) -> dict:
    """Get configuration for a strategy."""
    name = strategy_name or ACTIVE_STRATEGY
    if name not in CHUNKING_STRATEGIES:
        raise ValueError(f"Unknown strategy: {name}. Available: {list(CHUNKING_STRATEGIES.keys())}")
    return CHUNKING_STRATEGIES[name]

def get_chunking_config(strategy_name: str = None) -> dict:
    """Alias for get_strategy_config."""
    return get_strategy_config(strategy_name)

def list_strategies() -> list:
    """List all available strategies."""
    return list(CHUNKING_STRATEGIES.keys())
