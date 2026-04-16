from typing import Dict, List, Optional
from .base_chunker import BaseChunker
from .semantic_chunker import SemanticChunker
from .recursive_chunker import RecursiveChunker

class HybridChunker(BaseChunker):
    """Hybrid chunking: semantic first, recursive fallback."""

    def __init__(self, config: dict):
        super().__init__(config)
        semantic_config = {
            "type": "semantic",
            "min_chunk_size": config.get("min_chunk_size", 100),
            "max_chunk_size": config.get("max_chunk_size", 1500),
            "merge_small": True,
            "split_large": False,
        }
        recursive_config = {
            "type": "recursive",
            "chunk_size": config.get("max_chunk_size", 1500),
            "overlap": config.get("overlap", 200),
            "separators": config.get("separators", ["\n## ", "\n### ", "\n\n", "\n", ". ", " "]),
        }
        self.semantic_chunker = SemanticChunker(semantic_config)
        self.recursive_chunker = RecursiveChunker(recursive_config)
        self.max_size = config.get("max_chunk_size", 1500)
        self.context_window = config.get("context_window", 100)

    def chunk(self, text: str, metadata: Optional[Dict] = None) -> List[Dict]:
        """Hybrid chunking: semantic sections with recursive fallback."""
        metadata = metadata or {}
        semantic_chunks = self.semantic_chunker.chunk(text, metadata)
        final_chunks = []
        for chunk in semantic_chunks:
            chunk_text = chunk.get("text", "")
            if len(chunk_text) > self.max_size:
                sub_chunks = self.recursive_chunker.chunk(chunk_text, metadata)
                for sub_chunk in sub_chunks:
                    sub_chunk["section_header"] = chunk.get("section_header", "")
                    sub_chunk["risk_category"] = chunk.get("risk_category", "general")
                    sub_chunk["metadata"]["chunking_strategy"] = "hybrid"
                    sub_chunk["metadata"]["parent_strategy"] = "semantic+recursive"
                final_chunks.extend(sub_chunks)
            else:
                chunk["metadata"]["chunking_strategy"] = "hybrid"
                chunk["metadata"]["parent_strategy"] = "semantic"
                final_chunks.append(chunk)
        final_chunks = self._add_context(final_chunks)
        return final_chunks

    def _add_context(self, chunks: List[Dict]) -> List[Dict]:
        """Add context window from adjacent chunks."""
        if len(chunks) <= 1 or self.context_window == 0:
            return chunks
        for i, chunk in enumerate(chunks):
            context_prefix = ""
            context_suffix = ""
            if i > 0:
                prev_text = chunks[i - 1].get("text", "")
                if len(prev_text) > self.context_window:
                    context_prefix = prev_text[-self.context_window:]
            if i < len(chunks) - 1:
                next_text = chunks[i + 1].get("text", "")
                if len(next_text) > self.context_window:
                    context_suffix = next_text[:self.context_window]
            chunk["context_prefix"] = context_prefix
            chunk["context_suffix"] = context_suffix
            chunk["text_with_context"] = context_prefix + chunk["text"] + context_suffix
        return chunks
