from typing import Dict, List, Optional
from .base_chunker import BaseChunker

class FixedChunker(BaseChunker):
    """Fixed-size chunking with configurable overlap."""

    def __init__(self, config: dict):
        super().__init__(config)
        self.chunk_size = config.get("chunk_size", 1000)
        self.overlap = config.get("overlap", 100)

    def chunk(self, text: str, metadata: Optional[Dict] = None) -> List[Dict]:
        """Split text into fixed-size chunks."""
        metadata = metadata or {}
        chunks = []
        if not text:
            return chunks
        start = 0
        while start < len(text):
            end = start + self.chunk_size
            if end < len(text):
                for sep in [". ", ".\n", "\n\n", "\n", " "]:
                    break_pos = text.rfind(sep, start, end)
                    if break_pos > start + self.chunk_size // 2:
                        end = break_pos + len(sep)
                        break
            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append({
                    "text": chunk_text,
                    "char_count": len(chunk_text),
                    "start_pos": start,
                    "end_pos": end,
                    "metadata": {**metadata, "chunking_strategy": "fixed", "chunk_size": self.chunk_size}
                })
            start = end - self.overlap
            if start >= len(text) - self.overlap:
                break
        return chunks
