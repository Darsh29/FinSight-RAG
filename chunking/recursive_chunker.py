from typing import Dict, List, Optional
from .base_chunker import BaseChunker

class RecursiveChunker(BaseChunker):
    """Recursive chunking with separator hierarchy."""

    def __init__(self, config: dict):
        super().__init__(config)
        self.chunk_size = config.get("chunk_size", 1000)
        self.overlap = config.get("overlap", 200)
        self.separators = config.get("separators", ["\n## ", "\n### ", "\n\n", "\n", ". ", " "])

    def _split_recursive(self, text: str, separators: List[str]) -> List[str]:
        """Recursively split text using separators."""
        if not text or not separators:
            return [text] if text else []
        if len(text) <= self.chunk_size:
            return [text]
        sep = separators[0]
        remaining_seps = separators[1:]
        if sep in text:
            parts = text.split(sep)
            if sep.strip():
                parts = [parts[0]] + [sep + p for p in parts[1:]]
        else:
            return self._split_recursive(text, remaining_seps)
        result = []
        for part in parts:
            if not part.strip():
                continue
            if len(part) <= self.chunk_size:
                result.append(part)
            else:
                sub_chunks = self._split_recursive(part, remaining_seps)
                result.extend(sub_chunks)
        return result

    def _add_overlap(self, chunks: List[str]) -> List[str]:
        """Add overlap between chunks."""
        if len(chunks) <= 1 or self.overlap == 0:
            return chunks
        result = []
        for i, chunk in enumerate(chunks):
            if i > 0 and self.overlap > 0:
                prev_chunk = chunks[i - 1]
                overlap_text = prev_chunk[-self.overlap:] if len(prev_chunk) > self.overlap else ""
                if overlap_text:
                    chunk = overlap_text + chunk
            result.append(chunk)
        return result

    def chunk(self, text: str, metadata: Optional[Dict] = None) -> List[Dict]:
        """Recursively chunk text."""
        metadata = metadata or {}
        if not text:
            return []
        raw_chunks = self._split_recursive(text, self.separators)
        chunks_with_overlap = self._add_overlap(raw_chunks)
        chunks = []
        for chunk_text in chunks_with_overlap:
            chunk_text = chunk_text.strip()
            if not chunk_text:
                continue
            chunks.append({
                "text": chunk_text,
                "char_count": len(chunk_text),
                "metadata": {**metadata, "chunking_strategy": "recursive", "chunk_size": self.chunk_size, "overlap": self.overlap}
            })
        return chunks
