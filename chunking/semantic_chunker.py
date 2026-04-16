import re
from typing import Dict, List, Optional
from .base_chunker import BaseChunker
from config.chunking_config import RISK_CATEGORIES

class SemanticChunker(BaseChunker):
    """Section-based semantic chunking."""

    def __init__(self, config: dict):
        super().__init__(config)
        self.min_size = config.get("min_chunk_size", 100)
        self.max_size = config.get("max_chunk_size", 2000)
        self.merge_small = config.get("merge_small", True)
        self.split_large = config.get("split_large", True)

    def _identify_sections(self, text: str) -> List[Dict]:
        """Identify section boundaries from headers."""
        sections = []
        header_pattern = r'^(#{2,3})\s+(.+?)$'
        headers = []
        for match in re.finditer(header_pattern, text, re.MULTILINE):
            headers.append({"start": match.start(), "end": match.end(), "header": match.group(2).strip(), "level": len(match.group(1))})
        if not headers:
            return [{"start": 0, "end": len(text), "header": "Risk Factors", "level": 2, "content": text}]
        for i, header in enumerate(headers):
            section_start = header["start"]
            section_end = headers[i + 1]["start"] if i + 1 < len(headers) else len(text)
            content_start = header["end"] + 1
            content = text[content_start:section_end].strip()
            sections.append({"start": section_start, "end": section_end, "header": header["header"], "level": header["level"], "content": content})
        return sections

    def _extract_risk_category(self, text: str) -> str:
        """Extract risk category from chunk content."""
        text_lower = text.lower()
        for category, keywords in RISK_CATEGORIES.items():
            if any(kw in text_lower for kw in keywords):
                return category
        return "general"

    def chunk(self, text: str, metadata: Optional[Dict] = None) -> List[Dict]:
        """Chunk text by semantic sections."""
        metadata = metadata or {}
        chunks = []
        sections = self._identify_sections(text)
        for section in sections:
            content = section["content"]
            header = section["header"]
            if not content or len(content) < self.min_size // 2:
                continue
            if len(content) > self.max_size and self.split_large:
                paragraphs = content.split("\n\n")
                current_chunk = []
                current_size = 0
                for para in paragraphs:
                    if current_size + len(para) > self.max_size and current_chunk:
                        chunk_text = "\n\n".join(current_chunk)
                        chunks.append(self._make_chunk(chunk_text, header, metadata, is_split=True))
                        current_chunk = [para]
                        current_size = len(para)
                    else:
                        current_chunk.append(para)
                        current_size += len(para)
                if current_chunk:
                    chunk_text = "\n\n".join(current_chunk)
                    chunks.append(self._make_chunk(chunk_text, header, metadata, is_split=True))
            else:
                chunks.append(self._make_chunk(content, header, metadata))
        if self.merge_small:
            chunks = self._merge_small_chunks(chunks)
        return chunks

    def _make_chunk(self, text: str, header: str, metadata: dict, is_split: bool = False) -> Dict:
        """Create a chunk dict."""
        return {
            "text": text,
            "char_count": len(text),
            "section_header": header,
            "risk_category": self._extract_risk_category(text),
            "is_split": is_split,
            "metadata": {**metadata, "chunking_strategy": "semantic", "section": header}
        }

    def _merge_small_chunks(self, chunks: List[Dict]) -> List[Dict]:
        """Merge chunks that are too small."""
        if len(chunks) < 2:
            return chunks
        merged = []
        i = 0
        while i < len(chunks):
            chunk = chunks[i]
            if chunk["char_count"] < self.min_size and i + 1 < len(chunks):
                next_chunk = chunks[i + 1]
                combined_size = chunk["char_count"] + next_chunk["char_count"]
                if combined_size <= self.max_size:
                    merged_text = chunk["text"] + "\n\n" + next_chunk["text"]
                    merged.append({
                        "text": merged_text,
                        "char_count": len(merged_text),
                        "section_header": chunk["section_header"],
                        "risk_category": chunk["risk_category"],
                        "is_merged": True,
                        "metadata": chunk["metadata"],
                    })
                    i += 2
                    continue
            merged.append(chunk)
            i += 1
        return merged
