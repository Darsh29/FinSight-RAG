import re
from typing import Dict, List
from dataclasses import dataclass, field

@dataclass
class Citation:
    """Represents a single citation."""
    id: int
    chunk_id: str
    text_preview: str
    ticker: str
    metadata: Dict = field(default_factory=dict)

class CitationManager:
    """Manages citations in RAG pipeline."""

    def __init__(self, ticker: str):
        self.ticker = ticker.upper()
        self.citations: Dict[int, Citation] = {}
        self._next_id = 1

    def add_chunk(self, chunk: Dict) -> int:
        """Add a chunk and return citation ID."""
        citation_id = self._next_id
        self._next_id += 1
        text = chunk.get("text", "")
        preview = text[:150].replace("\n", " ").strip()
        if len(text) > 150:
            preview += "..."
        self.citations[citation_id] = Citation(id=citation_id, chunk_id=chunk.get("chunk_id", ""), text_preview=preview, ticker=self.ticker, metadata=chunk.get("metadata", {}))
        return citation_id

    def get_source_list(self) -> str:
        """Generate formatted source list."""
        if not self.citations:
            return "No sources cited."
        lines = ["## Sources", ""]
        for cid, citation in sorted(self.citations.items()):
            lines.append(f"**[Source {cid}]** {self.ticker} 10-K Item 1A")
            lines.append(f"  - Chunk: `{citation.chunk_id}`")
            lines.append(f"  - Preview: \"{citation.text_preview}\"")
            lines.append("")
        return "\n".join(lines)

    def get_coverage(self, text: str) -> Dict:
        """Analyze citation coverage in generated text."""
        pattern = r'\[Source\s*(\d+)\]'
        found = re.findall(pattern, text)
        used_ids = set(int(c) for c in found)
        bullets = re.findall(r'^[\s]*[-*]\s*(.+)$', text, re.MULTILINE)
        cited_bullets = sum(1 for b in bullets if re.search(pattern, b))
        total_bullets = len(bullets)
        coverage = (cited_bullets / total_bullets * 100) if total_bullets > 0 else 0
        return {"total_bullets": total_bullets, "cited_bullets": cited_bullets, "coverage_percent": round(coverage, 1), "citations_used": sorted(used_ids), "citations_available": len(self.citations)}

    def to_dict(self) -> Dict:
        """Export as dictionary."""
        return {"ticker": self.ticker, "citations": {cid: {"chunk_id": c.chunk_id, "preview": c.text_preview} for cid, c in self.citations.items()}}

def build_context(chunks: List[Dict], citation_manager: CitationManager, max_length: int = 4000) -> str:
    """Build context string from chunks with citation markers."""
    parts = []
    current_length = 0
    for chunk in chunks:
        citation_id = citation_manager.add_chunk(chunk)
        text = chunk.get("text", "")
        header = chunk.get("section_header", "")
        formatted = f"[Source {citation_id}] {header}\n{text}" if header else f"[Source {citation_id}]\n{text}"
        if current_length + len(formatted) > max_length:
            break
        parts.append(formatted)
        current_length += len(formatted) + 10
    return "\n\n---\n\n".join(parts)
