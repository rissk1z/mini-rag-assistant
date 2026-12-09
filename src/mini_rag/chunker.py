from __future__ import annotations

import re
from typing import List

_WS_RE = re.compile(r"\s+")


def split_into_chunks(text: str, *, chunk_size: int = 500, overlap: int = 80) -> List[str]:
    """Paragraph-aware overlapping text chunker."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size")

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
    if not paragraphs:
        return []

    chunks: List[str] = []
    current = ""

    for para in paragraphs:
        normalized = _WS_RE.sub(" ", para)
        if len(normalized) > chunk_size:
            if current:
                chunks.append(current.strip())
                current = ""
            start = 0
            step = chunk_size - overlap
            while start < len(normalized):
                piece = normalized[start : start + chunk_size].strip()
                if piece:
                    chunks.append(piece)
                start += step
            continue

        candidate = f"{current}\n\n{normalized}".strip() if current else normalized
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current.strip())
            tail = current[-overlap:].strip() if overlap and current else ""
            current = f"{tail} {normalized}".strip() if tail else normalized

    if current:
        chunks.append(current.strip())

    return chunks
