from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class Chunk:
    text: str
    chunk_index: int


def chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> list[Chunk]:
    """Simple character-based chunking with overlap.

    This is robust and dependency-free. For production, token-based chunking can be swapped in.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap must be >= 0")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be < chunk_size")

    cleaned = (text or "").strip()
    if not cleaned:
        return []

    chunks: list[Chunk] = []
    start = 0
    idx = 0
    step = chunk_size - chunk_overlap

    while start < len(cleaned):
        end = min(len(cleaned), start + chunk_size)
        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(Chunk(text=piece, chunk_index=idx))
            idx += 1
        start += step

    return chunks


def join_context(chunks: Iterable[str], max_chars: int) -> str:
    parts: list[str] = []
    total = 0
    for c in chunks:
        if not c:
            continue
        if total + len(c) > max_chars:
            remaining = max_chars - total
            if remaining > 0:
                parts.append(c[:remaining])
            break
        parts.append(c)
        total += len(c)
    return "\n\n".join(parts)
