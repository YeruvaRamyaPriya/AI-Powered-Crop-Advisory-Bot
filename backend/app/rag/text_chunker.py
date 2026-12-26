from dataclasses import dataclass
from functools import lru_cache
import math
import re
from typing import Any, Optional

from app.rag.document_loader import LoadedDocument
from app.rag.quality_filter import classify_chunk_quality

DEFAULT_CHUNK_SIZE_TOKENS = 580
DEFAULT_CHUNK_OVERLAP_TOKENS = 90

_WORD_UNIT_PATTERN = re.compile(r"\S+\s*")
_SUBWORD_ESTIMATE_PATTERN = re.compile(r"[A-Za-z0-9]+|[^\sA-Za-z0-9]")


@dataclass(frozen=True)
class DocumentChunk:
    chunk_id: str
    document_id: str
    document_title: str
    filename: str
    page_number: int
    chunk_index: int
    token_count: int
    text: str
    source_organization: Optional[str] = None
    publication_date: Optional[str] = None
    source_url: Optional[str] = None

    def to_metadata_dict(self) -> dict[str, Any]:
        quality = classify_chunk_quality(self.text)
        return {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "document_title": self.document_title,
            "filename": self.filename,
            "page_number": self.page_number,
            "chunk_index": self.chunk_index,
            "token_count": self.token_count,
            "text": self.text,
            "source_organization": self.source_organization,
            "publication_date": self.publication_date,
            "source_url": self.source_url,
            "quality_status": quality.quality_status,
            "content_category": quality.content_category,
            "exclude_from_results": quality.exclude_from_results,
            "ranking_adjustment": quality.ranking_adjustment,
            "quality_reasons": list(quality.reasons),
        }


@lru_cache(maxsize=1)
def _get_encoding():
    try:
        import tiktoken

        enc = tiktoken.get_encoding("cl100k_base")
        enc.encode("ok")
        return enc
    except Exception:
        return None


def count_tokens(text: str) -> int:
    if not text or not text.strip():
        return 0
    enc = _get_encoding()
    if enc is not None:
        return len(enc.encode(text))
    # Offline deterministic fallback (~1.3 subword units per Indic/Latin token)
    pieces = _SUBWORD_ESTIMATE_PATTERN.findall(text)
    return max(1, math.ceil(len(pieces) * 1.15))


def split_text_with_overlap(
    text: str,
    chunk_size_tokens: int = DEFAULT_CHUNK_SIZE_TOKENS,
    chunk_overlap_tokens: int = DEFAULT_CHUNK_OVERLAP_TOKENS,
) -> list[tuple[str, int]]:
    """
    Split text into non-empty chunks targeting ~500-700 tokens with ~80-100 tokens overlap.
    Operates at word/whitespace unit boundaries (preserving UTF-8 / Hindi / Telugu grapheme
    clusters intact) while measuring lengths accurately with tiktoken.
    """
    if chunk_size_tokens <= 0:
        raise ValueError("chunk_size_tokens must be positive.")
    if chunk_overlap_tokens < 0 or chunk_overlap_tokens >= chunk_size_tokens:
        raise ValueError("chunk_overlap_tokens must be in [0, chunk_size_tokens).")

    cleaned = (text or "").strip()
    if not cleaned:
        return []

    total_tokens = count_tokens(cleaned)
    if total_tokens == 0:
        return []
    if total_tokens <= chunk_size_tokens:
        return [(cleaned, total_tokens)]

    units = _WORD_UNIT_PATTERN.findall(cleaned)
    if not units:
        return []

    unit_tokens = [max(1, count_tokens(u.strip())) for u in units]
    results: list[tuple[str, int]] = []
    n_units = len(units)
    start_idx = 0

    while start_idx < n_units:
        end_idx = start_idx
        running_tokens = 0

        while end_idx < n_units:
            next_tok = unit_tokens[end_idx]
            if running_tokens > 0 and running_tokens + next_tok > chunk_size_tokens:
                break
            running_tokens += next_tok
            end_idx += 1
            if running_tokens >= chunk_size_tokens:
                break

        # Prefer ending near a sentence terminator in the tail 25% of the chunk
        if end_idx < n_units:
            search_floor = start_idx + max(1, int((end_idx - start_idx) * 0.72))
            for idx in range(end_idx - 1, search_floor - 1, -1):
                stripped_u = units[idx].strip()
                if stripped_u.endswith((".", "!", "?", "।")):
                    end_idx = idx + 1
                    break

        chunk_text = "".join(units[start_idx:end_idx]).strip()
        if chunk_text:
            actual_tokens = count_tokens(chunk_text)
            if actual_tokens > 0:
                results.append((chunk_text, actual_tokens))

        if end_idx >= n_units:
            break

        # Walk backward from end_idx to collect ~chunk_overlap_tokens of overlap
        overlap_acc = 0
        next_start = end_idx
        while next_start > start_idx + 1 and overlap_acc < chunk_overlap_tokens:
            next_start -= 1
            overlap_acc += unit_tokens[next_start]

        if next_start <= start_idx:
            next_start = end_idx
        start_idx = next_start

    return results


def chunk_loaded_document(
    document: LoadedDocument,
    chunk_size_tokens: int = DEFAULT_CHUNK_SIZE_TOKENS,
    chunk_overlap_tokens: int = DEFAULT_CHUNK_OVERLAP_TOKENS,
) -> list[DocumentChunk]:
    """
    Chunk each extracted page of a LoadedDocument while preserving exact page number,
    document title, filename, and provenance metadata on every chunk.
    """
    chunks: list[DocumentChunk] = []
    global_idx = 0

    for page in document.pages:
        page_pieces = split_text_with_overlap(
            page.text,
            chunk_size_tokens=chunk_size_tokens,
            chunk_overlap_tokens=chunk_overlap_tokens,
        )
        for piece_text, tok_len in page_pieces:
            if not piece_text.strip():
                continue
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{document.document_id}_p{page.page_number}_c{global_idx}",
                    document_id=document.document_id,
                    document_title=document.document_title,
                    filename=document.filename,
                    page_number=page.page_number,
                    chunk_index=global_idx,
                    token_count=tok_len,
                    text=piece_text,
                    source_organization=document.source_organization,
                    publication_date=document.publication_date,
                    source_url=document.source_url,
                )
            )
            global_idx += 1

    return chunks
