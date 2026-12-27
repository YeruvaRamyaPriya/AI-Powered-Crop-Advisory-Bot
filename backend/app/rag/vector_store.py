from datetime import datetime, timezone
import json
from pathlib import Path
import threading
from typing import Any

import numpy as np

from app.rag.document_loader import extract_pdf_from_path
from app.rag.embedding_service import BaseEmbeddingService
from app.rag.text_chunker import DocumentChunk, chunk_loaded_document

DEFAULT_VECTOR_STORE_DIR = Path(__file__).resolve().parents[2] / "knowledge_base" / "vector_store"


class VectorStoreError(Exception):
    """Raised when FAISS index synchronization or persistence fails."""


class FAISSVectorStore:
    """
    Persistent FAISS CPU (IndexFlatIP over normalized embeddings) vector store synchronized
    with JSON chunk metadata and document provenance registry.

    FAISS and on-disk index/metadata files are loaded lazily on first access to keep
    application startup memory low while preserving thread-safe single-instance loading.
    """

    def __init__(self, store_dir: Path = DEFAULT_VECTOR_STORE_DIR) -> None:
        self._store_dir = Path(store_dir)
        self._index_path = self._store_dir / "index.faiss"
        self._metadata_path = self._store_dir / "chunks_metadata.json"
        self._registry_path = self._store_dir / "documents_registry.json"
        self._lock = threading.Lock()
        self._is_loaded = False
        self._index: Any = None
        self._dimension: int | None = None
        self._chunks_metadata: list[dict[str, Any]] = []
        self._documents_registry: dict[str, dict[str, Any]] = {}

    @property
    def is_loaded(self) -> bool:
        return self._is_loaded

    def _ensure_loaded(self) -> None:
        if self._is_loaded:
            return
        with self._lock:
            self._load_existing_unlocked()

    @property
    def total_vectors(self) -> int:
        self._ensure_loaded()
        if self._index is None:
            return 0
        return int(self._index.ntotal)

    @property
    def total_documents(self) -> int:
        self._ensure_loaded()
        return len(self._documents_registry)

    def get_registered_documents(self) -> list[dict[str, Any]]:
        with self._lock:
            self._load_existing_unlocked()
            return list(self._documents_registry.values())

    def has_document_hash(self, file_hash: str) -> bool:
        with self._lock:
            self._load_existing_unlocked()
            return file_hash in self._documents_registry

    def get_document_by_hash(self, file_hash: str) -> dict[str, Any] | None:
        with self._lock:
            self._load_existing_unlocked()
            record = self._documents_registry.get(file_hash)
            return dict(record) if record else None

    def _load_existing_unlocked(self) -> None:
        if self._is_loaded:
            return

        self._store_dir.mkdir(parents=True, exist_ok=True)
        documents_registry: dict[str, dict[str, Any]] = {}
        chunks_metadata: list[dict[str, Any]] = []
        loaded_index: Any = None
        loaded_dim: int | None = None

        if self._registry_path.exists():
            raw_reg = json.loads(self._registry_path.read_text(encoding="utf-8"))
            if isinstance(raw_reg, dict):
                documents_registry = raw_reg

        if self._metadata_path.exists():
            raw_meta = json.loads(self._metadata_path.read_text(encoding="utf-8"))
            if isinstance(raw_meta, list):
                chunks_metadata = raw_meta

        if self._index_path.exists():
            import faiss

            idx = faiss.read_index(str(self._index_path))
            if int(idx.ntotal) != len(chunks_metadata):
                raise VectorStoreError(
                    f"FAISS index vector count ({idx.ntotal}) does not match metadata count "
                    f"({len(chunks_metadata)}). Run rebuild_index() to resynchronize."
                )
            loaded_index = idx
            loaded_dim = int(idx.d)
        elif chunks_metadata:
            raise VectorStoreError(
                "chunks_metadata.json exists without index.faiss. Run rebuild_index()."
            )

        self._documents_registry = documents_registry
        self._chunks_metadata = chunks_metadata
        self._index = loaded_index
        self._dimension = loaded_dim
        self._is_loaded = True

    def _persist(self) -> None:
        self._store_dir.mkdir(parents=True, exist_ok=True)

        tmp_meta = self._metadata_path.with_suffix(".json.tmp")
        tmp_meta.write_text(
            json.dumps(self._chunks_metadata, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        tmp_meta.replace(self._metadata_path)

        tmp_reg = self._registry_path.with_suffix(".json.tmp")
        tmp_reg.write_text(
            json.dumps(self._documents_registry, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        tmp_reg.replace(self._registry_path)

        if self._index is not None:
            import faiss

            tmp_idx = self._index_path.with_suffix(".faiss.tmp")
            faiss.write_index(self._index, str(tmp_idx))
            tmp_idx.replace(self._index_path)
        elif self._index_path.exists():
            self._index_path.unlink()

    def add_document_chunks(
        self,
        document_record: dict[str, Any],
        chunks: list[DocumentChunk],
        embeddings: np.ndarray,
    ) -> None:
        if not chunks:
            raise ValueError("Cannot add a document with zero chunks.")
        vectors = np.asarray(embeddings, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
            raise ValueError("Embeddings shape must match (len(chunks), dim).")

        file_hash = document_record["file_hash"]
        dim = int(vectors.shape[1])

        with self._lock:
            self._load_existing_unlocked()
            if file_hash in self._documents_registry:
                raise VectorStoreError(f"Document with hash {file_hash} is already indexed.")

            if self._index is None:
                import faiss

                self._index = faiss.IndexFlatIP(dim)
                self._dimension = dim
            elif self._dimension != dim:
                raise VectorStoreError(
                    f"Embedding dimension mismatch: expected {self._dimension}, got {dim}."
                )

            self._index.add(vectors)
            for chunk in chunks:
                self._chunks_metadata.append(chunk.to_metadata_dict())

            record_with_ts = {
                **document_record,
                "ingested_at": datetime.now(timezone.utc).isoformat(),
            }
            self._documents_registry[file_hash] = record_with_ts
            assert int(self._index.ntotal) == len(self._chunks_metadata)
            self._persist()

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> list[tuple[dict[str, Any], float]]:
        q_vec = np.asarray(query_embedding, dtype=np.float32)
        if q_vec.ndim == 1:
            q_vec = q_vec.reshape(1, -1)

        with self._lock:
            self._load_existing_unlocked()
            if self._index is None or int(self._index.ntotal) == 0:
                return []

            k = min(max(1, top_k), int(self._index.ntotal))
            scores, indices = self._index.search(q_vec, k)
            results: list[tuple[dict[str, Any], float]] = []
            for score, idx in zip(scores[0].tolist(), indices[0].tolist()):
                if idx < 0 or idx >= len(self._chunks_metadata):
                    continue
                results.append((dict(self._chunks_metadata[idx]), float(score)))
            return results

    def rebuild_index(
        self,
        embedder: BaseEmbeddingService,
        documents_dir: Path | None = None,
    ) -> dict[str, int]:
        """
        Safely rebuild the FAISS index and chunks_metadata.json from registered documents.
        If documents_dir contains the original PDFs, re-extracts & re-chunks from disk without
        modifying source PDFs; otherwise re-embeds existing chunks_metadata entries.
        """
        with self._lock:
            self._load_existing_unlocked()
            new_chunks: list[dict[str, Any]] = []
            updated_registry: dict[str, dict[str, Any]] = {}

            if documents_dir is not None and self._documents_registry:
                for file_hash, doc_meta in self._documents_registry.items():
                    stored_name = doc_meta.get("stored_filename") or doc_meta.get("filename", "")
                    pdf_path = Path(documents_dir) / stored_name
                    if not pdf_path.exists():
                        # Fallback to existing chunks for this document if file is elsewhere
                        doc_chunks = [
                            c for c in self._chunks_metadata if c.get("document_id") == doc_meta.get("document_id")
                        ]
                        new_chunks.extend(doc_chunks)
                        updated_registry[file_hash] = doc_meta
                        continue

                    loaded = extract_pdf_from_path(
                        pdf_path=pdf_path,
                        document_title=doc_meta.get("document_title"),
                        source_organization=doc_meta.get("source_organization"),
                        publication_date=doc_meta.get("publication_date"),
                        source_url=doc_meta.get("source_url"),
                    )
                    rechunked = chunk_loaded_document(loaded)
                    new_chunks.extend(c.to_metadata_dict() for c in rechunked)
                    updated_registry[file_hash] = {
                        **doc_meta,
                        "extracted_page_count": loaded.extracted_page_count,
                        "chunk_count": len(rechunked),
                    }
            else:
                new_chunks = list(self._chunks_metadata)
                updated_registry = dict(self._documents_registry)

            if not new_chunks:
                self._index = None
                self._dimension = None
                self._chunks_metadata = []
                self._documents_registry = updated_registry
                self._persist()
                return {"documents": len(updated_registry), "chunks": 0}

            import faiss

            texts = [c["text"] for c in new_chunks]
            embeddings = embedder.encode_passages(texts)
            dim = int(embeddings.shape[1])
            new_index = faiss.IndexFlatIP(dim)
            new_index.add(np.asarray(embeddings, dtype=np.float32))

            self._index = new_index
            self._dimension = dim
            self._chunks_metadata = new_chunks
            self._documents_registry = updated_registry
            assert int(self._index.ntotal) == len(self._chunks_metadata)
            self._persist()
            return {"documents": len(updated_registry), "chunks": len(new_chunks)}


def save_source_pdf_safely(
    documents_dir: Path,
    filename: str,
    pdf_bytes: bytes,
    file_hash: str,
) -> Path:
    """
    Persist an uploaded owner PDF into knowledge_base/documents/ without ever overwriting
    existing PDF files.
    """
    documents_dir.mkdir(parents=True, exist_ok=True)
    safe_name = Path(filename).name
    target = documents_dir / safe_name
    if target.exists():
        stem = Path(safe_name).stem
        suffix = Path(safe_name).suffix or ".pdf"
        target = documents_dir / f"{stem}_{file_hash[:8]}{suffix}"
    target.write_bytes(pdf_bytes)
    return target
