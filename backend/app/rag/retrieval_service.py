import json
import os
from pathlib import Path

from fastapi import UploadFile

from app.rag.crop_relevance import (
    detect_crops_in_text,
    detect_document_title_crops,
    validate_chunks_for_query_crops,
)
from app.rag.document_loader import extract_pdf_from_bytes
from app.rag.embedding_service import (
    BaseEmbeddingService,
    EmbeddingModelError,
    MultilingualE5EmbeddingService,
)
from app.rag.quality_filter import classify_chunk_quality
from app.runtime_config import is_low_memory_mode
from app.rag.text_chunker import (
    DEFAULT_CHUNK_OVERLAP_TOKENS,
    DEFAULT_CHUNK_SIZE_TOKENS,
    chunk_loaded_document,
)
from app.rag.vector_store import FAISSVectorStore, save_source_pdf_safely
from app.schemas.knowledge_schema import (
    KnowledgeIngestResponse,
    KnowledgeSearchResponse,
    RetrievedKnowledgeChunk,
)

KNOWLEDGE_BASE_DIR = Path(__file__).resolve().parents[2] / "knowledge_base"
DEFAULT_DOCUMENTS_DIR = KNOWLEDGE_BASE_DIR / "documents"
DEFAULT_PROCESSED_DIR = KNOWLEDGE_BASE_DIR / "processed"
DEFAULT_VECTOR_STORE_DIR = KNOWLEDGE_BASE_DIR / "vector_store"

# Configurable minimum cosine similarity for intfloat/multilingual-e5-small normalized vectors.
# Empirically, unrelated queries sit near ~0.70-0.72 while relevant English/Hindi/Telugu
# agricultural matches sit ~0.78-0.90; override via RAG_MIN_SIMILARITY_SCORE env var.
DEFAULT_MIN_SIMILARITY_SCORE = float(os.getenv("RAG_MIN_SIMILARITY_SCORE", "0.75"))


class DuplicateDocumentError(Exception):
    """Raised when an identical PDF (by SHA-256 content hash) has already been ingested."""

    def __init__(self, document_name: str, existing_title: str) -> None:
        super().__init__(f"Document '{document_name}' has already been ingested.")
        self.document_name = document_name
        self.existing_title = existing_title


class KnowledgeRetrievalService:
    """
    Coordinates Phase 1 offline PDF ingestion (PyMuPDF -> chunking -> E5 -> FAISS)
    and semantic multilingual retrieval (query -> E5 -> FAISS similarity filter).
    """

    def __init__(
        self,
        embedding_service: BaseEmbeddingService | None = None,
        vector_store: FAISSVectorStore | None = None,
        documents_dir: Path = DEFAULT_DOCUMENTS_DIR,
        processed_dir: Path = DEFAULT_PROCESSED_DIR,
        chunk_size_tokens: int = DEFAULT_CHUNK_SIZE_TOKENS,
        chunk_overlap_tokens: int = DEFAULT_CHUNK_OVERLAP_TOKENS,
        min_similarity_score: float | None = None,
    ) -> None:
        self.embedding_service = embedding_service or MultilingualE5EmbeddingService()
        self.vector_store = vector_store or FAISSVectorStore(store_dir=DEFAULT_VECTOR_STORE_DIR)
        self.documents_dir = Path(documents_dir)
        self.processed_dir = Path(processed_dir)
        self.chunk_size_tokens = chunk_size_tokens
        self.chunk_overlap_tokens = chunk_overlap_tokens
        self.min_similarity_score = (
            min_similarity_score
            if min_similarity_score is not None
            else float(os.getenv("RAG_MIN_SIMILARITY_SCORE", str(DEFAULT_MIN_SIMILARITY_SCORE)))
        )

    async def ingest_pdf_upload(
        self,
        file: UploadFile,
        document_title: str | None = None,
        source_organization: str | None = None,
        publication_date: str | None = None,
        source_url: str | None = None,
    ) -> KnowledgeIngestResponse:
        if is_low_memory_mode() and not self.embedding_service.is_loaded:
            raise EmbeddingModelError(
                "PDF ingestion is temporarily disabled in low-memory mode "
                "(LOW_MEMORY_MODE=true) to keep the server stable within 512 MB RAM.",
                error_code="EMBEDDING_MODEL_NOT_READY",
            )
        filename = Path(file.filename or "document.pdf").name if file and file.filename else "document.pdf"
        raw_bytes = await file.read() if file else b""

        loaded_doc = extract_pdf_from_bytes(
            pdf_bytes=raw_bytes,
            filename=filename,
            document_title=document_title,
            source_organization=source_organization,
            publication_date=publication_date,
            source_url=source_url,
        )

        existing = self.vector_store.get_document_by_hash(loaded_doc.file_hash)
        if existing is not None:
            raise DuplicateDocumentError(
                document_name=loaded_doc.filename,
                existing_title=existing.get("document_title", loaded_doc.document_title),
            )

        chunks = chunk_loaded_document(
            loaded_doc,
            chunk_size_tokens=self.chunk_size_tokens,
            chunk_overlap_tokens=self.chunk_overlap_tokens,
        )
        if not chunks:
            return KnowledgeIngestResponse(
                success=False,
                document_name=loaded_doc.filename,
                document_title=loaded_doc.document_title,
                extracted_page_count=loaded_doc.extracted_page_count,
                skipped_empty_page_count=loaded_doc.skipped_empty_page_count,
                chunk_count=0,
                indexing_status="empty_chunks_skipped",
                needs_ocr=False,
                duplicate_detected=False,
                source_organization=loaded_doc.source_organization,
                publication_date=loaded_doc.publication_date,
                source_url=loaded_doc.source_url,
                message="Document produced zero non-empty chunks and was not indexed.",
            )

        # Ensure embedding model is ready BEFORE mutating stored PDF or processed files
        embeddings = self.embedding_service.encode_passages([c.text for c in chunks])

        saved_pdf_path = save_source_pdf_safely(
            documents_dir=self.documents_dir,
            filename=loaded_doc.filename,
            pdf_bytes=raw_bytes,
            file_hash=loaded_doc.file_hash,
        )

        self.processed_dir.mkdir(parents=True, exist_ok=True)
        processed_manifest = self.processed_dir / f"{loaded_doc.document_id}.json"
        processed_manifest.write_text(
            json.dumps(
                {
                    "document_id": loaded_doc.document_id,
                    "filename": loaded_doc.filename,
                    "document_title": loaded_doc.document_title,
                    "extracted_page_count": loaded_doc.extracted_page_count,
                    "chunk_count": len(chunks),
                    "chunks": [c.to_metadata_dict() for c in chunks],
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        doc_record = {
            "document_id": loaded_doc.document_id,
            "filename": loaded_doc.filename,
            "stored_filename": saved_pdf_path.name,
            "document_title": loaded_doc.document_title,
            "file_hash": loaded_doc.file_hash,
            "total_pages": loaded_doc.total_pages,
            "extracted_page_count": loaded_doc.extracted_page_count,
            "skipped_empty_page_count": loaded_doc.skipped_empty_page_count,
            "chunk_count": len(chunks),
            "source_organization": loaded_doc.source_organization,
            "publication_date": loaded_doc.publication_date,
            "source_url": loaded_doc.source_url,
        }
        self.vector_store.add_document_chunks(doc_record, chunks, embeddings)

        return KnowledgeIngestResponse(
            success=True,
            document_name=loaded_doc.filename,
            document_title=loaded_doc.document_title,
            extracted_page_count=loaded_doc.extracted_page_count,
            skipped_empty_page_count=loaded_doc.skipped_empty_page_count,
            chunk_count=len(chunks),
            indexing_status="indexed",
            needs_ocr=False,
            duplicate_detected=False,
            source_organization=loaded_doc.source_organization,
            publication_date=loaded_doc.publication_date,
            source_url=loaded_doc.source_url,
            message="PDF ingested, chunked, embedded, and indexed in FAISS successfully.",
        )

    def search_knowledge(
        self,
        query: str,
        top_k: int = 5,
        apply_quality_filter: bool = True,
        apply_crop_validation: bool = True,
    ) -> KnowledgeSearchResponse:
        cleaned_query = (query or "").strip()
        if is_low_memory_mode() and not self.embedding_service.is_loaded:
            raise EmbeddingModelError(
                "Local RAG search is temporarily disabled in low-memory mode "
                "(LOW_MEMORY_MODE=true) to keep the server stable within 512 MB RAM.",
                error_code="EMBEDDING_MODEL_NOT_READY",
            )
        if self.vector_store.total_vectors == 0:
            return KnowledgeSearchResponse(
                success=True,
                query=cleaned_query,
                top_k=top_k,
                total_results=0,
                results=[],
                embedding_model=self.embedding_service.model_name,
                message="Knowledge base is empty. Please ingest owner-supplied PDF documents first.",
            )

        query_vec = self.embedding_service.encode_query(cleaned_query)
        query_crops = detect_crops_in_text(cleaned_query) if apply_crop_validation else set()
        if query_crops:
            # Scan all stored vectors when filtering by explicit crop so non-English or
            # tail-ranked crop passages are never crowded out by unrelated high-scoring manuals.
            candidate_k = self.vector_store.total_vectors
        elif apply_quality_filter or apply_crop_validation:
            candidate_k = min(self.vector_store.total_vectors, max(top_k * 20, 150))
        else:
            candidate_k = top_k
        raw_hits = self.vector_store.search(query_vec, top_k=candidate_k)

        scored_candidates: list[tuple[float, float, RetrievedKnowledgeChunk]] = []
        saw_above_threshold = False
        for meta, sim in raw_hits:
            if sim < self.min_similarity_score:
                continue
            saw_above_threshold = True

            if query_crops:
                doc_crops = detect_document_title_crops(
                    meta.get("document_title", ""),
                    meta.get("filename", ""),
                )
                if doc_crops:
                    if not (doc_crops & query_crops):
                        continue
                elif not (detect_crops_in_text(meta.get("text", "")) & query_crops):
                    continue

            if apply_quality_filter:
                assessment = classify_chunk_quality(meta["text"])
                if assessment.exclude_from_results:
                    continue
                rank_score = sim + assessment.ranking_adjustment
                category = assessment.content_category
                q_status = assessment.quality_status
            else:
                rank_score = sim
                category = meta.get("content_category")
                q_status = meta.get("quality_status")

            chunk_item = RetrievedKnowledgeChunk(
                chunk_text=meta["text"],
                document_title=meta["document_title"],
                document_name=meta["filename"],
                page_number=meta["page_number"],
                chunk_index=meta["chunk_index"],
                similarity_score=round(sim, 4),
                ranking_score=round(rank_score, 4),
                content_category=category,
                quality_status=q_status,
                source_organization=meta.get("source_organization"),
                publication_date=meta.get("publication_date"),
                source_url=meta.get("source_url"),
            )
            scored_candidates.append((rank_score, sim, chunk_item))

        scored_candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
        ordered_candidates = [item[2] for item in scored_candidates]

        if apply_crop_validation and query_crops and not ordered_candidates and saw_above_threshold:
            requested_crops = ", ".join(sorted(query_crops))
            return KnowledgeSearchResponse(
                success=True,
                query=cleaned_query,
                top_k=top_k,
                total_results=0,
                results=[],
                embedding_model=self.embedding_service.model_name,
                message=(
                    "The ingested knowledge base does not contain relevant institutional "
                    f"information for the requested crop(s): {requested_crops}."
                ),
            )

        if apply_crop_validation and ordered_candidates:
            crop_outcome = validate_chunks_for_query_crops(cleaned_query, ordered_candidates)
            filtered_results = crop_outcome.matched_chunks[:top_k]
            if crop_outcome.crop_validation_status == "crop_mismatch":
                requested_crops = ", ".join(crop_outcome.query_crops)
                return KnowledgeSearchResponse(
                    success=True,
                    query=cleaned_query,
                    top_k=top_k,
                    total_results=0,
                    results=[],
                    embedding_model=self.embedding_service.model_name,
                    message=(
                        "The ingested knowledge base does not contain relevant institutional "
                        f"information for the requested crop(s): {requested_crops}."
                    ),
                )
        else:
            filtered_results = ordered_candidates[:top_k]

        if not filtered_results:
            return KnowledgeSearchResponse(
                success=True,
                query=cleaned_query,
                top_k=top_k,
                total_results=0,
                results=[],
                embedding_model=self.embedding_service.model_name,
                message=(
                    "No sufficiently relevant passages were found in the ingested agricultural "
                    "knowledge base for this query."
                ),
            )

        return KnowledgeSearchResponse(
            success=True,
            query=cleaned_query,
            top_k=top_k,
            total_results=len(filtered_results),
            results=filtered_results,
            embedding_model=self.embedding_service.model_name,
            message=f"Retrieved {len(filtered_results)} matching passage(s) from the knowledge base.",
        )
