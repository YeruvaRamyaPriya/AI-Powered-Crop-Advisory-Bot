from typing import Optional

from fastapi import APIRouter, File, Form, UploadFile
from fastapi.responses import JSONResponse

from app.rag.document_loader import DocumentLoadError
from app.rag.embedding_service import EmbeddingModelError
from app.rag.retrieval_service import DuplicateDocumentError, KnowledgeRetrievalService
from app.schemas.knowledge_schema import (
    KnowledgeErrorResponse,
    KnowledgeIngestResponse,
    KnowledgeSearchRequest,
    KnowledgeSearchResponse,
)

router = APIRouter(prefix="/api/knowledge", tags=["Agricultural Knowledge Base (RAG)"])

knowledge_retrieval_service = KnowledgeRetrievalService()


@router.post(
    "/ingest",
    response_model=KnowledgeIngestResponse,
    responses={
        400: {"model": KnowledgeErrorResponse, "description": "Empty, corrupted, or unreadable PDF"},
        409: {"model": KnowledgeErrorResponse, "description": "Duplicate document already indexed"},
        413: {"model": KnowledgeErrorResponse, "description": "PDF file exceeds size limit"},
        415: {"model": KnowledgeErrorResponse, "description": "Unsupported file format (PDF only)"},
        422: {"model": KnowledgeErrorResponse, "description": "Scanned/image-only PDF requiring OCR"},
        503: {"model": KnowledgeErrorResponse, "description": "Embedding model unavailable"},
    },
    summary="Ingest an owner-supplied agricultural PDF into the FAISS vector store",
    description=(
        "Extracts text page-by-page using PyMuPDF, chunks text with overlap while preserving "
        "provenance metadata, encodes chunks with intfloat/multilingual-e5-small, and stores "
        "embeddings in a persistent FAISS CPU index."
    ),
)
async def ingest_knowledge_document(
    file: UploadFile = File(..., description="Owner-supplied agricultural PDF document"),
    document_title: Optional[str] = Form(None, description="Optional explicit title for the document"),
    source_organization: Optional[str] = Form(None, description="Issuing institution or organization"),
    publication_date: Optional[str] = Form(None, description="Publication year or ISO date"),
    source_url: Optional[str] = Form(None, description="Official publication URL, if available"),
):
    try:
        return await knowledge_retrieval_service.ingest_pdf_upload(
            file=file,
            document_title=document_title,
            source_organization=source_organization,
            publication_date=publication_date,
            source_url=source_url,
        )
    except DocumentLoadError as exc:
        if exc.needs_ocr:
            return JSONResponse(
                status_code=422,
                content=KnowledgeIngestResponse(
                    success=False,
                    document_name=exc.document_name or "document.pdf",
                    document_title=(document_title or "").strip() or (exc.document_name or "document.pdf"),
                    extracted_page_count=0,
                    skipped_empty_page_count=0,
                    chunk_count=0,
                    indexing_status="needs_ocr",
                    needs_ocr=True,
                    duplicate_detected=False,
                    message=exc.message,
                ).model_dump(),
            )
        return JSONResponse(
            status_code=exc.status_code,
            content=KnowledgeErrorResponse(
                success=False,
                error_code=exc.error_code,
                message=exc.message,
                document_name=exc.document_name,
            ).model_dump(),
        )
    except DuplicateDocumentError as exc:
        return JSONResponse(
            status_code=409,
            content=KnowledgeErrorResponse(
                success=False,
                error_code="DUPLICATE_DOCUMENT",
                message=(
                    f"Document '{exc.document_name}' has already been ingested "
                    f"(existing title: '{exc.existing_title}')."
                ),
                document_name=exc.document_name,
                duplicate_detected=True,
            ).model_dump(),
        )
    except EmbeddingModelError as exc:
        return JSONResponse(
            status_code=503,
            content=KnowledgeErrorResponse(
                success=False,
                error_code=exc.error_code,
                message="Embedding model is currently unavailable for knowledge ingestion.",
            ).model_dump(),
        )
    except Exception:
        return JSONResponse(
            status_code=500,
            content=KnowledgeErrorResponse(
                success=False,
                error_code="KNOWLEDGE_INGEST_ERROR",
                message="An unexpected error occurred while ingesting the PDF document.",
            ).model_dump(),
        )


@router.post(
    "/search",
    response_model=KnowledgeSearchResponse,
    responses={
        422: {"description": "Validation error on query payload"},
        503: {"model": KnowledgeErrorResponse, "description": "Embedding model unavailable"},
    },
    summary="Search the ingested agricultural PDF knowledge base",
    description=(
        "Performs semantic retrieval over indexed agricultural PDF chunks supporting English, "
        "Hindi, and Telugu queries. Returns empty results when no sufficiently relevant match exists."
    ),
)
async def search_knowledge_base(payload: KnowledgeSearchRequest):
    try:
        return knowledge_retrieval_service.search_knowledge(
            query=payload.query,
            top_k=payload.top_k,
        )
    except EmbeddingModelError as exc:
        return JSONResponse(
            status_code=503,
            content=KnowledgeErrorResponse(
                success=False,
                error_code=exc.error_code,
                message="Embedding model is currently unavailable for knowledge search.",
            ).model_dump(),
        )
    except Exception:
        return JSONResponse(
            status_code=500,
            content=KnowledgeErrorResponse(
                success=False,
                error_code="KNOWLEDGE_SEARCH_ERROR",
                message="An unexpected error occurred while searching the knowledge base.",
            ).model_dump(),
        )
