from typing import Optional
from pydantic import BaseModel, Field, field_validator


class KnowledgeIngestResponse(BaseModel):
    success: bool
    document_name: str
    document_title: str
    extracted_page_count: int = Field(..., ge=0)
    skipped_empty_page_count: int = Field(default=0, ge=0)
    chunk_count: int = Field(..., ge=0)
    indexing_status: str
    needs_ocr: bool = False
    duplicate_detected: bool = False
    source_organization: Optional[str] = None
    publication_date: Optional[str] = None
    source_url: Optional[str] = None
    message: str


class KnowledgeSearchRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="Search query in English, Hindi, or Telugu.",
        examples=["How should I manage pests in tomato crops?"],
    )
    top_k: int = Field(default=5, ge=1, le=20, description="Maximum number of chunks to return.")

    @field_validator("query")
    @classmethod
    def validate_non_empty_query(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Search query cannot be empty or whitespace only.")
        return cleaned


class RetrievedKnowledgeChunk(BaseModel):
    chunk_text: str
    document_title: str
    document_name: str
    page_number: int = Field(..., ge=1)
    chunk_index: int = Field(..., ge=0)
    similarity_score: float
    ranking_score: Optional[float] = None
    content_category: Optional[str] = None
    quality_status: Optional[str] = None
    source_organization: Optional[str] = None
    publication_date: Optional[str] = None
    source_url: Optional[str] = None
    provenance_notice: str = (
        "Retrieved passage from ingested knowledge base document; not automatically verified "
        "as a crop-specific chemical treatment recommendation."
    )


class KnowledgeSearchResponse(BaseModel):
    success: bool = True
    query: str
    top_k: int
    total_results: int = Field(..., ge=0)
    results: list[RetrievedKnowledgeChunk] = Field(default_factory=list)
    embedding_model: str
    message: str


class KnowledgeErrorResponse(BaseModel):
    success: bool = False
    error_code: str
    message: str
    document_name: Optional[str] = None
    needs_ocr: bool = False
    duplicate_detected: bool = False
