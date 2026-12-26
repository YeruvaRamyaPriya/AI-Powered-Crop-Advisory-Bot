from typing import Literal, Optional
from pydantic import BaseModel, Field, field_validator


class ChatMessageRequest(BaseModel):
    message: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Farmer question in English, Hindi, or Telugu.",
        examples=["How can I protect my tomato plants from pests?"],
    )
    top_k: int = Field(
        default=4,
        ge=1,
        le=10,
        description="Maximum number of knowledge-base passages to retrieve for grounding.",
    )
    use_rag: bool = Field(
        default=True,
        description="Whether to retrieve grounding passages from the ingested FAISS knowledge base.",
    )

    @field_validator("message")
    @classmethod
    def validate_non_empty_message(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Message cannot be empty or whitespace only.")
        return cleaned


class ChatSourceCitation(BaseModel):
    document_title: str
    source_organization: Optional[str] = None
    page_number: int = Field(..., ge=1)
    source_url: Optional[str] = None
    similarity_score: float


class ChatMessageResponse(BaseModel):
    success: bool = True
    reply: str
    model: str
    rag_grounded: bool = False
    knowledge_base_status: Literal[
        "grounded",
        "no_relevant_evidence",
        "retrieval_unavailable",
        "disabled",
    ] = "no_relevant_evidence"
    sources: list[ChatSourceCitation] = Field(default_factory=list)
    evidence_notice: Optional[str] = None


class ChatErrorResponse(BaseModel):
    success: bool = False
    error_code: str
    message: str
    detail: Optional[str] = None
