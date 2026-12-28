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
    language: Optional[Literal["en", "hi", "te"]] = Field(
        default=None,
        description="Optional explicit response language (en, hi, or te). Defaults to matching the farmer message.",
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


ChatLanguageCode = Literal["en", "hi", "te"]
ChatSenderRole = Literal["user", "assistant"]


class ChatConversationCreateRequest(BaseModel):
    title: Optional[str] = Field(default=None, max_length=255)
    language: ChatLanguageCode = "en"


ChatKnowledgeBaseStatus = Literal[
    "grounded",
    "no_relevant_evidence",
    "retrieval_unavailable",
    "disabled",
]


class ChatConversationMessageCreateRequest(BaseModel):
    sender: ChatSenderRole
    message_text: str = Field(..., min_length=1, max_length=20000)
    language: Optional[ChatLanguageCode] = None
    model_name: Optional[str] = Field(default=None, max_length=100)
    rag_grounded: Optional[bool] = False
    knowledge_base_status: Optional[ChatKnowledgeBaseStatus] = None
    sources: Optional[list[ChatSourceCitation]] = Field(default=None, max_length=25)
    evidence_notice: Optional[str] = Field(default=None, max_length=5000)

    @field_validator("message_text")
    @classmethod
    def validate_non_empty_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Message text cannot be empty or whitespace only.")
        return cleaned


class ChatConversationMessageResponse(BaseModel):
    id: str
    conversation_id: str
    sender: ChatSenderRole
    message_text: str
    language: Optional[ChatLanguageCode] = None
    model_name: Optional[str] = None
    rag_grounded: bool = False
    knowledge_base_status: Optional[ChatKnowledgeBaseStatus] = None
    sources: list[ChatSourceCitation] = Field(default_factory=list)
    evidence_notice: Optional[str] = None
    created_at: str


class ChatConversationSummaryResponse(BaseModel):
    id: str
    user_id: str
    title: Optional[str] = None
    language: ChatLanguageCode = "en"
    message_count: int = 0
    created_at: str
    updated_at: str


class ChatConversationListResponse(BaseModel):
    success: bool = True
    total: int
    conversations: list[ChatConversationSummaryResponse] = Field(default_factory=list)


class ChatConversationDetailResponse(ChatConversationSummaryResponse):
    messages: list[ChatConversationMessageResponse] = Field(default_factory=list)
