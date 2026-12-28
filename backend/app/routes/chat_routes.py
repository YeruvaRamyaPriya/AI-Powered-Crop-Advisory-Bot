from typing import Iterator

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session

from app.db.mysql import MySQLDatabaseError, get_db
from app.routes.auth_routes import get_current_user
from app.routes.knowledge_routes import knowledge_retrieval_service
from app.schemas.auth_schema import UserProfileResponse
from app.schemas.chat_schema import (
    ChatConversationCreateRequest,
    ChatConversationDetailResponse,
    ChatConversationListResponse,
    ChatConversationMessageCreateRequest,
    ChatConversationMessageResponse,
    ChatErrorResponse,
    ChatMessageRequest,
    ChatMessageResponse,
)
from app.services.chat_history_service import ChatHistoryError, chat_history_service
from app.services.groq_service import GroqChatService, GroqServiceError

router = APIRouter(prefix="/api/chat", tags=["Agricultural Chatbot"])

# Share the existing Phase 1 retrieval service instance (no duplicate model/FAISS loading)
groq_chat_service = GroqChatService(retrieval_service=knowledge_retrieval_service)


@router.post(
    "/message",
    response_model=ChatMessageResponse,
    responses={
        400: {"model": ChatErrorResponse, "description": "Empty or invalid chat message"},
        422: {"description": "Validation error on request payload"},
        429: {"model": ChatErrorResponse, "description": "Upstream Groq rate limit exceeded"},
        502: {"model": ChatErrorResponse, "description": "Invalid Groq credentials or upstream service error"},
        503: {"model": ChatErrorResponse, "description": "Groq API key missing or service unconfigured"},
        504: {"model": ChatErrorResponse, "description": "Groq request timeout"},
    },
    summary="Ask KrishiMitra AI agricultural assistant (RAG-grounded)",
    description=(
        "Retrieves relevant agricultural passages from the FAISS knowledge base using "
        "intfloat/multilingual-e5-small and quality filtering, then sends retrieved evidence "
        "with source metadata to the Groq LLM to generate a grounded response supporting "
        "English, Hindi, and Telugu."
    ),
)
async def send_chat_message(payload: ChatMessageRequest):
    try:
        result = await groq_chat_service.generate_grounded_reply(
            message=payload.message,
            top_k=payload.top_k,
            use_rag=payload.use_rag,
            language=payload.language,
        )
        return ChatMessageResponse(
            success=True,
            reply=result.reply,
            model=result.model,
            rag_grounded=result.rag_grounded,
            knowledge_base_status=result.knowledge_base_status,
            sources=result.sources,
            evidence_notice=result.evidence_notice,
        )
    except GroqServiceError as exc:
        return JSONResponse(
            status_code=exc.status_code,
            content=ChatErrorResponse(
                success=False,
                error_code=exc.error_code,
                message=exc.message,
            ).model_dump(),
        )
    except Exception:
        return JSONResponse(
            status_code=500,
            content=ChatErrorResponse(
                success=False,
                error_code="CHAT_INTERNAL_ERROR",
                message="An unexpected error occurred while processing your chat request.",
            ).model_dump(),
        )


def _chat_history_http_error(exc: ChatHistoryError) -> HTTPException:
    return HTTPException(
        status_code=exc.status_code,
        detail={
            "success": False,
            "error": exc.code,
            "message": exc.message,
        },
    )


def _get_chat_db() -> Iterator[Session]:
    try:
        yield from get_db()
    except MySQLDatabaseError:
        raise _chat_history_http_error(
            ChatHistoryError(
                "database_unavailable",
                "Chat history database is temporarily unavailable.",
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            )
        ) from None


@router.get("/conversations", response_model=ChatConversationListResponse)
async def list_conversations(
    limit: int = Query(default=50, ge=1, le=100),
    current_user: UserProfileResponse = Depends(get_current_user),
    db: Session = Depends(_get_chat_db),
) -> ChatConversationListResponse:
    try:
        conversations = chat_history_service.list_conversations(
            current_user.id,
            limit=limit,
            db=db,
        )
    except ChatHistoryError as exc:
        raise _chat_history_http_error(exc) from None
    return ChatConversationListResponse(
        success=True,
        total=len(conversations),
        conversations=conversations,
    )


@router.post(
    "/conversations",
    response_model=ChatConversationDetailResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_conversation(
    request: ChatConversationCreateRequest,
    current_user: UserProfileResponse = Depends(get_current_user),
    db: Session = Depends(_get_chat_db),
) -> ChatConversationDetailResponse:
    try:
        return chat_history_service.create_conversation(current_user.id, request, db=db)
    except ChatHistoryError as exc:
        raise _chat_history_http_error(exc) from None


@router.get(
    "/conversations/{conversation_id}",
    response_model=ChatConversationDetailResponse,
)
async def get_conversation(
    conversation_id: str,
    current_user: UserProfileResponse = Depends(get_current_user),
    db: Session = Depends(_get_chat_db),
) -> ChatConversationDetailResponse:
    try:
        conv = chat_history_service.get_conversation_with_messages(
            current_user.id,
            conversation_id,
            db=db,
        )
    except ChatHistoryError as exc:
        raise _chat_history_http_error(exc) from None
    if conv is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={
                "success": False,
                "error": "conversation_not_found",
                "message": "Chat conversation was not found for this account.",
            },
        )
    return conv


@router.post(
    "/conversations/{conversation_id}/messages",
    response_model=ChatConversationMessageResponse,
    status_code=status.HTTP_201_CREATED,
)
async def add_conversation_message(
    conversation_id: str,
    request: ChatConversationMessageCreateRequest,
    current_user: UserProfileResponse = Depends(get_current_user),
    db: Session = Depends(_get_chat_db),
) -> ChatConversationMessageResponse:
    try:
        created = chat_history_service.add_message(
            current_user.id,
            conversation_id,
            request,
            db=db,
        )
    except ChatHistoryError as exc:
        raise _chat_history_http_error(exc) from None
    if created is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={
                "success": False,
                "error": "conversation_not_found",
                "message": "Chat conversation was not found for this account.",
            },
        )
    return created


@router.delete("/conversations/{conversation_id}")
async def delete_conversation(
    conversation_id: str,
    current_user: UserProfileResponse = Depends(get_current_user),
    db: Session = Depends(_get_chat_db),
) -> dict[str, bool]:
    try:
        deleted = chat_history_service.delete_conversation(
            current_user.id,
            conversation_id,
            db=db,
        )
    except ChatHistoryError as exc:
        raise _chat_history_http_error(exc) from None
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={
                "success": False,
                "error": "conversation_not_found",
                "message": "Chat conversation was not found for this account.",
            },
        )
    return {"success": True}
