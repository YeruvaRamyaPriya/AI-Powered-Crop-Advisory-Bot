from fastapi import APIRouter
from fastapi.responses import JSONResponse

from app.routes.knowledge_routes import knowledge_retrieval_service
from app.schemas.chat_schema import (
    ChatErrorResponse,
    ChatMessageRequest,
    ChatMessageResponse,
)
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
