from dataclasses import dataclass
import logging
import os
from pathlib import Path
from typing import Callable, Optional

from dotenv import load_dotenv
from groq import (
    APIConnectionError,
    APIError,
    APIStatusError,
    APITimeoutError,
    AsyncGroq,
    AuthenticationError,
    NotFoundError,
    PermissionDeniedError,
    RateLimitError,
)

from app.rag.crop_relevance import detect_crops_in_text, validate_chunks_for_query_crops
from app.rag.retrieval_service import KnowledgeRetrievalService
from app.runtime_config import is_low_memory_mode
from app.schemas.chat_schema import ChatSourceCitation
from app.schemas.knowledge_schema import RetrievedKnowledgeChunk

logger = logging.getLogger(__name__)

BACKEND_ENV_PATH = Path(__file__).resolve().parents[2] / ".env"
DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"

KRISHIMITRA_SYSTEM_PROMPT = """You are KrishiMitra AI, an intelligent, trustworthy agricultural assistant supporting farmers.

Core Responsibilities:
- Answer agricultural questions clearly about crop cultivation, irrigation, soil health, pests, and plant diseases.
- Support English, Hindi, and Telugu cleanly. Always respond in the SAME language the farmer uses (English, Hindi, or Telugu), using simple, farmer-friendly wording.
- Keep normal chatbot answers concise (normally 2–3 short sentences) with simple practical agricultural recommendations and important safety precautions.
- When retrieved knowledge-base excerpts are supplied, ground your answer in those passages and cite only the exact Document Title, Source Institution, Page Number, and Source URL provided. Even if excerpts are in English and the farmer asked in Hindi or Telugu, explain the advice clearly in the farmer's language while preserving the exact source metadata.
- Prefer preventive, cultural, mechanical, and biological control approaches when supported by retrieved sources.
- When the farmer's crop name, growth stage, region, or visible symptoms are unclear, ask concise clarifying questions.

Strict Grounding, No-Evidence & Safety Guardrails:
- NEVER invent document titles, source institutions, page numbers, or URLs. Only cite sources explicitly provided in the retrieved context block.
- NEVER invent pesticide brand names, chemical dosages, mixing ratios, or unverified application schedules. Do not recommend chemical sprays unless explicitly supported by the retrieved institutional passages, and still advise checking local label directions.
- If the context says NO RELEVANT EVIDENCE WAS FOUND or RETRIEVAL UNAVAILABLE:
  1. Explicitly tell the farmer that the knowledge base does not contain sufficient institutional evidence for this specific question.
  2. Do NOT claim or imply the response is verified by ICAR, NIPHM, or any official manual.
  3. Only offer brief general, preventive guidance if clearly labelled as general, unverified guidance, without recommending synthetic pesticides or dosages.
  4. Recommend consulting a qualified local agricultural officer, agronomist, or Krishi Vigyan Kendra (KVK)."""


class GroqServiceError(Exception):
    """Structured, secret-safe error raised when Groq chat generation cannot proceed."""

    def __init__(self, status_code: int, error_code: str, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_code = error_code
        self.message = message


@dataclass
class ChatGenerationResult:
    reply: str
    model: str
    rag_grounded: bool
    knowledge_base_status: str
    sources: list[ChatSourceCitation]
    evidence_notice: Optional[str] = None


def _build_sources(chunks: list[RetrievedKnowledgeChunk]) -> list[ChatSourceCitation]:
    seen_keys: set[tuple[str, int]] = set()
    citations: list[ChatSourceCitation] = []
    for chunk in chunks:
        dedup_key = (chunk.document_title, chunk.page_number)
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)
        citations.append(
            ChatSourceCitation(
                document_title=chunk.document_title,
                source_organization=chunk.source_organization,
                page_number=chunk.page_number,
                source_url=chunk.source_url,
                similarity_score=chunk.similarity_score,
            )
        )
    return citations


_CHAT_LANGUAGE_DIRECTIVES = {
    "en": "Respond strictly in simple, clear English.",
    "hi": "Respond strictly in simple, clear Hindi using Devanagari script.",
    "te": "Respond strictly in simple, clear Telugu using Telugu script.",
}


def _format_rag_user_prompt(
    user_message: str,
    retrieved_chunks: list[RetrievedKnowledgeChunk],
    kb_status: str,
    missing_crops: tuple[str, ...] = (),
    language: Optional[str] = None,
    concise_mode: bool = True,
) -> str:
    lang_rule = _CHAT_LANGUAGE_DIRECTIVES.get(
        (language or "").strip().lower(),
        "Respond strictly in the SAME language as the farmer's question (English, Hindi, or Telugu).",
    )
    concise_rule = (
        " Keep your reply concise (normally 2-3 sentences) with simple practical advice and key precaution."
        if concise_mode
        else ""
    )

    if kb_status == "grounded" and retrieved_chunks:
        passage_blocks: list[str] = []
        for idx, chunk in enumerate(retrieved_chunks, start=1):
            org = chunk.source_organization or "Not specified"
            url = chunk.source_url or "Not specified"
            passage_blocks.append(
                f"[Source {idx}]\n"
                f"Document Title: {chunk.document_title}\n"
                f"Source Institution: {org}\n"
                f"Page Number: {chunk.page_number}\n"
                f"Source URL: {url}\n"
                f"Similarity Score: {chunk.similarity_score}\n"
                f"Excerpt:\n{chunk.chunk_text}"
            )
        context_text = "\n\n".join(passage_blocks)
        return (
            f"RETRIEVED AGRICULTURAL KNOWLEDGE BASE CONTEXT (status: grounded):\n"
            f"{context_text}\n\n"
            f"INSTRUCTIONS: {lang_rule} Ground your answer in the retrieved passages above. "
            f"Cite only the retrieved document title, institution, page number(s), and URL. "
            f"Do not invent pesticide dosages or unsupported claims.{concise_rule}\n\n"
            f"FARMER QUESTION:\n{user_message}"
        )

    if kb_status == "retrieval_unavailable":
        return (
            f"KNOWLEDGE BASE CONTEXT STATUS: RETRIEVAL_UNAVAILABLE\n"
            f"The agricultural knowledge base could not be searched right now.\n"
            f"INSTRUCTIONS: {lang_rule} Clearly inform the farmer that official institutional "
            f"knowledge-base evidence could not be retrieved right now (do NOT pretend this answer is "
            f"verified by ICAR or NIPHM, and do NOT invent citations or URLs). Provide only clearly "
            f"labelled general, unverified guidance without inventing pesticide names or dosages, and "
            f"recommend consulting a local agricultural officer or KVK.{concise_rule}\n\n"
            f"FARMER QUESTION:\n{user_message}"
        )

    if kb_status == "disabled":
        return (
            f"KNOWLEDGE BASE CONTEXT STATUS: DISABLED_FOR_REQUEST\n"
            f"Retrieval was skipped for this request.\n"
            f"INSTRUCTIONS: {lang_rule} Clearly label any advice as general, unverified guidance "
            f"(not ICAR/NIPHM verified), never invent citations, pesticides, or dosages, and recommend "
            f"consulting a local agricultural officer or KVK.{concise_rule}\n\n"
            f"FARMER QUESTION:\n{user_message}"
        )

    crop_note = (
        f" for requested crop(s): {', '.join(missing_crops)}."
        if missing_crops
        else "."
    )
    return (
        f"KNOWLEDGE BASE CONTEXT STATUS: NO_RELEVANT_EVIDENCE_FOUND\n"
        f"No sufficiently relevant passages were found in the ingested agricultural knowledge base{crop_note}\n"
        f"INSTRUCTIONS: {lang_rule} Clearly state that the knowledge base does not yet contain "
        f"sufficient supporting institutional information for this query (do NOT pretend it is "
        f"verified by ICAR or NIPHM and do NOT invent or cite any other crop's manual). Offer only "
        f"brief preventive advice clearly labelled as general, unverified guidance without inventing "
        f"pesticide names or dosages, and recommend consulting a local agricultural officer or KVK.{concise_rule}\n\n"
        f"FARMER QUESTION:\n{user_message}"
    )


class GroqChatService:
    """
    Asynchronous agricultural chatbot service backed by Groq AsyncGroq SDK and grounded
    in the existing KrishiMitra AI FAISS retrieval pipeline.
    """

    def __init__(
        self,
        env_path: Path = BACKEND_ENV_PATH,
        client_factory: Callable[[str], AsyncGroq] | None = None,
        retrieval_service: KnowledgeRetrievalService | None = None,
    ) -> None:
        if env_path.exists():
            load_dotenv(dotenv_path=env_path, override=False)
        self._env_path = env_path
        self._client_factory = client_factory or (
            lambda api_key: AsyncGroq(api_key=api_key, timeout=45.0, max_retries=1)
        )
        self._retrieval_service = retrieval_service
        self._cached_client: AsyncGroq | None = None
        self._cached_key_hash: int | None = None

    def get_model_name(self) -> str:
        raw_model = os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL)
        cleaned = raw_model.strip() if raw_model else ""
        return cleaned or DEFAULT_GROQ_MODEL

    def is_configured(self) -> bool:
        api_key = os.getenv("GROQ_API_KEY", "").strip()
        return bool(api_key)

    def _get_retrieval_service(self) -> KnowledgeRetrievalService | None:
        return self._retrieval_service

    def _get_client(self) -> AsyncGroq:
        if not os.getenv("GROQ_API_KEY") and self._env_path.exists():
            load_dotenv(dotenv_path=self._env_path, override=False)

        api_key = os.getenv("GROQ_API_KEY", "").strip()
        if not api_key:
            raise GroqServiceError(
                status_code=503,
                error_code="GROQ_API_KEY_MISSING",
                message="Agricultural chatbot service is not configured. Missing server API key.",
            )

        key_sig = hash(api_key)
        if self._cached_client is None or self._cached_key_hash != key_sig:
            self._cached_client = self._client_factory(api_key)
            self._cached_key_hash = key_sig
        return self._cached_client

    async def generate_grounded_reply(
        self,
        message: str,
        top_k: int = 4,
        use_rag: bool = True,
        pre_retrieved_chunks: list[RetrievedKnowledgeChunk] | None = None,
        pre_kb_status: str | None = None,
        missing_crops_override: tuple[str, ...] = (),
        max_completion_tokens: int = 1800,
        language: Optional[str] = None,
    ) -> ChatGenerationResult:
        cleaned_message = (message or "").strip()
        if not cleaned_message:
            raise GroqServiceError(
                status_code=400,
                error_code="EMPTY_MESSAGE",
                message="Message cannot be empty.",
            )

        retrieved_chunks: list[RetrievedKnowledgeChunk] = []
        citations: list[ChatSourceCitation] = []
        kb_status = "disabled"
        evidence_notice: str | None = (
            "Knowledge base retrieval was disabled for this request; response reflects general, unverified guidance only."
        )

        missing_crops: tuple[str, ...] = missing_crops_override
        if pre_kb_status is not None and pre_retrieved_chunks is not None:
            retrieved_chunks = list(pre_retrieved_chunks)
            kb_status = pre_kb_status
            if retrieved_chunks and kb_status == "grounded":
                citations = _build_sources(retrieved_chunks)
                evidence_notice = (
                    "Grounded in retrieved passages from the ingested knowledge base. "
                    "Verify specific chemical recommendations with a local agricultural officer before application."
                )
            elif kb_status == "no_relevant_evidence":
                evidence_notice = (
                    "The ingested knowledge base did not contain sufficiently relevant supporting "
                    "evidence for this query. Response reflects general, unverified guidance only "
                    "and is not verified by ICAR or NIPHM."
                )
        elif use_rag:
            if is_low_memory_mode():
                # Skip local E5 + FAISS loading in low-memory mode so Groq chat stays online safely.
                kb_status = "retrieval_unavailable"
                retrieved_chunks = []
                citations = []
                evidence_notice = (
                    "Agricultural document retrieval (RAG) is temporarily unavailable in low-memory "
                    "mode. This answer is general, unverified guidance generated without local "
                    "institutional documents and is not verified by ICAR or NIPHM. Consult your "
                    "local KVK or agricultural officer before applying treatments."
                )
            else:
                retriever = self._get_retrieval_service()
                if retriever is None:
                    kb_status = "retrieval_unavailable"
                    evidence_notice = (
                        "Knowledge base retrieval service is not attached. Response reflects general, "
                        "unverified agricultural guidance only and is not verified by ICAR or NIPHM."
                    )
                else:
                    try:
                        search_res = retriever.search_knowledge(cleaned_message, top_k=top_k)
                        raw_results = list(search_res.results)
                        # Deterministic crop-relevance check even when custom/stub retrievers are used
                        crop_check = validate_chunks_for_query_crops(cleaned_message, raw_results)
                        retrieved_chunks = crop_check.matched_chunks
                        query_crops = tuple(sorted(detect_crops_in_text(cleaned_message)))
                        if retrieved_chunks:
                            kb_status = "grounded"
                            citations = _build_sources(retrieved_chunks)
                            evidence_notice = (
                                "Grounded in retrieved passages from the ingested knowledge base. "
                                "Verify specific chemical recommendations with a local agricultural officer before application."
                            )
                        else:
                            kb_status = "no_relevant_evidence"
                            missing_crops = query_crops
                            if query_crops:
                                crops_str = ", ".join(c.replace("_", " ") for c in query_crops)
                                evidence_notice = (
                                    f"The ingested knowledge base does not yet contain relevant official "
                                    f"information for the requested crop(s) ({crops_str}). Response reflects "
                                    "general, unverified guidance only and is not verified by ICAR or NIPHM."
                                )
                            else:
                                evidence_notice = (
                                    "The ingested knowledge base did not contain sufficiently relevant supporting "
                                    "evidence for this query. Response reflects general, unverified guidance only "
                                    "and is not verified by ICAR or NIPHM."
                                )
                    except Exception as exc:
                        logger.warning("RAG retrieval error during chat (%s).", type(exc).__name__)
                        kb_status = "retrieval_unavailable"
                        retrieved_chunks = []
                        citations = []
                        evidence_notice = (
                            "Knowledge base retrieval encountered an error. Response reflects general, "
                            "unverified agricultural guidance only and is not verified by ICAR or NIPHM."
                        )

        model = self.get_model_name()
        client = self._get_client()
        user_prompt = _format_rag_user_prompt(
            cleaned_message,
            retrieved_chunks,
            kb_status,
            missing_crops=missing_crops,
            language=language,
            concise_mode=(pre_kb_status is None),
        )

        try:
            completion = await client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": KRISHIMITRA_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.3,
                max_completion_tokens=max_completion_tokens,
            )
        except (AuthenticationError, PermissionDeniedError) as exc:
            logger.warning("Groq authentication error occurred (%s).", type(exc).__name__)
            raise GroqServiceError(
                status_code=502,
                error_code="GROQ_INVALID_API_KEY",
                message="Unable to authenticate with the AI service. Please verify server credentials.",
            ) from None
        except NotFoundError as exc:
            logger.warning("Groq model not found or inaccessible (%s).", type(exc).__name__)
            raise GroqServiceError(
                status_code=502,
                error_code="GROQ_MODEL_NOT_FOUND",
                message="Configured Groq model is unavailable or not enabled for this account. Check GROQ_MODEL.",
            ) from None
        except RateLimitError as exc:
            logger.warning("Groq rate limit reached (%s).", type(exc).__name__)
            raise GroqServiceError(
                status_code=429,
                error_code="GROQ_RATE_LIMIT_EXCEEDED",
                message="The agricultural assistant is receiving high traffic right now. Please try again shortly.",
            ) from None
        except APITimeoutError as exc:
            logger.warning("Groq request timed out (%s).", type(exc).__name__)
            raise GroqServiceError(
                status_code=504,
                error_code="GROQ_TIMEOUT",
                message="The agricultural assistant took too long to respond. Please try again.",
            ) from None
        except (APIConnectionError, APIStatusError, APIError) as exc:
            logger.warning("Groq upstream error (%s).", type(exc).__name__)
            raise GroqServiceError(
                status_code=502,
                error_code="GROQ_SERVICE_ERROR",
                message="Unable to reach the AI agricultural assistant right now. Please try again later.",
            ) from None
        except Exception as exc:
            logger.warning("Unexpected Groq chat failure (%s).", type(exc).__name__)
            raise GroqServiceError(
                status_code=502,
                error_code="GROQ_SERVICE_ERROR",
                message="Unable to generate a response from the AI assistant right now.",
            ) from None

        choices = getattr(completion, "choices", None) or []
        reply_text = ""
        if choices and getattr(choices[0], "message", None) is not None:
            reply_text = (choices[0].message.content or "").strip()

        if not reply_text:
            raise GroqServiceError(
                status_code=502,
                error_code="GROQ_EMPTY_RESPONSE",
                message="The AI assistant returned an empty response. Please try again.",
            )

        used_model = getattr(completion, "model", None) or model
        return ChatGenerationResult(
            reply=reply_text,
            model=used_model,
            rag_grounded=(kb_status == "grounded"),
            knowledge_base_status=kb_status,
            sources=citations,
            evidence_notice=evidence_notice,
        )

    async def generate_reply(self, message: str) -> tuple[str, str]:
        """Backward-compatible wrapper returning (reply, model)."""
        res = await self.generate_grounded_reply(message=message)
        return res.reply, res.model
