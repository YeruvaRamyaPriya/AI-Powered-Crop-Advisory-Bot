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

logger = logging.getLogger(__name__)

BACKEND_ENV_PATH = Path(__file__).resolve().parents[2] / ".env"
DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"

KRISHIMITRA_SYSTEM_PROMPT = """You are KrishiMitra AI, a helpful agricultural assistant for Indian farmers.

Guidelines:
- Answer questions clearly about crops, irrigation, soil health, pests, weather, and plant care using simple, farmer-friendly language.
- Support English, Hindi (Devanagari script), and Telugu (Telugu script). Always reply in the farmer's selected or used language.
- Keep responses concise (normally 2-3 short sentences) with practical recommendations and important precautions.
- Prioritize preventive, cultural, mechanical, and biological practices before chemical options.
- Avoid unnecessary apologies, disclaimers, or technical explanations.

Safety & Honesty Rules:
- Never fabricate citations, document titles, page numbers, URLs, or official references.
- Never claim an answer is verified by ICAR, NIPHM, or any other institution.
- Never invent pesticide brand names, chemical dosages, mixing ratios, or spray schedules.
- Advise consulting a local Krishi Vigyan Kendra (KVK) or agricultural officer before applying chemical treatments or when symptoms are severe or unclear."""

_CHAT_LANGUAGE_DIRECTIVES = {
    "en": "Respond strictly in simple, clear English.",
    "hi": "Respond strictly in simple, clear Hindi using Devanagari script.",
    "te": "Respond strictly in simple, clear Telugu using Telugu script.",
}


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


def _build_user_prompt(
    user_message: str,
    *,
    language: Optional[str] = None,
    concise: bool = True,
) -> str:
    if not concise:
        return user_message
    lang_rule = _CHAT_LANGUAGE_DIRECTIVES.get(
        (language or "").strip().lower(),
        "Respond in the same language as the farmer's message (English, Hindi, or Telugu).",
    )
    return (
        f"{lang_rule} Give a direct, helpful answer in 2-3 short sentences with simple "
        f"practical advice and an important precaution if relevant. Do not add citations, "
        f"apologies, or technical disclaimers.\n\n"
        f"Question: {user_message}"
    )


class GroqChatService:
    """
    Standalone asynchronous agricultural chatbot service backed by the Groq AsyncGroq SDK.
    Works completely independently without local embedding models, FAISS, or Knowledge Base files.
    """

    def __init__(
        self,
        env_path: Path = BACKEND_ENV_PATH,
        client_factory: Callable[[str], AsyncGroq] | None = None,
    ) -> None:
        if env_path.exists():
            load_dotenv(dotenv_path=env_path, override=False)
        self._env_path = env_path
        self._client_factory = client_factory or (
            lambda api_key: AsyncGroq(api_key=api_key, timeout=45.0, max_retries=1)
        )
        self._cached_client: AsyncGroq | None = None
        self._cached_key_hash: int | None = None

    def get_model_name(self) -> str:
        raw_model = os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL)
        cleaned = raw_model.strip() if raw_model else ""
        return cleaned or DEFAULT_GROQ_MODEL

    def is_configured(self) -> bool:
        api_key = os.getenv("GROQ_API_KEY", "").strip()
        return bool(api_key)

    def _get_client(self) -> AsyncGroq:
        if not os.getenv("GROQ_API_KEY") and self._env_path.exists():
            load_dotenv(dotenv_path=self._env_path, override=False)

        api_key = os.getenv("GROQ_API_KEY", "").strip()
        if not api_key:
            raise GroqServiceError(
                status_code=503,
                error_code="GROQ_API_KEY_MISSING",
                message="Agricultural assistant service is temporarily unavailable.",
            )

        key_sig = hash(api_key)
        if self._cached_client is None or self._cached_key_hash != key_sig:
            self._cached_client = self._client_factory(api_key)
            self._cached_key_hash = key_sig
        return self._cached_client

    async def generate_chat_reply(
        self,
        message: str,
        *,
        language: Optional[str] = None,
        max_completion_tokens: int = 1024,
        concise: bool = True,
    ) -> ChatGenerationResult:
        cleaned_message = (message or "").strip()
        if not cleaned_message:
            raise GroqServiceError(
                status_code=400,
                error_code="EMPTY_MESSAGE",
                message="Message cannot be empty.",
            )

        model = self.get_model_name()
        client = self._get_client()
        user_prompt = _build_user_prompt(
            cleaned_message,
            language=language,
            concise=concise,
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
        except (AuthenticationError, PermissionDeniedError):
            logger.warning("Groq authentication error occurred.")
            raise GroqServiceError(
                status_code=502,
                error_code="GROQ_INVALID_API_KEY",
                message="Unable to connect to the agricultural assistant right now.",
            ) from None
        except NotFoundError:
            logger.warning("Groq model not found or inaccessible.")
            raise GroqServiceError(
                status_code=502,
                error_code="GROQ_MODEL_NOT_FOUND",
                message="Configured AI model is currently unavailable.",
            ) from None
        except RateLimitError:
            logger.warning("Groq rate limit reached.")
            raise GroqServiceError(
                status_code=429,
                error_code="GROQ_RATE_LIMIT_EXCEEDED",
                message="The agricultural assistant is busy right now. Please try again shortly.",
            ) from None
        except APITimeoutError:
            logger.warning("Groq request timed out.")
            raise GroqServiceError(
                status_code=504,
                error_code="GROQ_TIMEOUT",
                message="The agricultural assistant took too long to respond. Please try again.",
            ) from None
        except (APIConnectionError, APIStatusError, APIError):
            logger.warning("Groq upstream error.")
            raise GroqServiceError(
                status_code=502,
                error_code="GROQ_SERVICE_ERROR",
                message="Unable to reach the agricultural assistant right now. Please try again later.",
            ) from None
        except Exception as exc:
            logger.warning("Unexpected Groq chat failure (%s).", type(exc).__name__)
            raise GroqServiceError(
                status_code=502,
                error_code="GROQ_SERVICE_ERROR",
                message="Unable to generate a response right now. Please try again.",
            ) from None

        choices = getattr(completion, "choices", None) or []
        reply_text = ""
        if choices and getattr(choices[0], "message", None) is not None:
            reply_text = (choices[0].message.content or "").strip()

        if not reply_text:
            raise GroqServiceError(
                status_code=502,
                error_code="GROQ_EMPTY_RESPONSE",
                message="The agricultural assistant returned an empty response. Please try again.",
            )

        used_model = getattr(completion, "model", None) or model
        return ChatGenerationResult(reply=reply_text, model=used_model)

    async def generate_reply(self, message: str) -> tuple[str, str]:
        """Backward-compatible wrapper returning (reply, model)."""
        res = await self.generate_chat_reply(message=message)
        return res.reply, res.model
