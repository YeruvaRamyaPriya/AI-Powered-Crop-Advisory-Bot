from contextlib import contextmanager
from datetime import datetime, timezone
import logging
from typing import Any, Iterator, Optional

from sqlalchemy import func
from sqlalchemy.exc import DataError, IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from app.db.models import ChatConversationRecord, ChatMessageRecord
from app.db.mysql import MySQLDatabaseError, SessionLocal
from app.schemas.chat_schema import (
    ChatConversationCreateRequest,
    ChatConversationDetailResponse,
    ChatConversationMessageCreateRequest,
    ChatConversationMessageResponse,
    ChatConversationSummaryResponse,
    ChatLanguageCode,
)
from app.services.auth_service import db_to_lang_code, lang_code_to_db

logger = logging.getLogger(__name__)


class ChatHistoryError(Exception):
    """Secret-safe exception raised for chat persistence and validation errors."""

    def __init__(self, code: str, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _epoch_to_utc_iso(epoch: Any, fallback_dt: Optional[datetime]) -> str:
    if epoch is not None:
        try:
            return datetime.fromtimestamp(float(epoch), tz=timezone.utc).isoformat()
        except (TypeError, ValueError, OSError):
            pass
    if fallback_dt is None:
        return _utc_iso()
    if fallback_dt.tzinfo is None:
        return fallback_dt.replace(tzinfo=timezone.utc).isoformat()
    return fallback_dt.astimezone(timezone.utc).isoformat()


def _parse_positive_int(value: Any) -> Optional[int]:
    cleaned = str(value if value is not None else "").strip()
    if not cleaned or not cleaned.isascii() or not cleaned.isdigit():
        return None
    parsed = int(cleaned)
    return parsed if parsed > 0 else None


def _normalize_title(raw: Optional[str]) -> Optional[str]:
    if raw is None:
        return None
    cleaned = raw.strip()
    if not cleaned:
        return None
    return cleaned[:255]


def _normalize_model_name(raw: Optional[str]) -> Optional[str]:
    if raw is None:
        return None
    cleaned = raw.strip()
    if not cleaned:
        return None
    return cleaned[:100]


def _to_lang_code(raw: Optional[str]) -> Optional[ChatLanguageCode]:
    if not raw:
        return None
    return db_to_lang_code(raw)


@contextmanager
def _mysql_chat_session_scope(db: Optional[Session] = None) -> Iterator[Session]:
    owns_session = db is None
    try:
        session = db if db is not None else SessionLocal()
    except MySQLDatabaseError as exc:
        logger.warning("MySQL chat session creation failed (%s).", exc.error_code)
        raise ChatHistoryError(
            "database_unavailable",
            "Chat history database is temporarily unavailable.",
            status_code=503,
        ) from None
    except SQLAlchemyError as exc:
        logger.warning("SQLAlchemy chat session error (%s).", type(exc).__name__)
        raise ChatHistoryError(
            "database_unavailable",
            "Chat history database is temporarily unavailable.",
            status_code=503,
        ) from None

    try:
        yield session
    except ChatHistoryError:
        session.rollback()
        raise
    except (IntegrityError, DataError) as exc:
        session.rollback()
        logger.warning("MySQL chat data constraint error (%s).", type(exc).__name__)
        raise ChatHistoryError(
            "chat_data_invalid",
            "Chat record could not be saved due to invalid or conflicting values.",
            status_code=422,
        ) from None
    except MySQLDatabaseError as exc:
        session.rollback()
        logger.warning("MySQL chat operation failed (%s).", exc.error_code)
        raise ChatHistoryError(
            "database_unavailable",
            "Chat history database is temporarily unavailable.",
            status_code=503,
        ) from None
    except SQLAlchemyError as exc:
        session.rollback()
        logger.warning("SQLAlchemy chat query failed (%s).", type(exc).__name__)
        raise ChatHistoryError(
            "database_unavailable",
            "Chat history database is temporarily unavailable.",
            status_code=503,
        ) from None
    finally:
        if owns_session:
            session.close()


def _message_to_response(
    msg: ChatMessageRecord,
    created_epoch: Any = None,
) -> ChatConversationMessageResponse:
    raw_sources = msg.sources_json if isinstance(msg.sources_json, list) else []
    kb_status = msg.knowledge_base_status
    if kb_status not in {
        "grounded",
        "no_relevant_evidence",
        "retrieval_unavailable",
        "disabled",
    }:
        kb_status = None
    return ChatConversationMessageResponse(
        id=str(msg.message_id),
        conversation_id=str(msg.conversation_id),
        sender=msg.sender,  # type: ignore[arg-type]
        message_text=msg.message_text,
        language=_to_lang_code(msg.language),
        model_name=msg.model_name,
        rag_grounded=bool(msg.rag_grounded),
        knowledge_base_status=kb_status,  # type: ignore[arg-type]
        sources=raw_sources,
        evidence_notice=msg.evidence_notice,
        created_at=_epoch_to_utc_iso(created_epoch, msg.created_at),
    )


def _conversation_to_summary(
    conv: ChatConversationRecord,
    *,
    message_count: int = 0,
    created_epoch: Any = None,
    updated_epoch: Any = None,
) -> ChatConversationSummaryResponse:
    return ChatConversationSummaryResponse(
        id=str(conv.conversation_id),
        user_id=str(conv.user_id),
        title=conv.conversation_title,
        language=db_to_lang_code(conv.language),
        message_count=int(message_count),
        created_at=_epoch_to_utc_iso(created_epoch, conv.created_at),
        updated_at=_epoch_to_utc_iso(updated_epoch, conv.updated_at or conv.created_at),
    )


class ChatHistoryService:
    def create_conversation(
        self,
        user_id: str,
        req: ChatConversationCreateRequest,
        db: Optional[Session] = None,
    ) -> ChatConversationDetailResponse:
        mysql_user_id = _parse_positive_int(user_id)
        if mysql_user_id is None:
            raise ChatHistoryError("user_not_found", "Account not found.", status_code=404)

        with _mysql_chat_session_scope(db) as session:
            conv = ChatConversationRecord(
                user_id=mysql_user_id,
                conversation_title=_normalize_title(req.title),
                language=lang_code_to_db(req.language),
            )
            session.add(conv)
            session.flush()
            conversation_id = conv.conversation_id
            session.commit()

            row = (
                session.query(
                    ChatConversationRecord,
                    func.unix_timestamp(ChatConversationRecord.created_at),
                    func.unix_timestamp(ChatConversationRecord.updated_at),
                )
                .filter(
                    ChatConversationRecord.conversation_id == conversation_id,
                    ChatConversationRecord.user_id == mysql_user_id,
                )
                .first()
            )
            assert row is not None
            summary = _conversation_to_summary(
                row[0],
                message_count=0,
                created_epoch=row[1],
                updated_epoch=row[2],
            )
            return ChatConversationDetailResponse(**summary.model_dump(), messages=[])

    def list_conversations(
        self,
        user_id: str,
        limit: int = 50,
        db: Optional[Session] = None,
    ) -> list[ChatConversationSummaryResponse]:
        mysql_user_id = _parse_positive_int(user_id)
        if mysql_user_id is None:
            return []
        safe_limit = max(1, min(limit, 100))

        with _mysql_chat_session_scope(db) as session:
            count_subq = (
                session.query(
                    ChatMessageRecord.conversation_id.label("conv_id"),
                    func.count(ChatMessageRecord.message_id).label("msg_count"),
                )
                .group_by(ChatMessageRecord.conversation_id)
                .subquery()
            )
            rows = (
                session.query(
                    ChatConversationRecord,
                    func.coalesce(count_subq.c.msg_count, 0),
                    func.unix_timestamp(ChatConversationRecord.created_at),
                    func.unix_timestamp(ChatConversationRecord.updated_at),
                )
                .outerjoin(
                    count_subq,
                    count_subq.c.conv_id == ChatConversationRecord.conversation_id,
                )
                .filter(ChatConversationRecord.user_id == mysql_user_id)
                .order_by(
                    ChatConversationRecord.updated_at.desc(),
                    ChatConversationRecord.conversation_id.desc(),
                )
                .limit(safe_limit)
                .all()
            )
            return [
                _conversation_to_summary(
                    row[0],
                    message_count=int(row[1] or 0),
                    created_epoch=row[2],
                    updated_epoch=row[3],
                )
                for row in rows
            ]

    def get_conversation_with_messages(
        self,
        user_id: str,
        conversation_id: str,
        db: Optional[Session] = None,
    ) -> Optional[ChatConversationDetailResponse]:
        mysql_user_id = _parse_positive_int(user_id)
        mysql_conv_id = _parse_positive_int(conversation_id)
        if mysql_user_id is None or mysql_conv_id is None:
            return None

        with _mysql_chat_session_scope(db) as session:
            conv_row = (
                session.query(
                    ChatConversationRecord,
                    func.unix_timestamp(ChatConversationRecord.created_at),
                    func.unix_timestamp(ChatConversationRecord.updated_at),
                )
                .filter(
                    ChatConversationRecord.conversation_id == mysql_conv_id,
                    ChatConversationRecord.user_id == mysql_user_id,
                )
                .first()
            )
            if conv_row is None:
                return None

            msg_rows = (
                session.query(
                    ChatMessageRecord,
                    func.unix_timestamp(ChatMessageRecord.created_at),
                )
                .filter(ChatMessageRecord.conversation_id == mysql_conv_id)
                .order_by(
                    ChatMessageRecord.created_at.asc(),
                    ChatMessageRecord.message_id.asc(),
                )
                .all()
            )
            messages = [_message_to_response(m[0], created_epoch=m[1]) for m in msg_rows]
            summary = _conversation_to_summary(
                conv_row[0],
                message_count=len(messages),
                created_epoch=conv_row[1],
                updated_epoch=conv_row[2],
            )
            return ChatConversationDetailResponse(**summary.model_dump(), messages=messages)

    def add_message(
        self,
        user_id: str,
        conversation_id: str,
        req: ChatConversationMessageCreateRequest,
        db: Optional[Session] = None,
    ) -> Optional[ChatConversationMessageResponse]:
        mysql_user_id = _parse_positive_int(user_id)
        mysql_conv_id = _parse_positive_int(conversation_id)
        if mysql_user_id is None or mysql_conv_id is None:
            return None

        with _mysql_chat_session_scope(db) as session:
            conv = (
                session.query(ChatConversationRecord)
                .filter(
                    ChatConversationRecord.conversation_id == mysql_conv_id,
                    ChatConversationRecord.user_id == mysql_user_id,
                )
                .first()
            )
            if conv is None:
                return None

            db_language = (
                lang_code_to_db(req.language)
                if req.language is not None
                else (conv.language or "English")
            )
            sources_payload: Optional[list[dict[str, Any]]] = (
                [s.model_dump() for s in req.sources] if req.sources is not None else None
            )
            evidence_notice = (
                req.evidence_notice.strip()
                if req.evidence_notice is not None and req.evidence_notice.strip()
                else None
            )
            msg = ChatMessageRecord(
                conversation_id=mysql_conv_id,
                sender=req.sender,
                message_text=req.message_text,
                language=db_language,
                model_name=_normalize_model_name(req.model_name),
                rag_grounded=bool(req.rag_grounded),
                knowledge_base_status=req.knowledge_base_status,
                sources_json=sources_payload,
                evidence_notice=evidence_notice,
            )
            session.add(msg)
            # Keep conversation ordered by latest message activity.
            conv.updated_at = func.current_timestamp()
            session.flush()
            message_id = msg.message_id
            session.commit()

            row = (
                session.query(
                    ChatMessageRecord,
                    func.unix_timestamp(ChatMessageRecord.created_at),
                )
                .filter(
                    ChatMessageRecord.message_id == message_id,
                    ChatMessageRecord.conversation_id == mysql_conv_id,
                )
                .first()
            )
            assert row is not None
            return _message_to_response(row[0], created_epoch=row[1])

    def delete_conversation(
        self,
        user_id: str,
        conversation_id: str,
        db: Optional[Session] = None,
    ) -> bool:
        mysql_user_id = _parse_positive_int(user_id)
        mysql_conv_id = _parse_positive_int(conversation_id)
        if mysql_user_id is None or mysql_conv_id is None:
            return False

        with _mysql_chat_session_scope(db) as session:
            conv = (
                session.query(ChatConversationRecord)
                .filter(
                    ChatConversationRecord.conversation_id == mysql_conv_id,
                    ChatConversationRecord.user_id == mysql_user_id,
                )
                .first()
            )
            if conv is None:
                return False
            session.delete(conv)
            session.commit()
            return True


chat_history_service = ChatHistoryService()
