from dataclasses import dataclass
import logging
import os
from pathlib import Path
import threading
from typing import Iterator, Optional

from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

logger = logging.getLogger(__name__)

BACKEND_ROOT = Path(__file__).resolve().parents[2]
ENV_PATH = BACKEND_ROOT / ".env"

_ENGINE_LOCK = threading.Lock()
_engine: Optional[Engine] = None
_SessionFactory: Optional[sessionmaker[Session]] = None
_cached_url_sig: Optional[int] = None


class Base(DeclarativeBase):
    """Declarative base available for future SQLAlchemy ORM mappings."""


class MySQLDatabaseError(Exception):
    """Secret-safe exception raised when MySQL configuration or connectivity fails."""

    def __init__(self, status_code: int, error_code: str, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_code = error_code
        self.message = message


@dataclass(frozen=True)
class DatabaseHealthStatus:
    database: str
    dialect: str
    table_count: int
    tables: list[str]


def _resolve_database_url() -> str:
    if ENV_PATH.exists():
        load_dotenv(dotenv_path=ENV_PATH, override=False)

    raw_url = (os.getenv("DATABASE_URL") or "").strip()
    if not raw_url:
        raise MySQLDatabaseError(
            status_code=503,
            error_code="DATABASE_NOT_CONFIGURED",
            message="MySQL DATABASE_URL is not configured in environment.",
        )

    # Normalize mysql:// to mysql+pymysql:// when driver is omitted.
    if raw_url.startswith("mysql://"):
        raw_url = "mysql+pymysql://" + raw_url[len("mysql://") :]

    return raw_url


def reset_mysql_engine() -> None:
    """Dispose cached SQLAlchemy engine/sessionmaker (primarily for tests)."""
    global _engine, _SessionFactory, _cached_url_sig
    with _ENGINE_LOCK:
        if _engine is not None:
            try:
                _engine.dispose()
            except Exception:
                pass
        _engine = None
        _SessionFactory = None
        _cached_url_sig = None


def get_engine() -> Engine:
    """Return a cached SQLAlchemy Engine configured from DATABASE_URL."""
    global _engine, _SessionFactory, _cached_url_sig
    url = _resolve_database_url()
    sig = hash(url)

    if _engine is not None and _cached_url_sig == sig:
        return _engine

    with _ENGINE_LOCK:
        if _engine is not None and _cached_url_sig == sig:
            return _engine
        if _engine is not None:
            try:
                _engine.dispose()
            except Exception:
                pass

        engine_kwargs: dict = {"pool_pre_ping": True}
        if url.startswith("mysql"):
            engine_kwargs.update(
                {
                    "pool_recycle": 3600,
                    "pool_size": 5,
                    "max_overflow": 10,
                    "connect_args": {"connect_timeout": 10},
                }
            )
        try:
            engine = create_engine(url, **engine_kwargs)
        except Exception as exc:
            logger.warning("SQLAlchemy engine creation failed (%s).", type(exc).__name__)
            raise MySQLDatabaseError(
                status_code=500,
                error_code="DATABASE_ENGINE_INVALID",
                message="Invalid database configuration. Please verify DATABASE_URL syntax.",
            ) from None

        _engine = engine
        _SessionFactory = sessionmaker(
            autocommit=False,
            autoflush=False,
            expire_on_commit=False,
            bind=engine,
        )
        _cached_url_sig = sig
        return _engine


def get_session_factory() -> sessionmaker[Session]:
    """Return the configured SQLAlchemy sessionmaker bound to the MySQL engine."""
    get_engine()
    assert _SessionFactory is not None
    return _SessionFactory


def SessionLocal() -> Session:
    """Create a new SQLAlchemy Session instance."""
    return get_session_factory()()


def get_db() -> Iterator[Session]:
    """FastAPI dependency yielding a scoped SQLAlchemy Session and closing it afterwards."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def check_database_health() -> DatabaseHealthStatus:
    """
    Execute read-only MySQL verification queries (`SELECT 1`, `SELECT DATABASE()`, `SHOW TABLES`)
    without creating, altering, or dropping any existing schema tables.
    """
    engine = get_engine()
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
            dialect = str(engine.dialect.name)
            if dialect == "mysql":
                db_name_row = conn.execute(text("SELECT DATABASE()")).scalar()
                db_name = str(db_name_row) if db_name_row else str(engine.url.database or "unknown")
            else:
                db_name = str(engine.url.database or dialect)

            tables: list[str] = []
            if dialect == "mysql":
                rows = conn.execute(text("SHOW TABLES")).fetchall()
                tables = sorted(str(row[0]) for row in rows if row and row[0])
            elif dialect == "sqlite":
                rows = conn.execute(
                    text("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")
                ).fetchall()
                tables = sorted(str(row[0]) for row in rows if row and row[0])

            return DatabaseHealthStatus(
                database=db_name,
                dialect=dialect,
                table_count=len(tables),
                tables=tables,
            )
    except MySQLDatabaseError:
        raise
    except SQLAlchemyError as exc:
        logger.warning("Database health check failed (%s).", type(exc).__name__)
        raise MySQLDatabaseError(
            status_code=503,
            error_code="DATABASE_CONNECTION_ERROR",
            message="Unable to connect to the configured database server. Check that MySQL is running and DATABASE_URL is valid.",
        ) from None
    except Exception as exc:
        logger.warning("Unexpected database health error (%s).", type(exc).__name__)
        raise MySQLDatabaseError(
            status_code=503,
            error_code="DATABASE_CONNECTION_ERROR",
            message="Unable to verify database connectivity.",
        ) from None
