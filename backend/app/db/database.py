from contextlib import contextmanager
import os
from pathlib import Path
import sqlite3
import threading
from typing import Iterator

BACKEND_ROOT = Path(__file__).resolve().parents[2]
_INIT_LOCK = threading.Lock()
_INITIALIZED_PATHS: set[Path] = set()


def get_database_path() -> Path:
    configured = os.getenv("KRISHIMITRA_DB_PATH")
    if configured:
        return Path(configured).expanduser().resolve()
    return BACKEND_ROOT / "data" / "krishimitra.db"


def get_uploads_dir() -> Path:
    configured = os.getenv("KRISHIMITRA_UPLOADS_DIR")
    if configured:
        return Path(configured).expanduser().resolve()
    return BACKEND_ROOT / "data" / "uploads"


def _connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=30.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    return conn


def init_db(db_path: Path | None = None) -> Path:
    target = (db_path or get_database_path()).resolve()
    with _INIT_LOCK:
        conn = _connect(target)
        try:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id TEXT PRIMARY KEY,
                    full_name TEXT NOT NULL,
                    email TEXT NOT NULL UNIQUE,
                    password_hash TEXT NOT NULL,
                    phone_number TEXT NOT NULL DEFAULT '',
                    preferred_language TEXT NOT NULL DEFAULT 'en',
                    farm_location TEXT NOT NULL DEFAULT '',
                    state TEXT NOT NULL DEFAULT '',
                    district TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS revoked_tokens (
                    jti TEXT PRIMARY KEY,
                    expires_at TEXT NOT NULL,
                    revoked_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS password_reset_tokens (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    token_hash TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    used INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS farms (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    name TEXT NOT NULL,
                    location TEXT NOT NULL,
                    size_acres REAL NOT NULL DEFAULT 1.0,
                    soil_type TEXT NOT NULL DEFAULT 'Loam',
                    irrigation_type TEXT NOT NULL DEFAULT 'Drip',
                    crops_json TEXT NOT NULL DEFAULT '[]',
                    notes TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_farms_user ON farms (user_id);

                CREATE TABLE IF NOT EXISTS diagnosis_history (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    farm_id TEXT,
                    filename TEXT NOT NULL,
                    image_rel_path TEXT,
                    plant_name TEXT,
                    crop_identification_source TEXT NOT NULL DEFAULT 'bioclip',
                    bioclip_verified INTEGER NOT NULL DEFAULT 1,
                    plant_status TEXT NOT NULL,
                    plant_confidence REAL,
                    disease_name TEXT,
                    disease_status TEXT,
                    disease_confidence REAL,
                    is_healthy INTEGER,
                    crop_support_tier TEXT,
                    language TEXT NOT NULL DEFAULT 'en',
                    weather_json TEXT,
                    structured_sections_json TEXT,
                    sources_json TEXT,
                    summary TEXT NOT NULL DEFAULT '',
                    report_json TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_history_user_created
                ON diagnosis_history (user_id, created_at DESC);
                """
            )
            conn.commit()
            _INITIALIZED_PATHS.add(target)
        finally:
            conn.close()
    get_uploads_dir().mkdir(parents=True, exist_ok=True)
    return target


@contextmanager
def get_db_connection() -> Iterator[sqlite3.Connection]:
    target = get_database_path().resolve()
    if target not in _INITIALIZED_PATHS or not target.exists():
        init_db(target)
    conn = _connect(target)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
