from fastapi.testclient import TestClient
from sqlalchemy import text
import pytest

from app.main import app
from app.db.mysql import (
    MySQLDatabaseError,
    get_db,
    get_engine,
    reset_mysql_engine,
)


def test_database_health_missing_url_returns_503_without_secrets(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "")
    reset_mysql_engine()
    client = TestClient(app)

    res = client.get("/api/database/health")
    assert res.status_code == 503
    body = res.json()
    assert body["success"] is False
    assert body["status"] == "unhealthy"
    assert body["error_code"] == "DATABASE_NOT_CONFIGURED"
    assert "mysql" not in body["message"].lower() or "database_url" in body["message"].lower()


def test_database_health_unreachable_server_hides_credentials(monkeypatch):
    secret_url = "mysql+pymysql://secretuser:SuperSecretPass99!@127.0.0.1:59999/krishimitra"
    monkeypatch.setenv("DATABASE_URL", secret_url)
    reset_mysql_engine()
    client = TestClient(app)

    res = client.get("/api/database/health")
    assert res.status_code == 503
    text_body = res.text
    assert "SuperSecretPass99!" not in text_body
    assert "secretuser" not in text_body
    assert res.json()["error_code"] == "DATABASE_CONNECTION_ERROR"


def test_database_health_reports_existing_tables_readonly_and_get_db_closes(tmp_path, monkeypatch):
    db_file = tmp_path / "sample_readonly.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_file.as_posix()}")
    reset_mysql_engine()

    engine = get_engine()
    with engine.begin() as conn:
        conn.execute(text("CREATE TABLE farmers (id INTEGER PRIMARY KEY, name TEXT)"))
        conn.execute(text("CREATE TABLE diagnoses (id INTEGER PRIMARY KEY, crop TEXT)"))

    client = TestClient(app)
    res = client.get("/api/database/health")
    assert res.status_code == 200
    body = res.json()
    assert body["success"] is True
    assert body["status"] == "healthy"
    assert body["table_count"] == 2
    assert set(body["tables"]) == {"farmers", "diagnoses"}

    # Verify get_db dependency yields a usable Session and closes cleanly
    gen = get_db()
    session = next(gen)
    assert session.execute(text("SELECT 1")).scalar() == 1
    with pytest.raises(StopIteration):
        next(gen)
    reset_mysql_engine()


def test_live_mysql_krishimitra_connection_readonly():
    reset_mysql_engine()
    try:
        client = TestClient(app)
        res = client.get("/api/database/health")
    except MySQLDatabaseError:
        pytest.skip("MySQL database not configured in environment.")
        return

    if res.status_code == 503 and res.json().get("error_code") == "DATABASE_NOT_CONFIGURED":
        pytest.skip("DATABASE_URL not configured.")

    assert res.status_code == 200, res.text
    body = res.json()
    assert body["success"] is True
    assert body["status"] == "healthy"
    assert body["dialect"] == "mysql"
    assert body["database"] == "krishimitra"
    assert body["table_count"] == 10
    assert len(body["tables"]) == 10
