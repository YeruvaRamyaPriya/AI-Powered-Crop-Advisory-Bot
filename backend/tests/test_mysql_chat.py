from datetime import datetime, timezone
import sqlite3
import uuid

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import text

from app.db.database import init_db
from app.db.models import ChatConversationRecord, ChatMessageRecord, UserRecord
from app.db.mysql import MySQLDatabaseError, SessionLocal, get_engine, reset_mysql_engine
from app.main import app
from app.routes import auth_routes, chat_routes
from app.schemas.auth_schema import UserProfileResponse
from app.schemas.chat_schema import ChatConversationCreateRequest
from app.services.chat_history_service import ChatHistoryError, chat_history_service


@pytest.fixture
def isolated_sqlite_and_mysql(tmp_path, monkeypatch):
    db_path = tmp_path / "test_chat_sqlite.db"
    uploads_dir = tmp_path / "uploads"
    monkeypatch.setenv("KRISHIMITRA_DB_PATH", str(db_path))
    monkeypatch.setenv("KRISHIMITRA_UPLOADS_DIR", str(uploads_dir))
    monkeypatch.setenv("AUTH_SECRET_KEY", "test-only-signing-key-at-least-32-chars")
    init_db(db_path)

    reset_mysql_engine()
    try:
        engine = get_engine()
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
            if engine.dialect.name != "mysql":
                pytest.skip("Requires MySQL DATABASE_URL.")
    except MySQLDatabaseError:
        pytest.skip("MySQL database not configured in environment.")

    tracked_emails: list[str] = []

    def track_email(email: str) -> str:
        tracked_emails.append(email.strip().lower())
        return email

    yield db_path, track_email

    if tracked_emails:
        session = SessionLocal()
        try:
            session.query(UserRecord).filter(UserRecord.email.in_(tracked_emails)).delete(
                synchronize_session=False
            )
            session.commit()
        finally:
            session.close()


def _signup(client: TestClient, email: str, full_name: str) -> dict:
    res = client.post(
        "/api/auth/signup",
        json={
            "full_name": full_name,
            "email": email,
            "password": "StrongChatPassword123!",
            "preferred_language": "en",
        },
    )
    assert res.status_code == 201, res.text
    return res.json()


def test_unauthenticated_chat_conversation_requests_return_401():
    client = TestClient(app)
    assert client.get("/api/chat/conversations").status_code == 401
    assert client.post("/api/chat/conversations", json={"title": "Test"}).status_code == 401
    assert client.get("/api/chat/conversations/1").status_code == 401
    assert (
        client.post(
            "/api/chat/conversations/1/messages",
            json={"sender": "user", "message_text": "Hello"},
        ).status_code
        == 401
    )
    assert client.delete("/api/chat/conversations/1").status_code == 401


def test_mysql_chat_crud_ordering_unicode_utc_and_isolation(isolated_sqlite_and_mysql):
    sqlite_path, track_email = isolated_sqlite_and_mysql
    client = TestClient(app)
    tag = uuid.uuid4().hex[:8]

    email_a = track_email(f"chata.{tag}@example.com")
    email_b = track_email(f"chatb.{tag}@example.com")
    auth_a = _signup(client, email_a, "Chat Farmer A")
    auth_b = _signup(client, email_b, "Chat Farmer B")
    headers_a = {"Authorization": f"Bearer {auth_a['access_token']}"}
    headers_b = {"Authorization": f"Bearer {auth_b['access_token']}"}
    uid_a = auth_a["user"]["id"]

    # Create two conversations (English and Telugu Unicode title)
    before_utc = datetime.now(timezone.utc)
    c1_res = client.post(
        "/api/chat/conversations",
        headers=headers_a,
        json={"title": "Tomato early blight advice", "language": "en"},
    )
    after_utc = datetime.now(timezone.utc)
    assert c1_res.status_code == 201, c1_res.text
    c1 = c1_res.json()
    c1_id = c1["id"]
    assert isinstance(c1_id, str) and c1_id.isdigit()
    assert c1["user_id"] == uid_a
    assert c1["language"] == "en"
    assert c1["message_count"] == 0
    assert c1["messages"] == []
    assert c1["created_at"].endswith("+00:00")
    parsed_c1_ts = datetime.fromisoformat(c1["created_at"])
    assert (before_utc.timestamp() - 5) <= parsed_c1_ts.timestamp() <= (after_utc.timestamp() + 5)

    c2_res = client.post(
        "/api/chat/conversations",
        headers=headers_a,
        json={"title": "టొమాటో తెగులు నిర్వహణ 🌱", "language": "te"},
    )
    assert c2_res.status_code == 201, c2_res.text
    c2_id = c2_res.json()["id"]
    assert c2_res.json()["title"] == "టొమాటో తెగులు నిర్వహణ 🌱"
    assert c2_res.json()["language"] == "te"

    # Verify DB stores normalized language strings ("English", "Telugu")
    session = SessionLocal()
    try:
        db_c1 = session.query(ChatConversationRecord).filter(
            ChatConversationRecord.conversation_id == int(c1_id)
        ).first()
        db_c2 = session.query(ChatConversationRecord).filter(
            ChatConversationRecord.conversation_id == int(c2_id)
        ).first()
        assert db_c1 is not None and db_c1.language == "English"
        assert db_c2 is not None and db_c2.language == "Telugu"
    finally:
        session.close()

    # Add user & assistant messages across English, Hindi, and Telugu (with emoji)
    m1_res = client.post(
        f"/api/chat/conversations/{c1_id}/messages",
        headers=headers_a,
        json={"sender": "user", "message_text": "How do I manage early blight on tomato?"},
    )
    assert m1_res.status_code == 201, m1_res.text
    m1 = m1_res.json()
    assert m1["sender"] == "user"
    assert m1["language"] == "en"
    assert m1["model_name"] is None
    assert m1["created_at"].endswith("+00:00")

    m2_res = client.post(
        f"/api/chat/conversations/{c1_id}/messages",
        headers=headers_a,
        json={
            "sender": "assistant",
            "message_text": "टमाटर में अगेती झुलसा के लिए संक्रमित पत्तियां हटाएं। 🌿",
            "language": "hi",
            "model_name": "llama-3.3-70b-versatile",
            "rag_grounded": True,
            "knowledge_base_status": "grounded",
            "sources": [
                {
                    "document_title": "AESA based IPM - Tomato (Package No. 18)",
                    "source_organization": "NIPHM / ICAR-NCIPM",
                    "page_number": 63,
                    "source_url": "https://niphm.gov.in/IPMPackages/Tomato.pdf",
                    "similarity_score": 0.8742,
                }
            ],
            "evidence_notice": "Grounded in NIPHM IPM manual.",
        },
    )
    assert m2_res.status_code == 201, m2_res.text
    assert m2_res.json()["language"] == "hi"
    assert m2_res.json()["model_name"] == "llama-3.3-70b-versatile"
    assert m2_res.json()["rag_grounded"] is True
    assert m2_res.json()["knowledge_base_status"] == "grounded"
    assert len(m2_res.json()["sources"]) == 1
    assert m2_res.json()["sources"][0]["page_number"] == 63
    assert m2_res.json()["evidence_notice"] == "Grounded in NIPHM IPM manual."

    m3_res = client.post(
        f"/api/chat/conversations/{c1_id}/messages",
        headers=headers_a,
        json={
            "sender": "assistant",
            "message_text": "టొమాటో మొక్కలలో దిగువ ఆకులను తొలగించండి.",
            "language": "te",
            "model_name": "llama-3.3-70b-versatile",
        },
    )
    assert m3_res.status_code == 201, m3_res.text

    # Reject whitespace-only message text
    bad_msg = client.post(
        f"/api/chat/conversations/{c1_id}/messages",
        headers=headers_a,
        json={"sender": "user", "message_text": "   \t\n  "},
    )
    assert bad_msg.status_code == 422

    # Retrieve conversation and verify strict message ordering & Unicode fidelity
    detail_res = client.get(f"/api/chat/conversations/{c1_id}", headers=headers_a)
    assert detail_res.status_code == 200
    detail = detail_res.json()
    assert detail["message_count"] == 3
    assert [m["id"] for m in detail["messages"]] == [m1["id"], m2_res.json()["id"], m3_res.json()["id"]]
    assert detail["messages"][1]["message_text"] == "टमाटर में अगेती झुलसा के लिए संक्रमित पत्तियां हटाएं। 🌿"
    assert detail["messages"][1]["rag_grounded"] is True
    assert detail["messages"][1]["knowledge_base_status"] == "grounded"
    assert detail["messages"][1]["sources"][0]["document_title"] == "AESA based IPM - Tomato (Package No. 18)"
    assert detail["messages"][1]["sources"][0]["page_number"] == 63
    assert detail["messages"][1]["evidence_notice"] == "Grounded in NIPHM IPM manual."
    assert detail["messages"][2]["message_text"] == "టొమాటో మొక్కలలో దిగువ ఆకులను తొలగించండి."

    # List conversations and verify counts + User A isolation from User B
    list_a = client.get("/api/chat/conversations?limit=10", headers=headers_a)
    assert list_a.status_code == 200
    assert list_a.json()["total"] == 2
    counts_by_id = {c["id"]: c["message_count"] for c in list_a.json()["conversations"]}
    assert counts_by_id[c1_id] == 3
    assert counts_by_id[c2_id] == 0

    # Cross-user protection
    assert client.get("/api/chat/conversations", headers=headers_b).json()["conversations"] == []
    assert client.get(f"/api/chat/conversations/{c1_id}", headers=headers_b).status_code == 404
    assert (
        client.post(
            f"/api/chat/conversations/{c1_id}/messages",
            headers=headers_b,
            json={"sender": "user", "message_text": "Unauthorized"},
        ).status_code
        == 404
    )
    assert client.delete(f"/api/chat/conversations/{c1_id}", headers=headers_b).status_code == 404

    # Invalid / non-numeric IDs safely return 404
    for bad_id in ("conv_legacy123", "0", "-5", "abc", "999999999"):
        assert client.get(f"/api/chat/conversations/{bad_id}", headers=headers_a).status_code == 404
        assert (
            client.post(
                f"/api/chat/conversations/{bad_id}/messages",
                headers=headers_a,
                json={"sender": "user", "message_text": "Nope"},
            ).status_code
            == 404
        )
        assert client.delete(f"/api/chat/conversations/{bad_id}", headers=headers_a).status_code == 404

    # Delete conversation cascades to chat_messages
    del_res = client.delete(f"/api/chat/conversations/{c1_id}", headers=headers_a)
    assert del_res.status_code == 200
    assert del_res.json() == {"success": True}
    assert client.get(f"/api/chat/conversations/{c1_id}", headers=headers_a).status_code == 404
    assert client.delete(f"/api/chat/conversations/{c1_id}", headers=headers_a).status_code == 404

    session = SessionLocal()
    try:
        assert (
            session.query(ChatMessageRecord)
            .filter(ChatMessageRecord.conversation_id == int(c1_id))
            .count()
            == 0
        )
    finally:
        session.close()

    # Confirm SQLite schema was never altered with chat tables
    conn = sqlite3.connect(str(sqlite_path))
    sqlite_tables = {
        r[0]
        for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
    }
    conn.close()
    assert "chat_conversations" not in sqlite_tables
    assert "chat_messages" not in sqlite_tables


def test_chat_history_database_outage_returns_safe_503(monkeypatch):
    client = TestClient(app)
    dummy_user = UserProfileResponse(
        id="1",
        full_name="Test Farmer",
        email="outage@example.com",
        created_at="2026-01-01T00:00:00+00:00",
        updated_at="2026-01-01T00:00:00+00:00",
    )

    app.dependency_overrides[auth_routes.get_current_user] = lambda: dummy_user
    try:
        def _fake_get_db():
            raise MySQLDatabaseError(
                status_code=503,
                error_code="DATABASE_CONNECTION_ERROR",
                message="mysql+pymysql://secretuser:TopSecretPass99!@localhost/krishimitra",
            )
            yield  # pragma: no cover

        monkeypatch.setattr(chat_routes, "get_db", _fake_get_db)
        res = client.get("/api/chat/conversations")
        assert res.status_code == 503
        assert "TopSecretPass99!" not in res.text
        assert "secretuser" not in res.text
        assert res.json()["detail"]["error"] == "database_unavailable"

        import app.services.chat_history_service as chs_mod

        def _fail_session():
            raise MySQLDatabaseError(
                status_code=503,
                error_code="DATABASE_CONNECTION_ERROR",
                message="TopSecretPass99!",
            )

        monkeypatch.setattr(chs_mod, "SessionLocal", _fail_session)
        with pytest.raises(ChatHistoryError) as exc_info:
            chat_history_service.create_conversation(
                "1",
                ChatConversationCreateRequest(title="Outage Conv", language="en"),
            )
        assert exc_info.value.status_code == 503
        assert "TopSecretPass99!" not in exc_info.value.message
    finally:
        app.dependency_overrides.clear()
