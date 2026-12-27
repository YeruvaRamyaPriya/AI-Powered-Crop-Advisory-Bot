from datetime import date
from decimal import Decimal
import json
from pathlib import Path
import sqlite3
import uuid

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import text

from app.db.database import init_db
from app.db.models import CropRecord, FarmRecord, UserRecord
from app.db.mysql import MySQLDatabaseError, SessionLocal, get_engine, reset_mysql_engine
from app.main import app
from app.routes import auth_routes, farmer_routes
from app.schemas.auth_schema import FarmCreateRequest, UserProfileResponse
from app.services.farmer_data_service import FarmerDataError, farmer_data_service
from scripts.migrate_farms_sqlite_to_mysql import migrate_eligible_sqlite_farms


@pytest.fixture
def isolated_sqlite_and_mysql(tmp_path, monkeypatch):
    """
    Isolate SQLite (shadow users, diagnosis_history, revoked_tokens) per test and
    clean up only the MySQL user rows created by this test (cascades to farms & crops).
    """
    db_path = tmp_path / "test_farms_sqlite.db"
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


def _signup(client: TestClient, email: str, full_name: str, farm_location: str = "") -> dict:
    payload = {
        "full_name": full_name,
        "email": email,
        "password": "StrongFarmPassword123!",
        "preferred_language": "en",
    }
    if farm_location:
        payload["farm_location"] = farm_location
    res = client.post("/api/auth/signup", json=payload)
    assert res.status_code == 201, res.text
    return res.json()


def test_unauthenticated_farm_requests_return_401():
    client = TestClient(app)
    assert client.get("/api/farms").status_code == 401
    assert (
        client.post(
            "/api/farms",
            json={
                "name": "Unauthorized Farm",
                "location": "Guntur",
                "size_acres": 2.0,
                "crops": ["Rice"],
            },
        ).status_code
        == 401
    )
    assert client.put("/api/farms/1", json={"name": "Updated"}).status_code == 401
    assert client.delete("/api/farms/1").status_code == 401


def test_signup_creates_primary_farm_in_mysql_not_sqlite(isolated_sqlite_and_mysql):
    sqlite_path, track_email = isolated_sqlite_and_mysql
    client = TestClient(app)
    tag = uuid.uuid4().hex[:8]

    email_with_loc = track_email(f"farmseed.{tag}@example.com")
    email_no_loc = track_email(f"farmempty.{tag}@example.com")

    auth_with_loc = _signup(client, email_with_loc, "Seeded Farmer", "Tenali, Guntur")
    uid_with_loc = int(auth_with_loc["user"]["id"])
    headers_with_loc = {"Authorization": f"Bearer {auth_with_loc['access_token']}"}

    # Verify Primary Farm exists in MySQL and is returned via GET /api/farms
    farms_resp = client.get("/api/farms", headers=headers_with_loc)
    assert farms_resp.status_code == 200
    farms = farms_resp.json()["farms"]
    assert len(farms) == 1
    assert farms[0]["id"].isdigit()
    assert farms[0]["user_id"] == str(uid_with_loc)
    assert farms[0]["name"] == "Primary Farm"
    assert farms[0]["location"] == "Tenali, Guntur"
    assert farms[0]["size_acres"] == 2.0
    assert farms[0]["soil_type"] == "Loam"
    assert farms[0]["irrigation_type"] == "Drip"
    assert farms[0]["notes"] == "Created from farmer registration."
    assert farms[0]["crops"] == []

    # Verify NO Primary Farm duplicate was inserted into SQLite `farms`
    conn = sqlite3.connect(str(sqlite_path))
    sqlite_farm_count = conn.execute(
        "SELECT COUNT(*) FROM farms WHERE user_id = ?", (str(uid_with_loc),)
    ).fetchone()[0]
    conn.close()
    assert sqlite_farm_count == 0

    # Verify signup without farm_location creates zero farms in both MySQL and SQLite
    auth_no_loc = _signup(client, email_no_loc, "No Loc Farmer", "")
    uid_no_loc = int(auth_no_loc["user"]["id"])
    headers_no_loc = {"Authorization": f"Bearer {auth_no_loc['access_token']}"}
    assert client.get("/api/farms", headers=headers_no_loc).json()["farms"] == []

    session = SessionLocal()
    try:
        assert session.query(FarmRecord).filter(FarmRecord.user_id == uid_no_loc).count() == 0
    finally:
        session.close()


def test_mysql_farm_crud_decimal_crop_sync_and_isolation(isolated_sqlite_and_mysql):
    sqlite_path, track_email = isolated_sqlite_and_mysql
    client = TestClient(app)
    tag = uuid.uuid4().hex[:8]

    email_a = track_email(f"owner.{tag}@example.com")
    email_b = track_email(f"other.{tag}@example.com")

    auth_a = _signup(client, email_a, "Owner Farmer", "")
    auth_b = _signup(client, email_b, "Other Farmer", "")
    headers_a = {"Authorization": f"Bearer {auth_a['access_token']}"}
    headers_b = {"Authorization": f"Bearer {auth_b['access_token']}"}
    uid_a = auth_a["user"]["id"]

    # Create farm with decimal area and duplicate-casing crops
    create_res = client.post(
        "/api/farms",
        headers=headers_a,
        json={
            "name": "Krishna River Plot",
            "location": "Tenali, Andhra Pradesh",
            "size_acres": 3.456,
            "soil_type": "Alluvial Loam",
            "irrigation_type": "Drip & Borewell",
            "crops": ["Tomato", "tomato", "Rice", "  ", "Chilli"],
            "notes": "East plot near canal.",
        },
    )
    assert create_res.status_code == 201, create_res.text
    created = create_res.json()
    farm_id = created["id"]
    assert isinstance(farm_id, str) and farm_id.isdigit()
    assert isinstance(created["user_id"], str) and created["user_id"] == uid_a
    assert created["size_acres"] == pytest.approx(3.46)
    assert isinstance(created["size_acres"], float)
    assert created["soil_type"] == "Alluvial Loam"
    assert created["irrigation_type"] == "Drip & Borewell"
    assert created["notes"] == "East plot near canal."
    assert created["crops"] == ["Tomato", "Rice", "Chilli"]

    # Confirm MySQL stores DECIMAL(10,2) and zero SQLite farm rows were created
    session = SessionLocal()
    try:
        db_farm = session.query(FarmRecord).filter(FarmRecord.farm_id == int(farm_id)).first()
        assert db_farm is not None
        assert db_farm.area == Decimal("3.46")
        assert db_farm.area_unit == "acres"

        # Add rich metadata on the existing Tomato crop row to verify update preserves it
        tomato_row = (
            session.query(CropRecord)
            .filter(CropRecord.farm_id == int(farm_id), CropRecord.crop_name == "Tomato")
            .first()
        )
        assert tomato_row is not None
        original_tomato_crop_id = tomato_row.crop_id
        tomato_row.scientific_name = "Solanum lycopersicum"
        tomato_row.variety = "Pusa Ruby"
        tomato_row.planting_date = date(2026, 10, 1)
        tomato_row.growth_stage = "flowering"
        tomato_row.season = "Rabi"
        tomato_row.status = "growing"
        session.commit()
    finally:
        session.close()

    conn = sqlite3.connect(str(sqlite_path))
    assert conn.execute("SELECT COUNT(*) FROM farms").fetchone()[0] == 0
    conn.close()

    # Invalid farm IDs must safely return 404 (not 422 or 500)
    for bad_id in ("farm_legacy123", "0", "-5", "abc", "999999999"):
        assert client.put(f"/api/farms/{bad_id}", headers=headers_a, json={"name": "Nope"}).status_code == 404
        assert client.delete(f"/api/farms/{bad_id}", headers=headers_a).status_code == 404

    # Cross-user access protection
    assert client.get("/api/farms", headers=headers_b).json()["farms"] == []
    assert client.put(f"/api/farms/{farm_id}", headers=headers_b, json={"name": "Hijack"}).status_code == 404
    assert client.delete(f"/api/farms/{farm_id}", headers=headers_b).status_code == 404

    # Update crops (keep Tomato with changed casing, remove Rice & Chilli, add Cotton)
    # and update decimal area & notes
    upd_res = client.put(
        f"/api/farms/{farm_id}",
        headers=headers_a,
        json={
            "size_acres": 12345.67,
            "notes": "Expanded plot after lease.",
            "crops": ["tomato", "Cotton"],
        },
    )
    assert upd_res.status_code == 200, upd_res.text
    updated = upd_res.json()
    assert updated["size_acres"] == pytest.approx(12345.67)
    assert updated["notes"] == "Expanded plot after lease."
    assert updated["crops"] == ["tomato", "Cotton"]
    assert updated["name"] == "Krishna River Plot"

    # Verify Tomato metadata & crop_id were preserved, Rice/Chilli deleted, Cotton inserted
    session = SessionLocal()
    try:
        crops_after = (
            session.query(CropRecord)
            .filter(CropRecord.farm_id == int(farm_id))
            .order_by(CropRecord.crop_id.asc())
            .all()
        )
        by_lower = {c.crop_name.lower(): c for c in crops_after}
        assert set(by_lower.keys()) == {"tomato", "cotton"}
        kept_tomato = by_lower["tomato"]
        assert kept_tomato.crop_id == original_tomato_crop_id
        assert kept_tomato.crop_name == "tomato"
        assert kept_tomato.scientific_name == "Solanum lycopersicum"
        assert kept_tomato.variety == "Pusa Ruby"
        assert kept_tomato.planting_date == date(2026, 10, 1)
        assert kept_tomato.growth_stage == "flowering"
        assert kept_tomato.season == "Rabi"
        assert kept_tomato.status == "growing"
        assert by_lower["cotton"].status == "growing"
    finally:
        session.close()

    # Overlong crop name (>150 chars) must fail cleanly with 422 and leave DB intact
    bad_crop_res = client.put(
        f"/api/farms/{farm_id}",
        headers=headers_a,
        json={"name": "Should Roll Back", "crops": ["A" * 151]},
    )
    assert bad_crop_res.status_code == 422
    farms_after_rollback = client.get("/api/farms", headers=headers_a).json()["farms"]
    assert len(farms_after_rollback) == 1
    assert farms_after_rollback[0]["name"] == "Krishna River Plot"
    assert set(farms_after_rollback[0]["crops"]) == {"tomato", "Cotton"}

    # Delete farm cascades to normalized `crops`
    del_res = client.delete(f"/api/farms/{farm_id}", headers=headers_a)
    assert del_res.status_code == 200
    assert del_res.json() == {"success": True}
    assert client.get("/api/farms", headers=headers_a).json()["farms"] == []
    assert client.delete(f"/api/farms/{farm_id}", headers=headers_a).status_code == 404

    session = SessionLocal()
    try:
        assert session.query(CropRecord).filter(CropRecord.farm_id == int(farm_id)).count() == 0
    finally:
        session.close()


def test_farm_database_outage_returns_safe_503(monkeypatch):
    client = TestClient(app)
    dummy_user = UserProfileResponse(
        id="1",
        full_name="Test Farmer",
        email="outage@example.com",
        created_at="2026-01-01T00:00:00+00:00",
        updated_at="2026-01-01T00:00:00+00:00",
    )

    def _fail_db():
        raise MySQLDatabaseError(
            status_code=503,
            error_code="DATABASE_CONNECTION_ERROR",
            message="mysql+pymysql://secretuser:TopSecretPass99!@localhost/krishimitra failed",
        )

    app.dependency_overrides[auth_routes.get_current_user] = lambda: dummy_user
    app.dependency_overrides[farmer_routes._get_farmer_db] = _fail_db
    try:
        # Also verify the real _get_farmer_db translates MySQLDatabaseError without leaking secrets
        def _fake_get_db():
            raise MySQLDatabaseError(
                status_code=503,
                error_code="DATABASE_CONNECTION_ERROR",
                message="mysql+pymysql://secretuser:TopSecretPass99!@localhost/krishimitra",
            )
            yield  # pragma: no cover

        monkeypatch.setattr(farmer_routes, "get_db", _fake_get_db)
        app.dependency_overrides.pop(farmer_routes._get_farmer_db, None)

        res = client.get("/api/farms")
        assert res.status_code == 503
        assert "TopSecretPass99!" not in res.text
        assert "secretuser" not in res.text
        assert res.json()["detail"]["error"] == "database_unavailable"

        # Service layer outage safety check
        import app.services.farmer_data_service as fds_mod

        def _fail_session():
            raise MySQLDatabaseError(
                status_code=503,
                error_code="DATABASE_CONNECTION_ERROR",
                message="TopSecretPass99!",
            )

        monkeypatch.setattr(fds_mod, "SessionLocal", _fail_session)
        with pytest.raises(FarmerDataError) as exc_info:
            farmer_data_service.create_farm(
                "1",
                FarmCreateRequest(name="Outage Farm", location="Guntur", size_acres=1.0, crops=[]),
            )
        assert exc_info.value.status_code == 503
        assert "TopSecretPass99!" not in exc_info.value.message
    finally:
        app.dependency_overrides.clear()


def test_farm_migration_script_is_idempotent_and_skips_legacy_users(isolated_sqlite_and_mysql, tmp_path):
    _, track_email = isolated_sqlite_and_mysql
    client = TestClient(app)
    tag = uuid.uuid4().hex[:8]
    email = track_email(f"migrate.{tag}@example.com")
    auth = _signup(client, email, "Migrate Farmer", "")
    mysql_uid = int(auth["user"]["id"])

    sample_sqlite = tmp_path / "migration_source.db"
    init_db(sample_sqlite)
    now_iso = "2026-12-27T05:00:00+00:00"
    conn = sqlite3.connect(str(sample_sqlite))
    conn.executemany(
        """
        INSERT INTO users (
            id, full_name, email, password_hash, phone_number,
            preferred_language, farm_location, state, district, created_at, updated_at
        ) VALUES (?, ?, ?, ?, '', 'en', 'Guntur', '', 'Guntur', ?, ?)
        """,
        [
            (str(mysql_uid), "Migrate Farmer", f"mig.{tag}@shadow.local", "!mysql-managed!", now_iso, now_iso),
            ("usr_legacy_only", "Legacy User", f"leg.{tag}@example.com", "scrypt$old", now_iso, now_iso),
        ],
    )
    conn.executemany(
        """
        INSERT INTO farms (
            id, user_id, name, location, size_acres, soil_type,
            irrigation_type, crops_json, notes, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                "farm_mig_001",
                str(mysql_uid),
                "Legacy Synced Farm",
                "Guntur",
                2.5,
                "Black Cotton (Vertisol)",
                "Canal Irrigation",
                json.dumps(["Cotton", "cotton", "Chilli"]),
                "Migrated test farm.",
                now_iso,
                now_iso,
            ),
            (
                "farm_legacy_002",
                "usr_legacy_only",
                "Untouched Legacy Farm",
                "Vijayawada",
                4.0,
                "Loam",
                "Drip",
                json.dumps(["Rice"]),
                "Should never migrate.",
                now_iso,
                now_iso,
            ),
        ],
    )
    conn.commit()
    conn.close()

    # First run: migrates only the eligible farm + deduped crops
    run1 = migrate_eligible_sqlite_farms(sqlite_path=sample_sqlite, only_user_ids={mysql_uid})
    assert len(run1["migrated"]) == 1
    assert run1["migrated"][0]["sqlite_farm_id"] == "farm_mig_001"
    assert run1["migrated"][0]["crops_count"] == 2
    assert len(run1["skipped_legacy_user"]) == 1
    assert run1["skipped_legacy_user"][0]["sqlite_farm_id"] == "farm_legacy_002"

    # Second run: completely idempotent
    run2 = migrate_eligible_sqlite_farms(sqlite_path=sample_sqlite, only_user_ids={mysql_uid})
    assert run2["migrated"] == []
    assert len(run2["skipped_existing"]) == 1
    assert run2["skipped_existing"][0]["sqlite_farm_id"] == "farm_mig_001"
    assert len(run2["skipped_legacy_user"]) == 1

    # Confirm MySQL has exactly 1 farm and 2 crops for this user
    session = SessionLocal()
    try:
        farms = session.query(FarmRecord).filter(FarmRecord.user_id == mysql_uid).all()
        assert len(farms) == 1
        crops = session.query(CropRecord).filter(CropRecord.farm_id == farms[0].farm_id).all()
        assert {c.crop_name for c in crops} == {"Cotton", "Chilli"}
    finally:
        session.close()

    # Confirm SQLite source DB remained completely untouched
    conn = sqlite3.connect(str(sample_sqlite))
    assert conn.execute("SELECT COUNT(*) FROM farms").fetchone()[0] == 2
    conn.close()


def test_farm_timestamps_match_mysql_utc(isolated_sqlite_and_mysql):
    from datetime import datetime, timezone

    _, track_email = isolated_sqlite_and_mysql
    client = TestClient(app)
    tag = uuid.uuid4().hex[:8]
    email = track_email(f"farmtz.{tag}@example.com")
    auth = _signup(client, email, "UTC Farm Farmer", "")
    headers = {"Authorization": f"Bearer {auth['access_token']}"}

    create_res = client.post(
        "/api/farms",
        headers=headers,
        json={
            "name": "UTC Check Farm",
            "location": "Guntur",
            "size_acres": 1.25,
            "soil_type": "Loam",
            "irrigation_type": "Drip",
            "crops": ["Tomato"],
            "notes": "",
        },
    )
    assert create_res.status_code == 201, create_res.text
    created = create_res.json()
    farm_id = int(created["id"])

    session = SessionLocal()
    try:
        row = session.execute(
            text(
                "SELECT UNIX_TIMESTAMP(created_at) AS c_ep, "
                "UNIX_TIMESTAMP(updated_at) AS u_ep, "
                "UNIX_TIMESTAMP(UTC_TIMESTAMP()) AS utc_ep "
                "FROM farms WHERE farm_id = :fid"
            ),
            {"fid": farm_id},
        ).mappings().first()
        assert row is not None
        c_ep = int(row["c_ep"])
        u_ep = int(row["u_ep"])
        # Confirm MySQL UNIX_TIMESTAMP matches returned +00:00 UTC ISO string exactly
        assert created["created_at"].endswith("+00:00")
        assert created["updated_at"].endswith("+00:00")
        assert int(datetime.fromisoformat(created["created_at"]).timestamp()) == c_ep
        assert int(datetime.fromisoformat(created["updated_at"]).timestamp()) == u_ep
        assert abs(datetime.fromisoformat(created["created_at"]).timestamp() - datetime.now(timezone.utc).timestamp()) < 15

        # Verify list_farms matches exact UTC epoch
        listed = client.get("/api/farms", headers=headers).json()["farms"]
        assert len(listed) == 1
        assert listed[0]["created_at"].endswith("+00:00")
        assert listed[0]["updated_at"].endswith("+00:00")
        assert int(datetime.fromisoformat(listed[0]["created_at"]).timestamp()) == c_ep
        assert int(datetime.fromisoformat(listed[0]["updated_at"]).timestamp()) == u_ep

        # Verify update_farm matches exact UTC epoch
        upd_res = client.put(
            f"/api/farms/{farm_id}",
            headers=headers,
            json={"notes": "Updated note for UTC test"},
        )
        assert upd_res.status_code == 200, upd_res.text
        updated = upd_res.json()
        session.expire_all()
        row2 = session.execute(
            text(
                "SELECT UNIX_TIMESTAMP(created_at) AS c_ep, UNIX_TIMESTAMP(updated_at) AS u_ep "
                "FROM farms WHERE farm_id = :fid"
            ),
            {"fid": farm_id},
        ).mappings().first()
        assert updated["created_at"].endswith("+00:00")
        assert updated["updated_at"].endswith("+00:00")
        assert int(datetime.fromisoformat(updated["created_at"]).timestamp()) == int(row2["c_ep"])
        assert int(datetime.fromisoformat(updated["updated_at"]).timestamp()) == int(row2["u_ep"])
    finally:
        session.close()
