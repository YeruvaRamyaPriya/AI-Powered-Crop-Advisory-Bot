import base64
from datetime import datetime, timezone
from decimal import Decimal
import io
import json
import sqlite3
import uuid

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
import pytest
from sqlalchemy import text

from app.db.database import init_db
from app.db.models import CropRecord, DiagnosisRecord, FarmRecord, UserRecord
from app.db.mysql import MySQLDatabaseError, SessionLocal, get_engine, reset_mysql_engine
from app.main import app
from app.routes import auth_routes, farmer_routes
from app.schemas.auth_schema import DiagnosisHistorySaveRequest, UserProfileResponse
from app.services.farmer_data_service import FarmerDataError, farmer_data_service
from scripts.migrate_diagnoses_sqlite_to_mysql import migrate_eligible_sqlite_diagnoses


def _make_jpeg_data_url(color=(45, 145, 55)) -> str:
    img = Image.new("RGB", (200, 200), color)
    draw = ImageDraw.Draw(img)
    draw.line([(10, 10), (190, 190)], fill=(25, 80, 30), width=4)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


@pytest.fixture
def isolated_sqlite_and_mysql(tmp_path, monkeypatch):
    db_path = tmp_path / "test_diag_sqlite.db"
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

    yield db_path, uploads_dir, track_email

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
        "password": "StrongDiagPassword123!",
        "preferred_language": "en",
    }
    if farm_location:
        payload["farm_location"] = farm_location
    res = client.post("/api/auth/signup", json=payload)
    assert res.status_code == 201, res.text
    return res.json()


def _sample_full_report(
    *,
    crop: str = "Tomato",
    scientific_name: str = "Solanum lycopersicum",
    status: str = "detected",
    disease_name: str = "Early Blight",
    is_healthy: bool = False,
    language: str = "te",
    tier: str = "supported",
    summary: str = "టొమాటో ఆకులలో ప్రారంభ ఎండు తెగులు లక్షణాలు.",
) -> dict:
    return {
        "success": True,
        "status": status,
        "identified_crop": crop,
        "crop_identification_source": "farmer_confirmed",
        "bioclip_verified": False,
        "crop_support_tier": tier,
        "is_out_of_distribution": False,
        "plant_identification": {
            "status": "low_confidence",
            "ready_for_disease_detection": False,
            "predicted_plant": {
                "plant_name": crop,
                "scientific_name": scientific_name,
                "confidence": 0.53712,
            },
        },
        "predicted_disease": {
            "class_key": f"{crop}___Early_blight",
            "crop": crop,
            "disease_name": disease_name,
            "confidence": 0.92918,
            "is_healthy": is_healthy,
            "category_type": "disease",
        },
        "model_info": {
            "model_version": "multicrop_v1_phase5_calibrated",
            "architecture": "efficientnet_b0",
        },
        "weather": {
            "available": True,
            "status": "available",
            "temperature_c": 27.4,
            "relative_humidity_pct": 68,
            "location_name": "Guntur",
        },
        "agricultural_guidance": {
            "language": language,
            "summary": summary,
            "nonchemical_priority_notice": "Prioritize non-chemical sanitation first.",
            "structured_sections": {
                "crop_name": crop,
                "observed_symptoms": "Concentric brown rings on lower leaves.",
                "possible_disease": disease_name,
                "contributing_factors": "Warm humid weather.",
                "weather_observations": "27.4C, 68% RH",
                "preventive_measures": "Remove infected lower leaves.",
                "recommended_next_steps": "Monitor spread over 48 hours.",
                "expert_consultation": "Consult local KVK officer if spreading.",
            },
            "sources": [
                {
                    "document_title": "AESA based IPM - Tomato (Package No. 18)",
                    "page_number": 63,
                }
            ],
        },
    }


def test_unauthenticated_history_requests_return_401():
    client = TestClient(app)
    assert client.get("/api/history").status_code == 401
    assert client.post("/api/history", json={"filename": "leaf.jpg", "report": {}}).status_code == 401
    assert client.get("/api/history/1").status_code == 401
    assert client.delete("/api/history/1").status_code == 401
    assert client.get("/api/history/1/image").status_code == 401


def test_diagnosis_crud_json_utc_image_farm_crop_and_isolation(isolated_sqlite_and_mysql):
    sqlite_path, uploads_dir, track_email = isolated_sqlite_and_mysql
    client = TestClient(app)
    tag = uuid.uuid4().hex[:8]

    email_a = track_email(f"diana.{tag}@example.com")
    email_b = track_email(f"other.{tag}@example.com")
    auth_a = _signup(client, email_a, "Diana Farmer", "")
    auth_b = _signup(client, email_b, "Other Farmer", "")
    headers_a = {"Authorization": f"Bearer {auth_a['access_token']}"}
    headers_b = {"Authorization": f"Bearer {auth_b['access_token']}"}
    uid_a = auth_a["user"]["id"]

    # Create farm for User A containing "Tomato" crop
    farm_res = client.post(
        "/api/farms",
        headers=headers_a,
        json={
            "name": "Guntur Tomato Field",
            "location": "Guntur, Andhra Pradesh",
            "size_acres": 3.5,
            "soil_type": "Alluvial Loam",
            "irrigation_type": "Drip",
            "crops": ["Tomato", "Chilli"],
            "notes": "",
        },
    )
    assert farm_res.status_code == 201
    farm_id_a = farm_res.json()["id"]

    # Create farm for User B to test cross-user farm_id rejection
    farm_b_res = client.post(
        "/api/farms",
        headers=headers_b,
        json={
            "name": "User B Farm",
            "location": "Vijayawada",
            "size_acres": 1.5,
            "crops": ["Rice"],
        },
    )
    assert farm_b_res.status_code == 201
    farm_id_b = farm_b_res.json()["id"]

    # 1. Invalid, nonexistent, and cross-user farm_id must return 404 and leave no orphan images
    for bad_farm in ("farm_legacy123", "999999999", farm_id_b):
        bad_save = client.post(
            "/api/history",
            headers=headers_a,
            json={
                "farm_id": bad_farm,
                "filename": "orphan.jpg",
                "image_data_base64": _make_jpeg_data_url(),
                "report": _sample_full_report(),
            },
        )
        assert bad_save.status_code == 404, bad_save.text
    assert list(uploads_dir.rglob("*.jpg")) == []

    # 2. Save full diagnosis record linked to User A's farm (auto-links Tomato crop_id)
    full_report = _sample_full_report()
    before_utc = datetime.now(timezone.utc)
    save_res = client.post(
        "/api/history",
        headers=headers_a,
        json={
            "farm_id": farm_id_a,
            "filename": "tomato_blight.jpg",
            "image_data_base64": _make_jpeg_data_url(),
            "report": full_report,
        },
    )
    after_utc = datetime.now(timezone.utc)
    assert save_res.status_code == 201, save_res.text
    saved = save_res.json()
    rec_id = saved["id"]

    assert isinstance(rec_id, str) and rec_id.isdigit()
    assert saved["user_id"] == uid_a
    assert saved["farm_id"] == farm_id_a
    assert saved["filename"] == "tomato_blight.jpg"
    assert saved["has_image"] is True
    assert saved["image_url"] == f"/api/history/{rec_id}/image"
    assert saved["plant_name"] == "Tomato"
    assert saved["crop_identification_source"] == "farmer_confirmed"
    assert saved["bioclip_verified"] is False
    assert saved["plant_status"] == "low_confidence"
    assert saved["plant_confidence"] == pytest.approx(0.53712)
    assert saved["disease_name"] == "Early Blight"
    assert saved["disease_status"] == "detected"
    assert saved["disease_confidence"] == pytest.approx(0.92918)
    assert saved["is_healthy"] is False
    assert saved["crop_support_tier"] == "supported"
    assert saved["language"] == "te"
    assert "టొమాటో" in saved["summary"]
    assert saved["weather"]["temperature_c"] == 27.4
    assert len(saved["structured_sections"]) == 8
    assert saved["sources"][0]["page_number"] == 63
    assert saved["report"] == full_report

    # Verify UTC timestamp (no +05:30 IST shift)
    assert saved["created_at"].endswith("+00:00")
    parsed_ts = datetime.fromisoformat(saved["created_at"])
    assert (before_utc.timestamp() - 5) <= parsed_ts.timestamp() <= (after_utc.timestamp() + 5)

    # Verify MySQL columns directly (28-column schema + crop_id FK + Decimal(7,5) + JSON)
    session = SessionLocal()
    try:
        db_row = (
            session.query(DiagnosisRecord)
            .filter(DiagnosisRecord.diagnosis_id == int(rec_id))
            .first()
        )
        assert db_row is not None
        assert db_row.farm_id == int(farm_id_a)
        assert db_row.crop_id is not None
        crop_row = session.query(CropRecord).filter(CropRecord.crop_id == db_row.crop_id).first()
        assert crop_row is not None and crop_row.crop_name == "Tomato"
        assert db_row.scientific_name == "Solanum lycopersicum"
        assert db_row.plant_confidence == Decimal("0.53712")
        assert db_row.disease_confidence == Decimal("0.92918")
        assert db_row.model_name == "multicrop_v1_phase5_calibrated"
        assert db_row.severity is None
        assert bool(db_row.expert_consultation_required) is False
        assert db_row.diagnosis_status == "completed"
        assert db_row.image_url and not db_row.image_url.startswith("/api/")
        saved_disk_path = (uploads_dir / db_row.image_url).resolve()
        assert saved_disk_path.is_file()
    finally:
        session.close()

    # Verify SQLite diagnosis_history received ZERO rows
    conn = sqlite3.connect(str(sqlite_path))
    assert conn.execute("SELECT COUNT(*) FROM diagnosis_history").fetchone()[0] == 0
    conn.close()

    # 3. Save a second record with farm_id=None and review_required status
    review_res = client.post(
        "/api/history",
        headers=headers_a,
        json={
            "farm_id": None,
            "filename": "uncertain_leaf.jpg",
            "report": _sample_full_report(
                crop="Cauliflower",
                scientific_name="Brassica oleracea",
                status="unsupported_crop",
                disease_name="",
                is_healthy=False,
                language="hi",
                tier="unsupported",
                summary="असमर्थित फसल सलाह।",
            ),
        },
    )
    assert review_res.status_code == 201, review_res.text
    rec_id_2 = review_res.json()["id"]
    assert review_res.json()["farm_id"] is None
    assert review_res.json()["has_image"] is False
    assert review_res.json()["image_url"] is None
    assert review_res.json()["language"] == "hi"

    session = SessionLocal()
    try:
        r2 = session.query(DiagnosisRecord).filter(DiagnosisRecord.diagnosis_id == int(rec_id_2)).first()
        assert r2 is not None
        assert r2.farm_id is None
        assert r2.crop_id is None
        assert bool(r2.expert_consultation_required) is True
        assert r2.diagnosis_status == "review_required"
    finally:
        session.close()

    # 4. List & detail ordering + image access + cross-user protection + invalid IDs
    list_a = client.get("/api/history?limit=10", headers=headers_a)
    assert list_a.status_code == 200
    assert list_a.json()["total"] == 2
    assert [it["id"] for it in list_a.json()["items"]] == [rec_id_2, rec_id]

    detail_a = client.get(f"/api/history/{rec_id}", headers=headers_a)
    assert detail_a.status_code == 200
    assert detail_a.json()["report"] == full_report

    img_a = client.get(f"/api/history/{rec_id}/image", headers=headers_a)
    assert img_a.status_code == 200
    assert img_a.headers["content-type"].startswith("image/jpeg")

    assert client.get("/api/history", headers=headers_b).json()["items"] == []
    assert client.get(f"/api/history/{rec_id}", headers=headers_b).status_code == 404
    assert client.get(f"/api/history/{rec_id}/image", headers=headers_b).status_code == 404
    assert client.delete(f"/api/history/{rec_id}", headers=headers_b).status_code == 404

    for bad_id in ("diag_legacy123", "0", "-5", "abc", "999999999"):
        assert client.get(f"/api/history/{bad_id}", headers=headers_a).status_code == 404
        assert client.delete(f"/api/history/{bad_id}", headers=headers_a).status_code == 404
        assert client.get(f"/api/history/{bad_id}/image", headers=headers_a).status_code == 404

    # 5. Deleting farm keeps diagnosis record alive with farm_id/crop_id set to NULL
    assert client.delete(f"/api/farms/{farm_id_a}", headers=headers_a).status_code == 200
    after_farm_del = client.get(f"/api/history/{rec_id}", headers=headers_a).json()
    assert after_farm_del["farm_id"] is None

    # 6. Deleting diagnosis removes DB row and cleans up its image file on disk
    del_res = client.delete(f"/api/history/{rec_id}", headers=headers_a)
    assert del_res.status_code == 200
    assert del_res.json() == {"success": True}
    assert not saved_disk_path.exists()
    assert client.get(f"/api/history/{rec_id}", headers=headers_a).status_code == 404
    assert client.get(f"/api/history/{rec_id}/image", headers=headers_a).status_code == 404
    assert client.delete(f"/api/history/{rec_id}", headers=headers_a).status_code == 404


def test_history_database_outage_returns_safe_503(monkeypatch):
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

        monkeypatch.setattr(farmer_routes, "get_db", _fake_get_db)
        res = client.get("/api/history")
        assert res.status_code == 503
        assert "TopSecretPass99!" not in res.text
        assert "secretuser" not in res.text
        assert res.json()["detail"]["error"] == "database_unavailable"

        import app.services.farmer_data_service as fds_mod

        def _fail_session():
            raise MySQLDatabaseError(
                status_code=503,
                error_code="DATABASE_CONNECTION_ERROR",
                message="TopSecretPass99!",
            )

        monkeypatch.setattr(fds_mod, "SessionLocal", _fail_session)
        with pytest.raises(FarmerDataError) as exc_info:
            farmer_data_service.save_history_record(
                user_id="1",
                req=DiagnosisHistorySaveRequest(filename="a.jpg", report=_sample_full_report()),
            )
        assert exc_info.value.status_code == 503
        assert "TopSecretPass99!" not in exc_info.value.message
    finally:
        app.dependency_overrides.clear()


def test_diagnosis_migration_dry_run_idempotency_and_legacy_preservation(
    isolated_sqlite_and_mysql, tmp_path
):
    _, _, track_email = isolated_sqlite_and_mysql
    client = TestClient(app)
    tag = uuid.uuid4().hex[:8]
    email = track_email(f"diagmig.{tag}@example.com")
    auth = _signup(client, email, "Diag Mig Farmer", "")
    mysql_uid = int(auth["user"]["id"])
    headers = {"Authorization": f"Bearer {auth['access_token']}"}

    farm_res = client.post(
        "/api/farms",
        headers=headers,
        json={"name": "Mig Farm", "location": "Guntur", "size_acres": 2.0, "crops": ["Tomato"]},
    )
    assert farm_res.status_code == 201
    mysql_farm_id = int(farm_res.json()["id"])

    sample_sqlite = tmp_path / "diag_migration_src.db"
    init_db(sample_sqlite)
    created_utc = "2026-12-27T04:38:38+00:00"
    report = _sample_full_report()
    conn = sqlite3.connect(str(sample_sqlite))
    conn.executemany(
        """
        INSERT INTO users (
            id, full_name, email, password_hash, phone_number,
            preferred_language, farm_location, state, district, created_at, updated_at
        ) VALUES (?, ?, ?, ?, '', 'en', 'Guntur', '', 'Guntur', ?, ?)
        """,
        [
            (str(mysql_uid), "Diag Mig Farmer", f"dm.{tag}@shadow.local", "!mysql-managed!", created_utc, created_utc),
            ("usr_legacy_only", "Legacy User", f"dl.{tag}@example.com", "scrypt$old", created_utc, created_utc),
        ],
    )
    conn.executemany(
        """
        INSERT INTO diagnosis_history (
            id, user_id, farm_id, filename, image_rel_path, plant_name,
            crop_identification_source, bioclip_verified, plant_status,
            plant_confidence, disease_name, disease_status, disease_confidence,
            is_healthy, crop_support_tier, language, weather_json,
            structured_sections_json, sources_json, summary, report_json, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                "diag_elig_001",
                str(mysql_uid),
                str(mysql_farm_id),
                "elig_tomato.jpg",
                f"{mysql_uid}/diag_elig_001.jpg",
                "Tomato",
                "farmer_confirmed",
                0,
                "low_confidence",
                0.5371,
                "Early Blight",
                "detected",
                0.9292,
                0,
                "supported",
                "te",
                json.dumps(report["weather"]),
                json.dumps(report["agricultural_guidance"]["structured_sections"]),
                json.dumps(report["agricultural_guidance"]["sources"]),
                "Summary text",
                json.dumps(report),
                created_utc,
            ),
            (
                "diag_legacy_002",
                "usr_legacy_only",
                "farm_legacy_001",
                "legacy_leaf.jpg",
                "usr_legacy_only/diag_legacy_002.jpg",
                "Cauliflower",
                "farmer_confirmed",
                0,
                "low_confidence",
                0.4113,
                None,
                "unsupported_crop",
                None,
                None,
                "unsupported",
                "en",
                None,
                None,
                "[]",
                "Legacy summary",
                json.dumps(report),
                created_utc,
            ),
        ],
    )
    conn.commit()
    conn.close()

    # 1. Dry-run previews eligible record without writing to MySQL
    dry = migrate_eligible_sqlite_diagnoses(
        sqlite_path=sample_sqlite,
        only_user_ids={mysql_uid},
        dry_run=True,
    )
    assert dry["dry_run"] is True
    assert len(dry["would_migrate"]) == 1
    assert dry["would_migrate"][0]["sqlite_diagnosis_id"] == "diag_elig_001"
    assert dry["would_migrate"][0]["farm_id"] == mysql_farm_id
    assert dry["would_migrate"][0]["crop_id"] is not None
    assert len(dry["skipped_legacy_user"]) == 1
    assert dry["skipped_legacy_user"][0]["sqlite_diagnosis_id"] == "diag_legacy_002"

    session = SessionLocal()
    try:
        assert session.query(DiagnosisRecord).filter(DiagnosisRecord.user_id == mysql_uid).count() == 0
    finally:
        session.close()

    # 2. Live migration inserts only eligible record
    run1 = migrate_eligible_sqlite_diagnoses(
        sqlite_path=sample_sqlite,
        only_user_ids={mysql_uid},
        dry_run=False,
    )
    assert len(run1["migrated"]) == 1
    assert len(run1["skipped_legacy_user"]) == 1

    # 3. Second run is completely idempotent
    run2 = migrate_eligible_sqlite_diagnoses(
        sqlite_path=sample_sqlite,
        only_user_ids={mysql_uid},
        dry_run=False,
    )
    assert run2["migrated"] == []
    assert len(run2["skipped_existing"]) == 1
    assert len(run2["skipped_legacy_user"]) == 1

    # Verify exact UTC timestamp preservation and SQLite untouched
    items = client.get("/api/history", headers=headers).json()["items"]
    assert len(items) == 1
    assert items[0]["created_at"] == created_utc

    conn = sqlite3.connect(str(sample_sqlite))
    assert conn.execute("SELECT COUNT(*) FROM diagnosis_history").fetchone()[0] == 2
    conn.close()


def test_missing_image_file_sets_has_image_false_and_blocks_traversal(isolated_sqlite_and_mysql):
    _, uploads_dir, track_email = isolated_sqlite_and_mysql
    client = TestClient(app)
    tag = uuid.uuid4().hex[:8]
    auth = _signup(client, track_email(f"missimg.{tag}@example.com"), "Missing Image Farmer", "")
    headers = {"Authorization": f"Bearer {auth['access_token']}"}

    saved = client.post(
        "/api/history",
        headers=headers,
        json={
            "filename": "ephemeral.jpg",
            "image_data_base64": _make_jpeg_data_url(),
            "report": _sample_full_report(),
        },
    )
    assert saved.status_code == 201, saved.text
    rec_id = saved.json()["id"]
    assert saved.json()["has_image"] is True

    # Simulate ephemeral filesystem loss (file removed after redeploy, DB row preserved)
    session = SessionLocal()
    try:
        rec = session.query(DiagnosisRecord).filter(DiagnosisRecord.diagnosis_id == int(rec_id)).first()
        assert rec is not None and rec.image_url
        stored_rel = rec.image_url
        stored_file = uploads_dir / stored_rel
        assert stored_file.is_file()
        stored_file.unlink()
    finally:
        session.close()

    # History list & detail must report has_image=False, image_url=None (no dashboard 404 spam)
    listed = client.get("/api/history", headers=headers).json()["items"]
    assert len(listed) == 1
    assert listed[0]["id"] == rec_id
    assert listed[0]["has_image"] is False
    assert listed[0]["image_url"] is None

    detail = client.get(f"/api/history/{rec_id}", headers=headers)
    assert detail.status_code == 200
    assert detail.json()["has_image"] is False
    assert detail.json()["image_url"] is None

    # Direct image endpoint still returns clean 404 for genuinely missing image
    img_res = client.get(f"/api/history/{rec_id}/image", headers=headers)
    assert img_res.status_code == 404
    assert img_res.json()["detail"]["error"] == "history_image_not_found"

    # Path traversal outside uploads_root is rejected safely
    session = SessionLocal()
    try:
        rec = session.query(DiagnosisRecord).filter(DiagnosisRecord.diagnosis_id == int(rec_id)).first()
        assert rec is not None
        rec.image_url = "../outside_secret.jpg"
        session.commit()
    finally:
        session.close()

    assert client.get(f"/api/history/{rec_id}/image", headers=headers).status_code == 404
    assert client.get(f"/api/history/{rec_id}", headers=headers).json()["has_image"] is False
