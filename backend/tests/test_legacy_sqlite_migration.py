import json
import sqlite3
import uuid

import pytest
from sqlalchemy import func, text

from app.db.database import init_db
from app.db.models import CropRecord, DiagnosisRecord, FarmRecord, UserRecord
from app.db.mysql import MySQLDatabaseError, SessionLocal, get_engine, reset_mysql_engine
from app.services.auth_service import hash_password, verify_password
from scripts.migrate_legacy_sqlite_to_mysql import migrate_legacy_sqlite_to_mysql


@pytest.fixture
def mysql_ready():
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

    def track(email: str) -> str:
        tracked_emails.append(email.strip().lower())
        return email

    yield track

    if tracked_emails:
        session = SessionLocal()
        try:
            session.query(UserRecord).filter(UserRecord.email.in_(tracked_emails)).delete(
                synchronize_session=False
            )
            session.commit()
        finally:
            session.close()


def test_unified_legacy_migration_dry_run_apply_fk_unicode_and_idempotency(
    mysql_ready, tmp_path
):
    track_email = mysql_ready
    tag = uuid.uuid4().hex[:8]
    legacy_email = track_email(f"legmig.{tag}@example.com")
    legacy_phone = f"+9191{int(tag, 16) % 100000000:08d}"
    existing_email = track_email(f"existing.{tag}@example.com")
    pw_plain = "LegacyStrongPassword123!"
    pw_hash = hash_password(pw_plain)
    created_utc = "2026-12-27T04:38:38+00:00"

    # Seed an existing MySQL user to verify non-overwriting & duplicate safety
    session = SessionLocal()
    try:
        existing_user = UserRecord(
            full_name="Existing MySQL User",
            email=existing_email,
            phone=None,
            password_hash=hash_password("KeepMeUntouched123!"),
            preferred_language="Hindi",
            role="farmer",
            is_active=True,
        )
        session.add(existing_user)
        session.commit()
        session.refresh(existing_user)
        existing_uid = int(existing_user.user_id)
    finally:
        session.close()

    # Build isolated temp SQLite database with legacy user, shadow user, farm+crops, Unicode diagnosis, revoked_token
    sqlite_path = tmp_path / "legacy_source.db"
    uploads_dir = tmp_path / "uploads"
    init_db(sqlite_path)
    img_file = uploads_dir / "usr_legacy_001" / "diag_legacy_001.jpg"
    img_file.parent.mkdir(parents=True, exist_ok=True)
    img_file.write_bytes(b"fake-jpeg-bytes")

    report = {
        "status": "detected",
        "identified_crop": "Tomato",
        "crop_identification_source": "farmer_confirmed",
        "bioclip_verified": False,
        "crop_support_tier": "supported",
        "plant_identification": {
            "status": "low_confidence",
            "predicted_plant": {
                "plant_name": "Tomato",
                "scientific_name": "Solanum lycopersicum",
                "confidence": 0.54,
            },
        },
        "predicted_disease": {
            "disease_name": "Early Blight",
            "confidence": 0.92,
            "is_healthy": False,
        },
        "agricultural_guidance": {
            "language": "te",
            "summary": "టొమాటో ప్రారంభ ఎండు తెగులు సూచనలు.",
            "structured_sections": {"crop_name": "Tomato", "possible_disease": "Early Blight"},
            "sources": [{"document_title": "NIPHM Tomato", "page_number": 12}],
        },
    }

    conn = sqlite3.connect(str(sqlite_path))
    conn.executemany(
        """
        INSERT INTO users (
            id, full_name, email, password_hash, phone_number,
            preferred_language, farm_location, state, district, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                "usr_legacy_001",
                "Legacy Farmer",
                legacy_email,
                pw_hash,
                legacy_phone,
                "te",
                "Guntur",
                "Andhra Pradesh",
                "Guntur",
                created_utc,
                created_utc,
            ),
            (
                str(existing_uid),
                "Should Not Overwrite",
                existing_email,
                "!mysql-managed!",
                "",
                "en",
                "Guntur",
                "",
                "Guntur",
                created_utc,
                created_utc,
            ),
        ],
    )
    conn.execute(
        """
        INSERT INTO farms (
            id, user_id, name, location, size_acres, soil_type,
            irrigation_type, crops_json, notes, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "farm_legacy_001",
            "usr_legacy_001",
            "Legacy Plot",
            "Guntur",
            3.25,
            "Black Cotton (Vertisol)",
            "Drip",
            json.dumps(["Tomato", "tomato", "Chilli"]),
            "Original legacy farm.",
            created_utc,
            created_utc,
        ),
    )
    conn.execute(
        """
        INSERT INTO diagnosis_history (
            id, user_id, farm_id, filename, image_rel_path, plant_name,
            crop_identification_source, bioclip_verified, plant_status,
            plant_confidence, disease_name, disease_status, disease_confidence,
            is_healthy, crop_support_tier, language, weather_json,
            structured_sections_json, sources_json, summary, report_json, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "diag_legacy_001",
            "usr_legacy_001",
            "farm_legacy_001",
            "legacy_tomato.jpg",
            "usr_legacy_001/diag_legacy_001.jpg",
            "Tomato",
            "farmer_confirmed",
            0,
            "low_confidence",
            0.54,
            "Early Blight",
            "detected",
            0.92,
            0,
            "supported",
            "te",
            None,
            json.dumps(report["agricultural_guidance"]["structured_sections"]),
            json.dumps(report["agricultural_guidance"]["sources"]),
            "టొమాటో ప్రారంభ ఎండు తెగులు సూచనలు.",
            json.dumps(report),
            created_utc,
        ),
    )
    conn.execute(
        "INSERT INTO revoked_tokens (jti, expires_at, revoked_at) VALUES (?, ?, ?)",
        (f"jti_{tag}", "2026-12-28T00:00:00+00:00", created_utc),
    )
    conn.commit()
    conn.close()

    # 1. Dry-run previews everything with zero MySQL writes
    dry = migrate_legacy_sqlite_to_mysql(
        sqlite_path=sqlite_path,
        uploads_dir=uploads_dir,
        dry_run=True,
    )
    assert dry["dry_run"] is True
    assert len(dry["users"]["migrated"]) == 1
    assert len(dry["users"]["skipped_shadow"]) == 1
    assert len(dry["farms"]["migrated"]) == 1
    assert len(dry["crops"]["migrated"]) == 2
    assert len(dry["diagnoses"]["migrated"]) == 1
    assert dry["diagnoses"]["migrated"][0]["image_file_exists"] is True
    assert dry["incompatible_sqlite_only_tables"]["revoked_tokens"]["count"] == 1

    session = SessionLocal()
    try:
        assert session.query(UserRecord).filter(UserRecord.email == legacy_email).count() == 0
    finally:
        session.close()

    # 2. Apply migration
    run1 = migrate_legacy_sqlite_to_mysql(
        sqlite_path=sqlite_path,
        uploads_dir=uploads_dir,
        dry_run=False,
    )
    assert len(run1["users"]["migrated"]) == 1
    assert len(run1["farms"]["migrated"]) == 1
    assert len(run1["crops"]["migrated"]) == 2
    assert len(run1["diagnoses"]["migrated"]) == 1

    # Verify migrated data, FK integrity, password hash, Unicode, report_json, UTC timestamp
    session = SessionLocal()
    try:
        mig_user = session.query(UserRecord).filter(UserRecord.email == legacy_email).first()
        assert mig_user is not None
        assert verify_password(pw_plain, mig_user.password_hash)
        assert mig_user.preferred_language == "Telugu"

        # Existing MySQL user was NOT overwritten
        untouched = session.query(UserRecord).filter(UserRecord.user_id == existing_uid).first()
        assert untouched is not None
        assert untouched.full_name == "Existing MySQL User"
        assert untouched.preferred_language == "Hindi"

        mig_farm = session.query(FarmRecord).filter(FarmRecord.user_id == mig_user.user_id).first()
        assert mig_farm is not None
        assert mig_farm.farm_name == "Legacy Plot"

        mig_crops = session.query(CropRecord).filter(CropRecord.farm_id == mig_farm.farm_id).all()
        assert {c.crop_name for c in mig_crops} == {"Tomato", "Chilli"}
        tomato_crop = next(c for c in mig_crops if c.crop_name == "Tomato")

        diag_row = (
            session.query(
                DiagnosisRecord,
                func.unix_timestamp(DiagnosisRecord.created_at),
            )
            .filter(DiagnosisRecord.user_id == mig_user.user_id)
            .first()
        )
        assert diag_row is not None
        mig_diag, epoch = diag_row
        assert mig_diag.farm_id == mig_farm.farm_id
        assert mig_diag.crop_id == tomato_crop.crop_id
        assert mig_diag.language == "te"
        assert "టొమాటో" in (mig_diag.summary or "")
        assert mig_diag.report_json == report
        assert mig_diag.image_url == "usr_legacy_001/diag_legacy_001.jpg"
        assert int(epoch) == 1798346318  # 2026-12-27T04:38:38+00:00
    finally:
        session.close()

    # 3. Rerun is completely idempotent (zero duplicates)
    run2 = migrate_legacy_sqlite_to_mysql(
        sqlite_path=sqlite_path,
        uploads_dir=uploads_dir,
        dry_run=False,
    )
    assert run2["users"]["migrated"] == []
    assert len(run2["users"]["skipped_existing"]) == 1
    assert run2["farms"]["migrated"] == []
    assert len(run2["farms"]["skipped_existing"]) == 1
    assert run2["crops"]["migrated"] == []
    assert len(run2["crops"]["skipped_existing"]) == 2
    assert run2["diagnoses"]["migrated"] == []
    assert len(run2["diagnoses"]["skipped_existing"]) == 1

    # 4. SQLite DB and image file remain completely intact
    assert img_file.is_file()
    conn = sqlite3.connect(str(sqlite_path))
    assert conn.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 2
    assert conn.execute("SELECT COUNT(*) FROM farms").fetchone()[0] == 1
    assert conn.execute("SELECT COUNT(*) FROM diagnosis_history").fetchone()[0] == 1
    assert conn.execute("SELECT COUNT(*) FROM revoked_tokens").fetchone()[0] == 1
    conn.close()
