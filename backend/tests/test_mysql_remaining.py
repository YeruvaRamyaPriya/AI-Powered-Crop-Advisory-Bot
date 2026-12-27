from datetime import datetime, timezone
import uuid

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import text

from app.db.database import init_db
from app.db.models import (
    ProductRecommendationRecord,
    ProductRecord,
    UserRecord,
    WeatherHistoryRecord,
)
from app.db.mysql import MySQLDatabaseError, SessionLocal, get_engine, reset_mysql_engine
from app.main import app
from app.routes import auth_routes, products_routes, weather_routes
from app.schemas.auth_schema import UserProfileResponse
from app.schemas.disease_schema import WeatherForecastDay, WeatherSnapshot


@pytest.fixture
def isolated_mysql_env(tmp_path, monkeypatch):
    db_path = tmp_path / "test_remaining_sqlite.db"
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
    tracked_product_ids: list[int] = []

    def track_email(email: str) -> str:
        tracked_emails.append(email.strip().lower())
        return email

    def track_product(product_id: str) -> str:
        tracked_product_ids.append(int(product_id))
        return product_id

    yield track_email, track_product

    session = SessionLocal()
    try:
        if tracked_emails:
            session.query(UserRecord).filter(UserRecord.email.in_(tracked_emails)).delete(
                synchronize_session=False
            )
        if tracked_product_ids:
            session.query(ProductRecord).filter(
                ProductRecord.product_id.in_(tracked_product_ids)
            ).delete(synchronize_session=False)
        session.commit()
    finally:
        session.close()


def _signup(client: TestClient, email: str, full_name: str) -> dict:
    res = client.post(
        "/api/auth/signup",
        json={
            "full_name": full_name,
            "email": email,
            "password": "StrongPassword123!",
            "preferred_language": "en",
        },
    )
    assert res.status_code == 201, res.text
    return res.json()


def test_remaining_endpoints_require_auth():
    client = TestClient(app)
    assert client.get("/api/weather/history").status_code == 401
    assert client.post("/api/weather/history", json={"farm_id": "1"}).status_code == 401
    assert client.delete("/api/weather/history/1").status_code == 401

    assert client.post("/api/products", json={"product_name": "Neem Oil"}).status_code == 401
    assert client.get("/api/recommendations").status_code == 401
    assert (
        client.post(
            "/api/recommendations",
            json={"diagnosis_id": "1", "product_id": "1"},
        ).status_code
        == 401
    )
    assert client.delete("/api/recommendations/1").status_code == 401


def test_weather_history_crud_autosave_utc_and_isolation(isolated_mysql_env, monkeypatch):
    track_email, _ = isolated_mysql_env
    client = TestClient(app)
    tag = uuid.uuid4().hex[:8]
    auth_a = _signup(client, track_email(f"wa.{tag}@example.com"), "Weather A")
    auth_b = _signup(client, track_email(f"wb.{tag}@example.com"), "Weather B")
    headers_a = {"Authorization": f"Bearer {auth_a['access_token']}"}
    headers_b = {"Authorization": f"Bearer {auth_b['access_token']}"}

    farm_a = client.post(
        "/api/farms",
        headers=headers_a,
        json={"name": "Weather Farm A", "location": "Guntur", "size_acres": 2.0, "crops": ["Tomato"]},
    ).json()
    farm_id_a = farm_a["id"]

    # Manual create + UTC check
    before_utc = datetime.now(timezone.utc)
    create_res = client.post(
        "/api/weather/history",
        headers=headers_a,
        json={
            "farm_id": farm_id_a,
            "temperature": 29.45,
            "humidity": 67.5,
            "rainfall": 12.25,
            "wind_speed": 14.2,
            "weather_condition": "Moderate rain",
            "forecast_date": "2026-12-28",
            "source": "Open-Meteo",
        },
    )
    after_utc = datetime.now(timezone.utc)
    assert create_res.status_code == 201, create_res.text
    w1 = create_res.json()
    assert w1["farm_id"] == farm_id_a
    assert w1["temperature"] == pytest.approx(29.45)
    assert w1["humidity"] == pytest.approx(67.5)
    assert w1["rainfall"] == pytest.approx(12.25)
    assert w1["wind_speed"] == pytest.approx(14.2)
    assert w1["forecast_date"] == "2026-12-28"
    assert w1["recorded_at"].endswith("+00:00")
    ts = datetime.fromisoformat(w1["recorded_at"]).timestamp()
    assert (before_utc.timestamp() - 5) <= ts <= (after_utc.timestamp() + 5)

    # Mock GET /api/weather/current with save_history=true
    async def _fake_weather(**_kwargs):
        return WeatherSnapshot(
            available=True,
            status="available",
            location_name="Guntur",
            temperature_c=26.8,
            relative_humidity_pct=71.0,
            precipitation_mm=3.5,
            wind_speed_kmh=9.0,
            weather_condition="Partly cloudy",
            source_provider="Open-Meteo",
            forecast_days=[WeatherForecastDay(date="2026-12-29", temp_max_c=30.0)],
            message="Mock weather",
        )

    monkeypatch.setattr(weather_routes.weather_service, "get_current_weather", _fake_weather)

    # Unauthenticated /api/weather/current remains backward-compatible and does not persist
    cur_unauth = client.get("/api/weather/current?location_name=Guntur")
    assert cur_unauth.status_code == 200
    assert cur_unauth.json()["temperature_c"] == 26.8

    # Authenticated with save_history=true & valid farm_id stores reading automatically
    cur_auth = client.get(
        f"/api/weather/current?location_name=Guntur&farm_id={farm_id_a}&save_history=true",
        headers=headers_a,
    )
    assert cur_auth.status_code == 200

    list_a = client.get(f"/api/weather/history?farm_id={farm_id_a}", headers=headers_a)
    assert list_a.status_code == 200
    assert list_a.json()["total"] == 2

    # Cross-user isolation & invalid IDs
    assert client.get("/api/weather/history", headers=headers_b).json()["items"] == []
    assert (
        client.post("/api/weather/history", headers=headers_b, json={"farm_id": farm_id_a}).status_code
        == 404
    )
    assert client.delete(f"/api/weather/history/{w1['id']}", headers=headers_b).status_code == 404
    assert client.delete("/api/weather/history/bad_id", headers=headers_a).status_code == 404

    # Delete single weather record
    assert client.delete(f"/api/weather/history/{w1['id']}", headers=headers_a).status_code == 200
    assert len(client.get("/api/weather/history", headers=headers_a).json()["items"]) == 1

    # Deleting parent farm cascades to remaining weather_history row
    assert client.delete(f"/api/farms/{farm_id_a}", headers=headers_a).status_code == 200
    session = SessionLocal()
    try:
        assert (
            session.query(WeatherHistoryRecord)
            .filter(WeatherHistoryRecord.farm_id == int(farm_id_a))
            .count()
            == 0
        )
    finally:
        session.close()


def test_products_and_recommendations_flow_and_isolation(isolated_mysql_env):
    track_email, track_product = isolated_mysql_env
    client = TestClient(app)
    tag = uuid.uuid4().hex[:8]
    auth_a = _signup(client, track_email(f"pa.{tag}@example.com"), "Prod A")
    auth_b = _signup(client, track_email(f"pb.{tag}@example.com"), "Prod B")
    headers_a = {"Authorization": f"Bearer {auth_a['access_token']}"}
    headers_b = {"Authorization": f"Bearer {auth_b['access_token']}"}

    # Create product (farmer role must NOT self-verify!)
    prod_res = client.post(
        "/api/products",
        headers=headers_a,
        json={
            "product_name": f"BioNeem Guard {tag}",
            "brand": "KisanBio",
            "product_category": "bio-pesticide",
            "active_ingredient": "Azadirachtin 0.15%",
            "target_crop": "Tomato",
            "target_disease": "Early Blight",
            "safety_precautions": "Wear gloves and spray in evening.",
            "is_verified": True,
        },
    )
    assert prod_res.status_code == 201, prod_res.text
    prod = prod_res.json()
    prod_id = track_product(prod["id"])
    assert prod["is_verified"] is False
    assert prod["created_at"].endswith("+00:00")

    # Public product read & search filtering
    list_res = client.get(f"/api/products?search={tag}&target_crop=Tomato&category=bio-pesticide")
    assert list_res.status_code == 200
    assert list_res.json()["total"] == 1
    assert list_res.json()["products"][0]["id"] == prod_id
    assert client.get(f"/api/products/{prod_id}").status_code == 200
    assert client.get("/api/products/bad_id").status_code == 404

    # Create diagnosis for User A
    diag_res = client.post(
        "/api/history",
        headers=headers_a,
        json={
            "filename": "tomato_rec.jpg",
            "report": {
                "status": "detected",
                "identified_crop": "Tomato",
                "predicted_disease": {"disease_name": "Early Blight", "confidence": 0.9, "is_healthy": False},
            },
        },
    )
    assert diag_res.status_code == 201
    diag_id_a = diag_res.json()["id"]

    # Create recommendation linked to unverified product MUST be rejected (422)
    unverified_rec = client.post(
        "/api/recommendations",
        headers=headers_a,
        json={"diagnosis_id": diag_id_a, "product_id": prod_id},
    )
    assert unverified_rec.status_code == 422
    assert unverified_rec.json()["detail"]["error"] == "product_not_verified"

    # Matching endpoint must NOT return unverified products
    empty_match = client.get("/api/products/matching?crop=Tomato&disease=Early%20Blight")
    assert empty_match.status_code == 200
    assert prod_id not in [p["id"] for p in empty_match.json()["products"]]

    # Expert role can create a verified catalog product
    expert_email = track_email(f"exp.{tag}@example.com")
    expert_auth = _signup(client, expert_email, "Expert Agronomist")
    session = SessionLocal()
    try:
        exp_user = session.query(UserRecord).filter(UserRecord.email == expert_email).first()
        assert exp_user is not None
        exp_user.role = "expert"
        session.commit()
    finally:
        session.close()
    expert_headers = {"Authorization": f"Bearer {expert_auth['access_token']}"}
    vprod_res = client.post(
        "/api/products",
        headers=expert_headers,
        json={
            "product_name": f"Verified Copper {tag}",
            "brand": "ICARRef",
            "product_category": "fungicide",
            "active_ingredient": "Copper Oxychloride",
            "target_crop": "Tomato",
            "target_disease": "Early Blight",
            "safety_precautions": "Follow printed label strictly.",
            "is_verified": True,
        },
    )
    assert vprod_res.status_code == 201, vprod_res.text
    vprod_id = track_product(vprod_res.json()["id"])
    assert vprod_res.json()["is_verified"] is True

    # Matching endpoint returns ONLY the verified product
    match_res = client.get("/api/products/matching?crop=Tomato&disease=Early%20Blight")
    assert match_res.status_code == 200
    matched_ids = [p["id"] for p in match_res.json()["products"]]
    assert vprod_id in matched_ids
    assert prod_id not in matched_ids

    # Create recommendation linked to User A's diagnosis & verified product
    rec_res = client.post(
        "/api/recommendations",
        headers=headers_a,
        json={
            "diagnosis_id": diag_id_a,
            "product_id": vprod_id,
            "recommendation_reason": "Verified catalog match.",
        },
    )
    assert rec_res.status_code == 201, rec_res.text
    rec = rec_res.json()
    rec_id = rec["id"]
    assert rec["diagnosis_id"] == diag_id_a
    assert rec["product_id"] == vprod_id
    assert rec["product"]["product_name"] == f"Verified Copper {tag}"
    assert rec["created_at"].endswith("+00:00")

    # Duplicate (diagnosis_id, product_id) returns 409
    dup_res = client.post(
        "/api/recommendations",
        headers=headers_a,
        json={"diagnosis_id": diag_id_a, "product_id": vprod_id},
    )
    assert dup_res.status_code == 409

    # Cross-user protection
    assert client.get("/api/recommendations", headers=headers_b).json()["recommendations"] == []
    assert (
        client.post(
            "/api/recommendations",
            headers=headers_b,
            json={"diagnosis_id": diag_id_a, "product_id": vprod_id},
        ).status_code
        == 404
    )
    assert client.delete(f"/api/recommendations/{rec_id}", headers=headers_b).status_code == 404

    # List filtered by diagnosis_id
    rec_list = client.get(f"/api/recommendations?diagnosis_id={diag_id_a}", headers=headers_a).json()
    assert rec_list["total"] == 1

    # Delete recommendation
    assert client.delete(f"/api/recommendations/{rec_id}", headers=headers_a).status_code == 200
    assert client.get("/api/recommendations", headers=headers_a).json()["total"] == 0

    # Re-add and verify deleting diagnosis cascades to product_recommendations
    rec2 = client.post(
        "/api/recommendations",
        headers=headers_a,
        json={"diagnosis_id": diag_id_a, "product_id": vprod_id},
    ).json()
    assert client.delete(f"/api/history/{diag_id_a}", headers=headers_a).status_code == 200
    session = SessionLocal()
    try:
        assert (
            session.query(ProductRecommendationRecord)
            .filter(ProductRecommendationRecord.recommendation_id == int(rec2["id"]))
            .count()
            == 0
        )
    finally:
        session.close()


def test_remaining_services_outage_returns_safe_503(monkeypatch):
    client = TestClient(app)
    dummy_user = UserProfileResponse(
        id="1",
        full_name="Test Farmer",
        email="outage@example.com",
        created_at="2026-01-01T00:00:00+00:00",
        updated_at="2026-01-01T00:00:00+00:00",
    )

    def _fake_get_db():
        raise MySQLDatabaseError(
            status_code=503,
            error_code="DATABASE_CONNECTION_ERROR",
            message="mysql+pymysql://secretuser:TopSecretPass99!@localhost/krishimitra",
        )
        yield  # pragma: no cover

    app.dependency_overrides[auth_routes.get_current_user] = lambda: dummy_user
    try:
        monkeypatch.setattr(weather_routes, "get_db", _fake_get_db)
        monkeypatch.setattr(products_routes, "get_db", _fake_get_db)

        for path in ("/api/weather/history", "/api/products", "/api/recommendations"):
            res = client.get(path)
            assert res.status_code == 503
            assert "TopSecretPass99!" not in res.text
            assert "secretuser" not in res.text
            assert res.json()["detail"]["error"] == "database_unavailable"
    finally:
        app.dependency_overrides.clear()
