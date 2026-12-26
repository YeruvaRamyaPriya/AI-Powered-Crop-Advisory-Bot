import asyncio
import io
import json
import sqlite3
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
import pytest

from app.main import app
from app.db.database import init_db
from app.ai_models.disease_classifier import DiseaseClassificationOutput
from app.ai_models.plant_classifier import ClassificationOutput
from app.routes import disease_routes, plant_routes
from app.schemas.disease_schema import DiseaseCandidate, DiseaseModelInfo
from app.schemas.plant_schema import ModelMetadata, PlantPredictionCandidate
from app.services.weather_service import WeatherService


def _make_leaf_jpeg_bytes(color=(45, 145, 55), size=(240, 240), sharp_detail=True) -> bytes:
    img = Image.new("RGB", size, color)
    if sharp_detail:
        draw = ImageDraw.Draw(img)
        draw.line([(20, 20), (200, 200)], fill=(25, 90, 30), width=5)
        draw.rectangle([70, 70, 150, 150], outline=(210, 220, 90), width=4)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


@pytest.fixture
def isolated_db(tmp_path, monkeypatch):
    db_path = tmp_path / "test_krishimitra.db"
    uploads_dir = tmp_path / "uploads"
    monkeypatch.setenv("KRISHIMITRA_DB_PATH", str(db_path))
    monkeypatch.setenv("KRISHIMITRA_UPLOADS_DIR", str(uploads_dir))
    monkeypatch.setenv("AUTH_SECRET_KEY", "test-only-signing-key-at-least-32-chars")
    init_db(db_path)
    return db_path


def test_auth_signup_login_logout_and_user_isolation(isolated_db):
    client = TestClient(app)

    # Unauthenticated access to protected endpoints must fail cleanly with 401
    assert client.get("/api/auth/me").status_code == 401
    assert client.get("/api/farms").status_code == 401
    assert client.get("/api/history").status_code == 401

    # Sign up User A with Telugu preference and farm location
    res_a = client.post(
        "/api/auth/signup",
        json={
            "full_name": "Ramesh Farmer",
            "email": "ramesh@example.com",
            "password": "StrongPassword123",
            "phone_number": "+91 9876543210",
            "preferred_language": "te",
            "farm_location": "Guntur, Andhra Pradesh",
        },
    )
    assert res_a.status_code == 201
    data_a = res_a.json()
    token_a = data_a["access_token"]
    assert data_a["user"]["preferred_language"] == "te"
    assert data_a["user"]["district"] == "Guntur"

    # Password in SQLite must never be stored in plaintext
    conn = sqlite3.connect(str(isolated_db))
    row = conn.execute(
        "SELECT password_hash FROM users WHERE email = ?", ("ramesh@example.com",)
    ).fetchone()
    conn.close()
    assert row is not None
    assert row[0].startswith("scrypt$")
    assert "StrongPassword123" not in row[0]

    headers_a = {"Authorization": f"Bearer {token_a}"}
    assert client.get("/api/auth/me", headers=headers_a).status_code == 200

    # Auto-seeded farm from registration should exist for User A
    farms_a = client.get("/api/farms", headers=headers_a).json()["farms"]
    assert len(farms_a) == 1
    farm_id_a = farms_a[0]["id"]

    # Save a diagnosis history item with image bytes for User A
    import base64

    img_b64 = base64.b64encode(_make_leaf_jpeg_bytes()).decode("ascii")
    hist_res = client.post(
        "/api/history",
        headers=headers_a,
        json={
            "farm_id": farm_id_a,
            "filename": "tomato_leaf.jpg",
            "image_data_base64": f"data:image/jpeg;base64,{img_b64}",
            "report": {
                "status": "detected",
                "identified_crop": "Tomato",
                "crop_identification_source": "farmer_confirmed",
                "bioclip_verified": False,
                "crop_support_tier": "supported",
                "language": "te",
                "plant_identification": {
                    "status": "low_confidence",
                    "ready_for_disease_detection": False,
                    "predicted_plant": {"plant_name": "Tomato", "confidence": 0.527},
                },
                "disease_prediction": {
                    "predicted_disease": "Tomato___Early_blight",
                    "confidence": 0.84,
                    "is_healthy": False,
                },
                "guidance": {
                    "summary": "Telugu guidance summary",
                    "sources": [],
                },
            },
        },
    )
    assert hist_res.status_code == 201
    hist_id_a = hist_res.json()["id"]
    assert hist_res.json()["has_image"] is True
    assert hist_res.json()["crop_identification_source"] == "farmer_confirmed"

    # User A can fetch their own saved image
    img_resp_a = client.get(f"/api/history/{hist_id_a}/image", headers=headers_a)
    assert img_resp_a.status_code == 200
    assert img_resp_a.headers["content-type"].startswith("image/jpeg")

    # Sign up User B and verify strict isolation
    res_b = client.post(
        "/api/auth/signup",
        json={
            "full_name": "Sita Farmer",
            "email": "sita@example.com",
            "password": "AnotherStrongPassword99",
            "preferred_language": "hi",
        },
    )
    assert res_b.status_code == 201
    headers_b = {"Authorization": f"Bearer {res_b.json()['access_token']}"}

    assert client.get("/api/history", headers=headers_b).json()["items"] == []
    assert client.get(f"/api/history/{hist_id_a}", headers=headers_b).status_code == 404
    assert client.get(f"/api/history/{hist_id_a}/image", headers=headers_b).status_code == 404
    assert client.delete(f"/api/farms/{farm_id_a}", headers=headers_b).status_code == 404

    # Logout must revoke User A's token immediately
    assert client.post("/api/auth/logout", headers=headers_a).status_code == 200
    assert client.get("/api/auth/me", headers=headers_a).status_code == 401

    # Re-login User A with wrong password must fail, right password must preserve preferences & history
    bad_login = client.post(
        "/api/auth/login",
        json={"email": "ramesh@example.com", "password": "WrongPassword!"},
    )
    assert bad_login.status_code == 401

    ok_login = client.post(
        "/api/auth/login",
        json={"email": "ramesh@example.com", "password": "StrongPassword123"},
    )
    assert ok_login.status_code == 200
    new_headers_a = {"Authorization": f"Bearer {ok_login.json()['access_token']}"}
    assert ok_login.json()["user"]["preferred_language"] == "te"
    persisted_hist = client.get("/api/history", headers=new_headers_a).json()["items"]
    assert len(persisted_hist) == 1
    assert persisted_hist[0]["id"] == hist_id_a


def test_image_quality_multi_photo_and_farmer_confirmed_disease_flow(monkeypatch):
    client = TestClient(app)

    class _LowConfTomatoBioCLIP:
        is_loaded = True

        def get_model_info(self):
            return ModelMetadata(
                is_model_loaded=True,
                model_name="hf-hub:imageomics/bioclip (ViT-B-16)",
                model_version="bioclip-vit-b-16",
                device="cpu",
                catalog_size=32,
                score_disclaimer="Similarity scores are uncalibrated.",
            )

        def predict_with_diagnostics(self, image, plant_part="unknown", top_k=3):
            return ClassificationOutput(
                candidates=[
                    PlantPredictionCandidate(
                        plant_name="Tomato",
                        scientific_name="Solanum lycopersicum",
                        confidence=0.527,
                        similarity_score=0.238,
                        relative_softmax_score=0.527,
                    ),
                    PlantPredictionCandidate(
                        plant_name="Potato",
                        scientific_name="Solanum tuberosum",
                        confidence=0.26,
                        similarity_score=0.224,
                        relative_softmax_score=0.26,
                    ),
                ],
                top1_similarity=0.238,
                top2_similarity=0.224,
                similarity_margin=0.014,
                softmax_scale=100.0,
                max_negative_similarity=0.17,
                matched_negative_anchor="non_catalog",
            )

        def predict_multi_with_diagnostics(self, images, plant_part="unknown", top_k=3):
            return ClassificationOutput(
                candidates=[
                    PlantPredictionCandidate(
                        plant_name="Tomato",
                        scientific_name="Solanum lycopersicum",
                        confidence=0.91,
                        similarity_score=0.295,
                        relative_softmax_score=0.91,
                    ),
                    PlantPredictionCandidate(
                        plant_name="Potato",
                        scientific_name="Solanum tuberosum",
                        confidence=0.05,
                        similarity_score=0.25,
                        relative_softmax_score=0.05,
                    ),
                ],
                top1_similarity=0.295,
                top2_similarity=0.25,
                similarity_margin=0.045,
                softmax_scale=100.0,
                max_negative_similarity=0.16,
                matched_negative_anchor="non_catalog",
            )

    class _MockDiseaseClassifier:
        is_loaded = True
        supported_crops = ["Tomato"]
        experimental_crops = ["Rice"]

        def get_model_info(self):
            return DiseaseModelInfo(
                is_model_loaded=True,
                model_version="phase5.1-test",
                architecture="EfficientNet-B0",
                supported_crops=["Tomato"],
                experimental_crops=["Rice"],
                unsupported_crops=["Neem"],
                crop_support_registry={"Tomato": "supported", "Rice": "experimental", "Neem": "unsupported"},
                class_count=10,
            )

        def predict_for_crop(self, image, crop_name, top_k=3):
            return DiseaseClassificationOutput(
                crop="Tomato",
                candidates=[
                    DiseaseCandidate(
                        class_key="Tomato___Early_blight",
                        crop="Tomato",
                        disease_name="Tomato Early Blight",
                        is_healthy=False,
                        category_type="fungal",
                        raw_confidence=0.88,
                        confidence=0.86,
                    ),
                    DiseaseCandidate(
                        class_key="Tomato___healthy",
                        crop="Tomato",
                        disease_name="Tomato Healthy",
                        is_healthy=True,
                        category_type="healthy",
                        raw_confidence=0.12,
                        confidence=0.14,
                    ),
                ],
                top1_confidence=0.86,
                top2_confidence=0.14,
                probability_margin=0.72,
                calibration_temperature=1.1,
                ood_similarity=0.82,
                ood_threshold=0.65,
                logit_energy=-6.2,
                ood_energy_threshold=-3.0,
                is_out_of_distribution=False,
                crop_support_tier="supported",
            )

    monkeypatch.setattr(plant_routes.plant_identification_service, "classifier", _LowConfTomatoBioCLIP())
    monkeypatch.setattr(disease_routes.disease_detection_service.plant_identification_service, "classifier", _LowConfTomatoBioCLIP())
    monkeypatch.setattr(disease_routes.disease_detection_service, "disease_classifier", _MockDiseaseClassifier())

    # 1. Dark blurry single leaf -> returns image quality warnings & uncertain plant status
    dark_blurry = _make_leaf_jpeg_bytes(color=(18, 18, 18), sharp_detail=False)
    res_single = client.post(
        "/api/plant/identify",
        files={"file": ("leaf1.jpg", dark_blurry, "image/jpeg")},
        data={"plant_part": "leaf"},
    )
    assert res_single.status_code == 200
    body_single = res_single.json()
    assert body_single["status"] == "low_confidence"
    assert body_single["ready_for_disease_detection"] is False
    assert body_single["image_quality"]["is_too_dark"] is True
    assert body_single["image_quality"]["is_blurry"] is True
    assert body_single["images_analyzed_count"] == 1

    # 2. Multi-photo upload invokes predict_multi_with_diagnostics cleanly
    good_leaf = _make_leaf_jpeg_bytes()
    res_multi = client.post(
        "/api/plant/identify",
        files=[
            ("file", ("leaf1.jpg", good_leaf, "image/jpeg")),
            ("additional_files", ("whole.jpg", good_leaf, "image/jpeg")),
        ],
        data={"plant_part": "whole_plant"},
    )
    assert res_multi.status_code == 200
    body_multi = res_multi.json()
    assert body_multi["images_analyzed_count"] == 2
    assert body_multi["ready_for_disease_detection"] is True
    assert body_multi["image_quality"]["quality_status"] == "good"

    # 3. Single uncertain image WITHOUT farmer_confirmed_crop locks disease detection
    res_locked = client.post(
        "/api/disease/detect",
        files={"file": ("leaf1.jpg", good_leaf, "image/jpeg")},
        data={"plant_part": "leaf", "include_guidance": "false"},
    )
    assert res_locked.status_code == 200
    assert res_locked.json()["status"] == "plant_identification_uncertain"
    assert res_locked.json()["disease_detection_executed"] is False

    # 4. Single uncertain image WITH explicit farmer_confirmed_crop runs Stage 2 clearly marked farmer_confirmed
    res_assisted = client.post(
        "/api/disease/detect",
        files={"file": ("leaf1.jpg", good_leaf, "image/jpeg")},
        data={
            "plant_part": "leaf",
            "farmer_confirmed_crop": "tomato",
            "language": "te",
            "include_guidance": "true",
            "explain_with_ai": "false",
        },
    )
    assert res_assisted.status_code == 200, res_assisted.text
    assisted = res_assisted.json()
    assert assisted["disease_detection_executed"] is True
    assert assisted["identified_crop"] == "Tomato"
    assert assisted["crop_identification_source"] == "farmer_confirmed"
    assert assisted["bioclip_verified"] is False
    assert assisted["predicted_disease"]["disease_name"] == "Tomato Early Blight"
    assert assisted["agricultural_guidance"]["structured_sections"]["crop_name"]


def test_weather_short_term_forecast_and_fallback():
    async def mock_fetcher(url: str, params: dict) -> dict:
        if "geocoding" in url:
            return {
                "results": [
                    {
                        "latitude": 16.3067,
                        "longitude": 80.4365,
                        "name": "Guntur",
                        "admin1": "Andhra Pradesh",
                        "country": "India",
                    }
                ]
            }
        return {
            "current": {
                "temperature_2m": 31.5,
                "relative_humidity_2m": 76,
                "precipitation": 2.4,
                "rain": 2.4,
                "weather_code": 61,
                "wind_speed_10m": 11.2,
                "time": "2026-12-26T09:00",
            },
            "daily": {
                "time": ["2026-12-26", "2026-12-27", "2026-12-28"],
                "weather_code": [61, 2, 1],
                "temperature_2m_max": [33.0, 32.5, 32.0],
                "temperature_2m_min": [22.0, 21.5, 21.0],
                "precipitation_sum": [5.2, 0.8, 0.0],
                "precipitation_probability_max": [75, 20, 10],
            },
        }

    ws = WeatherService(json_fetcher=mock_fetcher)
    snap = asyncio.run(ws.get_current_weather(location_name="Guntur, Andhra Pradesh"))
    assert snap.available is True
    assert len(snap.forecast_days) == 3
    assert snap.forecast_days[0].precipitation_probability_pct == 75.0
    assert snap.forecast_summary is not None
    assert "75%" in snap.forecast_summary

    async def failing_fetcher(url: str, params: dict) -> dict:
        raise RuntimeError("offline")

    ws_fail = WeatherService(json_fetcher=failing_fetcher)
    snap_fail = asyncio.run(ws_fail.get_current_weather(location_name="Guntur"))
    assert snap_fail.available is False
    assert snap_fail.status == "unavailable"


def test_zero_shot_symptom_screening_and_observed_symptoms_for_18_crops(monkeypatch):
    from app.ai_models.plant_classifier import SymptomCueOutput

    client = TestClient(app)

    class _ZeroShotBioCLIPStub:
        is_loaded = True

        def get_model_info(self):
            return ModelMetadata(
                is_model_loaded=True,
                model_name="hf-hub:imageomics/bioclip (ViT-B-16)",
                model_version="bioclip-vit-b-16",
                device="cpu",
                catalog_size=32,
                score_disclaimer="Similarity scores are uncalibrated.",
            )

        def predict_with_diagnostics(self, image, plant_part="unknown", top_k=3):
            return ClassificationOutput(
                candidates=[
                    PlantPredictionCandidate(
                        plant_name="Cauliflower",
                        scientific_name="Brassica oleracea var. botrytis",
                        confidence=0.88,
                        similarity_score=0.31,
                        relative_softmax_score=0.88,
                    ),
                    PlantPredictionCandidate(
                        plant_name="Cabbage",
                        scientific_name="Brassica oleracea var. capitata",
                        confidence=0.08,
                        similarity_score=0.25,
                        relative_softmax_score=0.08,
                    ),
                ],
                top1_similarity=0.31,
                top2_similarity=0.25,
                similarity_margin=0.06,
                softmax_scale=100.0,
                max_negative_similarity=0.17,
                matched_negative_anchor="non_catalog",
            )

        def predict_symptom_cues(self, image, top_k=3):
            return [
                SymptomCueOutput(
                    key="powdery_mildew",
                    label="White powdery spots / powdery mildew coating",
                    similarity=0.295,
                    relative_score=0.61,
                    rag_keywords="powdery mildew white powdery spots leaf fungicide preventive",
                ),
                SymptomCueOutput(
                    key="yellowing_chlorosis",
                    label="Yellowing, chlorosis, or mosaic mottling",
                    similarity=0.241,
                    relative_score=0.22,
                    rag_keywords="yellowing chlorosis mosaic virus",
                ),
            ]

    orig_plant_clf = disease_routes.disease_detection_service.plant_identification_service.classifier
    orig_dis_clf = disease_routes.disease_detection_service.disease_classifier
    try:
        disease_routes.disease_detection_service.plant_identification_service.classifier = _ZeroShotBioCLIPStub()
        # Use a loaded disease classifier stub that rejects Cauliflower as untrained head
        from app.ai_models.disease_classifier import TorchvisionDiseaseClassifier

        clf = TorchvisionDiseaseClassifier()
        clf.load()
        disease_routes.disease_detection_service.disease_classifier = clf

        leaf_bytes = _make_leaf_jpeg_bytes()
        res = client.post(
            "/api/disease/detect",
            files={"file": ("cauliflower_leaf.jpg", leaf_bytes, "image/jpeg")},
            data={
                "plant_part": "leaf",
                "farmer_confirmed_crop": "Cauliflower",
                "observed_symptoms": "white powdery spots on leaf",
                "language": "en",
                "include_guidance": "true",
                "explain_with_ai": "false",
            },
        )
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "unsupported_crop"
        assert body["identified_crop"] == "Cauliflower"
        assert body["screening_mode"] == "zero_shot_bioclip_rag"
        assert body["advisory_mode"] is True
        assert body["observed_symptoms_input"] == "white powdery spots on leaf"
        assert len(body["zero_shot_symptom_cues"]) == 2
        assert body["zero_shot_symptom_cues"][0]["key"] == "powdery_mildew"
        sections = body["agricultural_guidance"]["structured_sections"]
        assert len(sections) == 8
        assert "White powdery spots" in sections["possible_disease"]
    finally:
        disease_routes.disease_detection_service.plant_identification_service.classifier = orig_plant_clf
        disease_routes.disease_detection_service.disease_classifier = orig_dis_clf


def test_history_extracts_full_disease_detect_response_fields():
    from app.services.farmer_data_service import _extract_history_fields

    sample_report = {
        "status": "detected",
        "identified_crop": "Tomato",
        "crop_identification_source": "farmer_confirmed",
        "crop_support_tier": "supported",
        "plant_identification": {
            "status": "low_confidence",
            "ready_for_disease_detection": False,
            "predicted_plant": {"plant_name": "Tomato", "confidence": 0.527},
        },
        "predicted_disease": {
            "disease_name": "Early Blight",
            "confidence": 0.8641,
            "is_healthy": False,
        },
        "weather": {"available": True, "temperature_c": 26.5},
        "agricultural_guidance": {
            "language": "te",
            "summary": "Tomato Early Blight summary",
            "structured_sections": {
                "crop_name": "Tomato",
                "observed_symptoms": "spots",
                "possible_disease": "Early Blight",
                "contributing_factors": "humidity",
                "weather_observations": "26.5C",
                "preventive_measures": "sanitation",
                "recommended_next_steps": "monitor",
                "expert_consultation": "KVK",
            },
            "sources": [{"document_title": "AESA based IPM - Tomato (Package No. 18)", "page_number": 63}],
        },
    }
    extracted = _extract_history_fields(sample_report)
    assert extracted["plant_name"] == "Tomato"
    assert extracted["plant_confidence"] == 0.527
    assert extracted["disease_name"] == "Early Blight"
    assert extracted["disease_confidence"] == 0.8641
    assert extracted["is_healthy"] == 0
    assert extracted["language"] == "te"
    assert extracted["structured_sections_json"] is not None
    assert "Early Blight" in extracted["structured_sections_json"]
    assert "Tomato" in extracted["sources_json"]
