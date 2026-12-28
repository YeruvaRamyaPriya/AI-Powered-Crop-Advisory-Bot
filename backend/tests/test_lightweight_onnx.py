"""Tests for lightweight MobileNetV3-Small ONNX INT8 plant & disease inference."""

from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient
from PIL import Image
import pytest

from app.ai_models.lightweight_disease_classifier import (
    DEFAULT_DISEASE_ONNX_PATH,
    LightweightONNXDiseaseClassifier,
    LightweightUnsupportedCropError,
)
from app.ai_models.lightweight_plant_classifier import (
    DEFAULT_METADATA_PATH,
    DEFAULT_PLANT_ONNX_PATH,
    LightweightONNXPlantClassifier,
)
from app.main import app
from app.routes import chat_routes, disease_routes, plant_routes
from app.services.disease_detection_service import DiseaseDetectionService
from app.services.groq_service import GroqChatService
from app.services.plant_identification_service import PlantIdentificationService

BACKEND_DIR = Path(__file__).resolve().parents[1]
MANIFEST_PATH = BACKEND_DIR / "dataset" / "multicrop_splits" / "split_manifest.json"


def _have_lightweight_models() -> bool:
    return (
        DEFAULT_PLANT_ONNX_PATH.exists()
        and DEFAULT_DISEASE_ONNX_PATH.exists()
        and DEFAULT_METADATA_PATH.exists()
    )


def test_missing_lightweight_onnx_returns_controlled_503_without_fallback(monkeypatch, tmp_path):
    monkeypatch.setenv("LOW_MEMORY_MODE", "true")
    missing_p = LightweightONNXPlantClassifier(onnx_path=tmp_path / "missing_plant.onnx")
    missing_d = LightweightONNXDiseaseClassifier(onnx_path=tmp_path / "missing_disease.onnx")
    assert missing_p.load() is False
    assert missing_p.is_loaded is False
    assert missing_d.load() is False
    assert missing_d.is_loaded is False

    orig_p_svc = plant_routes.plant_identification_service
    orig_d_svc = disease_routes.disease_detection_service
    p_svc = PlantIdentificationService(classifier=missing_p)
    d_svc = DiseaseDetectionService(plant_identification_service=p_svc, disease_classifier=missing_d)
    plant_routes.plant_identification_service = p_svc
    disease_routes.disease_detection_service = d_svc
    try:
        buf = BytesIO()
        Image.new("RGB", (224, 224), (40, 120, 40)).save(buf, format="JPEG")
        client = TestClient(app)
        rp = client.post("/api/plant/identify", files={"file": ("leaf.jpg", buf.getvalue(), "image/jpeg")})
        rd = client.post("/api/disease/detect", files={"file": ("leaf.jpg", buf.getvalue(), "image/jpeg")})
        assert rp.status_code == 503
        assert rp.json()["error_code"] == "MODEL_NOT_READY"
        assert rd.status_code == 503
        assert rd.json()["error_code"] == "MODEL_NOT_READY"
    finally:
        plant_routes.plant_identification_service = orig_p_svc
        disease_routes.disease_detection_service = orig_d_svc


def test_lightweight_crop_registry_supports_14_and_marks_18_unsupported():
    if not _have_lightweight_models():
        pytest.skip("Lightweight ONNX INT8 models not built in workspace.")

    d_clf = LightweightONNXDiseaseClassifier()
    assert d_clf.load() is True
    info = d_clf.get_model_info()
    assert len(info.supported_crops) == 14
    assert len(info.unsupported_crops) == 18
    assert info.class_count == 91
    assert "Mango" in info.unsupported_crops
    assert "Neem" in info.unsupported_crops
    assert "Tomato" in info.supported_crops

    img = Image.new("RGB", (224, 224), (50, 140, 50))
    with pytest.raises(LightweightUnsupportedCropError):
        d_clf.predict_for_crop(img, "Mango")


@pytest.mark.parametrize("lang", ["en", "hi", "te"])
def test_lightweight_end_to_end_low_memory_mode_suggestions(monkeypatch, lang):
    if not _have_lightweight_models() or not MANIFEST_PATH.exists():
        pytest.skip("Lightweight ONNX models or split manifest not present.")

    monkeypatch.setenv("LOW_MEMORY_MODE", "true")
    monkeypatch.setenv("GROQ_API_KEY", "dummy-key")
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    dis_row = next(r for r in manifest["multicrop_splits"] if r["split"] == "test" and r["crop"] == "Tomato" and not r["is_healthy"])
    hl_row = next(r for r in manifest["multicrop_splits"] if r["split"] == "test" and r["crop"] == "Tomato" and r["is_healthy"])

    p_clf = LightweightONNXPlantClassifier()
    d_clf = LightweightONNXDiseaseClassifier()
    p_svc = PlantIdentificationService(classifier=p_clf)

    orig_d_svc = disease_routes.disease_detection_service
    disease_routes.disease_detection_service = DiseaseDetectionService(
        plant_identification_service=p_svc,
        disease_classifier=d_clf,
        chat_service=None,
    )
    try:
        client = TestClient(app)
        # 1. Diseased sample (deterministic safe fallback)
        r_dis = client.post(
            "/api/disease/detect",
            files={"file": ("tomato_dis.jpg", (BACKEND_DIR / dis_row["rel_path"]).read_bytes(), "image/jpeg")},
            data={"language": lang, "explain_with_ai": "false"},
        )
        assert r_dis.status_code == 200
        b_dis = r_dis.json()
        assert b_dis["identified_crop"] == "Tomato"
        assert b_dis["predicted_disease"]["disease_name"]
        assert 0.0 <= b_dis["predicted_disease"]["confidence"] <= 1.0
        assert b_dis["concise_suggestion"]
        assert b_dis["agricultural_guidance"]["structured_sections"] is None

        # 2. Healthy sample (deterministic safe fallback)
        r_hl = client.post(
            "/api/disease/detect",
            files={"file": ("tomato_hl.jpg", (BACKEND_DIR / hl_row["rel_path"]).read_bytes(), "image/jpeg")},
            data={"language": lang, "explain_with_ai": "false"},
        )
        assert r_hl.status_code == 200
        b_hl = r_hl.json()
        assert b_hl["identified_crop"] == "Tomato"
        assert b_hl["status"] == "healthy_detected"
        assert b_hl["predicted_disease"]["disease_name"] == "Healthy"
        assert b_hl["concise_suggestion"]
    finally:
        disease_routes.disease_detection_service = orig_d_svc


def test_lightweight_uses_mocked_groq_concise_suggestion(monkeypatch):
    if not _have_lightweight_models() or not MANIFEST_PATH.exists():
        pytest.skip("Lightweight ONNX models or split manifest not present.")

    monkeypatch.setenv("LOW_MEMORY_MODE", "true")
    monkeypatch.setenv("GROQ_API_KEY", "dummy-key")
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    dis_row = next(r for r in manifest["multicrop_splits"] if r["split"] == "test" and r["crop"] == "Tomato" and not r["is_healthy"])

    class _MockCompletions:
        async def create(self, **_kw):
            return SimpleNamespace(
                model="llama-3.3-70b-versatile",
                choices=[SimpleNamespace(message=SimpleNamespace(content="Remove affected leaves and avoid overhead watering."))],
            )

    mock_chat = GroqChatService(
        client_factory=lambda _k: SimpleNamespace(chat=SimpleNamespace(completions=_MockCompletions()))
    )
    p_svc = PlantIdentificationService(classifier=LightweightONNXPlantClassifier())
    orig_d_svc = disease_routes.disease_detection_service
    orig_chat = chat_routes.groq_chat_service
    disease_routes.disease_detection_service = DiseaseDetectionService(
        plant_identification_service=p_svc,
        disease_classifier=LightweightONNXDiseaseClassifier(),
        chat_service=mock_chat,
    )
    try:
        client = TestClient(app)
        res = client.post(
            "/api/disease/detect",
            files={"file": ("tomato.jpg", (BACKEND_DIR / dis_row["rel_path"]).read_bytes(), "image/jpeg")},
            data={"language": "en", "explain_with_ai": "true"},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["concise_suggestion"] == "Remove affected leaves and avoid overhead watering."
        assert body["agricultural_guidance"]["ai_explanation_used"] is True
        assert body["agricultural_guidance"]["structured_sections"] is None
    finally:
        disease_routes.disease_detection_service = orig_d_svc
        chat_routes.groq_chat_service = orig_chat


@pytest.mark.parametrize("lang", ["en", "hi", "te"])
def test_deterministic_fallback_suggestions_are_crop_and_disease_specific(lang):
    from app.services.disease_detection_service import _deterministic_concise_suggestion

    pot_eb = _deterministic_concise_suggestion("Potato", "Early Blight", "detected", lang)
    tom_eb = _deterministic_concise_suggestion("Tomato", "Early Blight", "detected", lang)
    mz_gls = _deterministic_concise_suggestion("Maize", "Gray Leaf Spot (Cercospora)", "detected", lang)
    cot_bb = _deterministic_concise_suggestion("Cotton", "Bacterial Blight", "detected", lang)
    tom_hl = _deterministic_concise_suggestion("Tomato", "Healthy", "healthy_detected", lang)

    # Every condition must produce distinct, non-empty, disease-tailored guidance
    suggestions = [pot_eb, tom_eb, mz_gls, cot_bb, tom_hl]
    assert all(len(s.strip()) > 30 for s in suggestions)
    assert len(set(suggestions)) == 5
    # Verify no chemical dosages or invented fruits on potato/maize/cotton
    for s in suggestions:
        sl = s.lower()
        assert "ml/l" not in sl and "g/l" not in sl and "twice a day" not in sl
    assert "fruit" not in pot_eb.lower() and "పండ్లు" not in pot_eb
    assert "fruit" not in mz_gls.lower() and "పండ్లు" not in mz_gls
    assert "fruit" not in cot_bb.lower() and "పండ్లు" not in cot_bb


@pytest.mark.parametrize("lang", ["en", "hi", "te"])
def test_uncertain_mosaic_virus_suggestion_covers_safety_and_observation(lang):
    from app.services.disease_detection_service import _deterministic_concise_suggestion

    txt = _deterministic_concise_suggestion("Tomato", "Mosaic Virus", "uncertain_disease", lang, confidence=0.503)
    assert "50%" in txt
    assert "Mosaic Virus" in txt
    assert len(txt) > 120
    # Must never recommend pesticides/dosages or claim confirmation
    tl = txt.lower()
    assert "ml/l" not in tl and "g/l" not in tl and "imidacloprid" not in tl and "neem oil" not in tl
    if lang == "en":
        assert "not" in tl or "no disease is confirmed" in tl
        assert "photo" in tl
        assert "kvk" in tl
        assert "mottl" in tl
    elif lang == "hi":
        assert "पुष्टि नहीं" in txt
        assert "फोटो" in txt
        assert "कृषि विज्ञान केंद्र" in txt
    else:
        assert "నిర్ధారణ కాలేదు" in txt
        assert "ఫోటో" in txt
        assert "కృషి విజ్ఞాన" in txt


@pytest.mark.parametrize("lang", ["en", "hi", "te"])
def test_quick_recommendation_actionable_and_distinct_by_status(lang):
    from app.services.disease_detection_service import _build_quick_recommendation

    confirmed = _build_quick_recommendation("Potato", "Early Blight", "detected", lang)
    healthy = _build_quick_recommendation("Tomato", "Healthy", "healthy_detected", lang)
    uncertain = _build_quick_recommendation("Tomato", "Mosaic Virus", "uncertain_disease", lang)
    unsupported = _build_quick_recommendation("Mango", None, "unsupported_crop", lang)
    unclear = _build_quick_recommendation(None, None, "plant_identification_uncertain", lang)

    items = [confirmed, healthy, uncertain, unsupported, unclear]
    assert all(len(s.strip()) >= 20 for s in items)
    assert len(set(items)) == 5
    for s in items:
        sl = s.lower()
        assert "ml/l" not in sl and "g/l" not in sl and "imidacloprid" not in sl
