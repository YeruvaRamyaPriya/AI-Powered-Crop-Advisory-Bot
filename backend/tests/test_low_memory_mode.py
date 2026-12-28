from io import BytesIO
from types import SimpleNamespace

from fastapi.testclient import TestClient
from PIL import Image
import pytest

from app.ai_models.disease_classifier import TorchvisionDiseaseClassifier
from app.ai_models.plant_classifier import BioCLIPPlantClassifier
from app.main import app
from app.routes import chat_routes, disease_routes, plant_routes
from app.runtime_config import is_low_memory_mode
from app.schemas.plant_schema import ModelMetadata, PlantPredictionCandidate
from app.services.groq_service import GroqChatService


def _make_jpeg_bytes(size=(224, 224), color=(50, 140, 60)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG")
    return buf.getvalue()


def test_low_memory_mode_defaults_false_and_parses_env(monkeypatch):
    monkeypatch.delenv("LOW_MEMORY_MODE", raising=False)
    assert is_low_memory_mode() is False

    for truthy in ("true", "TRUE", "1", "yes", "on"):
        monkeypatch.setenv("LOW_MEMORY_MODE", truthy)
        assert is_low_memory_mode() is True

    for falsy in ("false", "0", "no", ""):
        monkeypatch.setenv("LOW_MEMORY_MODE", falsy)
        assert is_low_memory_mode() is False


def test_low_memory_mode_blocks_bioclip_and_efficientnet_with_503(monkeypatch):
    monkeypatch.setenv("LOW_MEMORY_MODE", "true")

    local_bioclip = BioCLIPPlantClassifier()
    assert local_bioclip.load() is False
    assert local_bioclip.is_loaded is False
    assert "LOW_MEMORY_MODE" in (local_bioclip.load_error or "")

    local_disease = TorchvisionDiseaseClassifier()
    assert local_disease.load() is False
    assert local_disease.is_loaded is False
    assert "LOW_MEMORY_MODE" in (local_disease.get_model_info().load_error or "")

    orig_p_clf = plant_routes.plant_identification_service.classifier
    orig_d_clf = disease_routes.disease_detection_service.disease_classifier
    plant_routes.plant_identification_service.classifier = local_bioclip
    disease_routes.disease_detection_service.disease_classifier = local_disease
    try:
        client = TestClient(app)
        img_bytes = _make_jpeg_bytes()

        plant_res = client.post(
            "/api/plant/identify",
            files={"file": ("leaf.jpg", img_bytes, "image/jpeg")},
        )
        assert plant_res.status_code == 503
        assert plant_res.json()["error_code"] == "MODEL_NOT_READY"

        disease_res = client.post(
            "/api/disease/detect",
            files={"file": ("leaf.jpg", img_bytes, "image/jpeg")},
        )
        assert disease_res.status_code == 503
        assert disease_res.json()["error_code"] == "MODEL_NOT_READY"

        # Removed RAG endpoints must stay removed (404)
        assert client.post("/api/knowledge/search", json={"query": "tomato"}).status_code == 404
        assert (
            client.post(
                "/api/knowledge/ingest",
                files={"file": ("manual.pdf", b"%PDF-1.4 fake", "application/pdf")},
            ).status_code
            == 404
        )

        class _LoadedStubBioCLIP:
            is_loaded = True

            def get_model_info(self):
                return ModelMetadata(
                    is_model_loaded=True,
                    model_name="stub",
                    model_version="1.0",
                    device="cpu",
                    catalog_size=32,
                    supported_visual_cues=[],
                )

            def predict_with_diagnostics(self, image, plant_part="unknown", top_k=3):
                return SimpleNamespace(
                    candidates=[
                        PlantPredictionCandidate(
                            plant_name="Tomato",
                            scientific_name="Solanum lycopersicum",
                            confidence=0.95,
                            similarity_score=0.35,
                            relative_softmax_score=0.95,
                        )
                    ],
                    top1_similarity=0.35,
                    top2_similarity=0.20,
                    similarity_margin=0.15,
                    softmax_scale=100.0,
                    max_negative_similarity=0.10,
                    matched_negative_anchor=None,
                )

        plant_routes.plant_identification_service.classifier = _LoadedStubBioCLIP()
        disease_res_2 = client.post(
            "/api/disease/detect",
            files={"file": ("leaf.jpg", img_bytes, "image/jpeg")},
        )
        assert disease_res_2.status_code == 503
        assert disease_res_2.json()["error_code"] == "DISEASE_MODEL_NOT_READY"
        assert local_disease.is_loaded is False
    finally:
        plant_routes.plant_identification_service.classifier = orig_p_clf
        disease_routes.disease_detection_service.disease_classifier = orig_d_clf


@pytest.mark.parametrize(
    "lang,expected_hint",
    [
        ("en", "simple, clear English"),
        ("hi", "Devanagari"),
        ("te", "Telugu script"),
    ],
)
def test_groq_chat_works_standalone_in_low_memory_mode(monkeypatch, lang, expected_hint):
    monkeypatch.setenv("LOW_MEMORY_MODE", "true")
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key-placeholder")

    captured_messages = []

    class _FakeCompletions:
        async def create(self, **kwargs):
            captured_messages.append(kwargs["messages"])
            return SimpleNamespace(
                model="llama-3.3-70b-versatile",
                choices=[SimpleNamespace(message=SimpleNamespace(content="Short safe advice."))],
            )

    service = GroqChatService(
        client_factory=lambda _key: SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    )
    orig_service = chat_routes.groq_chat_service
    chat_routes.groq_chat_service = service
    try:
        client = TestClient(app)
        res = client.post(
            "/api/chat/message",
            json={"message": "How do I prevent leaf blight?", "language": lang},
        )
    finally:
        chat_routes.groq_chat_service = orig_service

    assert res.status_code == 200, res.text
    body = res.json()
    assert set(body.keys()) == {"success", "reply", "model"}
    assert body["success"] is True
    assert body["reply"] == "Short safe advice."
    user_prompt = captured_messages[0][1]["content"]
    assert expected_hint in user_prompt
    assert "2-3 short sentences" in user_prompt


def test_predict_symptom_cues_never_auto_reloads_unloaded_bioclip(monkeypatch):
    clf = BioCLIPPlantClassifier()
    assert clf.is_loaded is False

    def _forbid_load():
        raise AssertionError("predict_symptom_cues must never reload unloaded BioCLIP!")

    monkeypatch.setattr(clf, "load", _forbid_load)
    img = Image.new("RGB", (64, 64), (40, 120, 40))
    assert clf.predict_symptom_cues(img, top_k=3) == []
