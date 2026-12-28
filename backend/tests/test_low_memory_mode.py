from io import BytesIO
from types import SimpleNamespace

from fastapi.testclient import TestClient
from PIL import Image
import pytest

from app.ai_models.disease_classifier import TorchvisionDiseaseClassifier
from app.ai_models.plant_classifier import BioCLIPPlantClassifier
from app.main import app
from app.rag.embedding_service import EmbeddingModelError, MultilingualE5EmbeddingService
from app.routes import chat_routes, disease_routes, knowledge_routes, plant_routes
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


def test_low_memory_mode_blocks_bioclip_efficientnet_e5_and_faiss_with_503(monkeypatch):
    monkeypatch.setenv("LOW_MEMORY_MODE", "true")
    monkeypatch.setattr(plant_routes.plant_classifier, "_is_loaded", False)
    monkeypatch.setattr(plant_routes.plant_classifier, "_load_error", None)
    monkeypatch.setattr(disease_routes.disease_classifier, "_loaded", False)
    monkeypatch.setattr(disease_routes.disease_classifier, "_load_error", None)
    monkeypatch.setattr(
        knowledge_routes.knowledge_retrieval_service.embedding_service,
        "_is_loaded",
        False,
    )
    monkeypatch.setattr(
        knowledge_routes.knowledge_retrieval_service.vector_store,
        "_is_loaded",
        False,
    )

    # Direct loader calls must return False without touching weights or heavy libraries.
    local_bioclip = BioCLIPPlantClassifier()
    assert local_bioclip.load() is False
    assert local_bioclip.is_loaded is False
    assert "LOW_MEMORY_MODE" in (local_bioclip.load_error or "")

    local_disease = TorchvisionDiseaseClassifier()
    assert local_disease.load() is False
    assert local_disease.is_loaded is False
    assert "LOW_MEMORY_MODE" in (local_disease.get_model_info().load_error or "")

    local_e5 = MultilingualE5EmbeddingService()
    assert local_e5.load() is False
    assert local_e5.is_loaded is False
    assert "LOW_MEMORY_MODE" in (local_e5.load_error or "")

    with pytest.raises(EmbeddingModelError) as exc_info:
        knowledge_routes.knowledge_retrieval_service.search_knowledge("tomato blight")
    assert exc_info.value.error_code == "EMBEDDING_MODEL_NOT_READY"
    assert knowledge_routes.knowledge_retrieval_service.vector_store.is_loaded is False

    client = TestClient(app)
    img_bytes = _make_jpeg_bytes()

    # /api/plant/identify returns JSON 503
    plant_res = client.post(
        "/api/plant/identify",
        files={"file": ("leaf.jpg", img_bytes, "image/jpeg")},
    )
    assert plant_res.status_code == 503
    assert plant_res.json()["error_code"] == "MODEL_NOT_READY"
    assert "low-memory" in plant_res.json()["message"].lower()

    # /api/disease/detect returns JSON 503 (without crashing or loading models)
    disease_res = client.post(
        "/api/disease/detect",
        files={"file": ("leaf.jpg", img_bytes, "image/jpeg")},
    )
    assert disease_res.status_code == 503
    assert disease_res.json()["error_code"] == "MODEL_NOT_READY"

    # /api/knowledge/search returns JSON 503 and does NOT lazily load FAISS
    rag_res = client.post("/api/knowledge/search", json={"query": "tomato early blight"})
    assert rag_res.status_code == 503
    assert rag_res.json()["error_code"] == "EMBEDDING_MODEL_NOT_READY"
    assert knowledge_routes.knowledge_retrieval_service.vector_store.is_loaded is False

    # /api/knowledge/ingest also fails fast with 503 before importing PyMuPDF or loading FAISS
    ingest_res = client.post(
        "/api/knowledge/ingest",
        files={"file": ("manual.pdf", b"%PDF-1.4 fake", "application/pdf")},
    )
    assert ingest_res.status_code == 503
    assert ingest_res.json()["error_code"] == "EMBEDDING_MODEL_NOT_READY"
    assert knowledge_routes.knowledge_retrieval_service.vector_store.is_loaded is False

    # /api/disease/detect also returns 503 DISEASE_MODEL_NOT_READY if BioCLIP is mocked as loaded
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

    orig_clf = plant_routes.plant_identification_service.classifier
    try:
        plant_routes.plant_identification_service.classifier = _LoadedStubBioCLIP()
        disease_res_2 = client.post(
            "/api/disease/detect",
            files={"file": ("leaf.jpg", img_bytes, "image/jpeg")},
        )
        assert disease_res_2.status_code == 503
        assert disease_res_2.json()["error_code"] == "DISEASE_MODEL_NOT_READY"
        assert disease_routes.disease_classifier.is_loaded is False
    finally:
        plant_routes.plant_identification_service.classifier = orig_clf


@pytest.mark.parametrize(
    "lang,expected_hint",
    [
        ("en", "simple, clear English"),
        ("hi", "Devanagari"),
        ("te", "Telugu script"),
    ],
)
def test_groq_chat_works_in_low_memory_mode_without_rag_loading(monkeypatch, lang, expected_hint):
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

    class _FakeGroqClient:
        chat = SimpleNamespace(completions=_FakeCompletions())

    class _ForbiddenRetriever:
        def search_knowledge(self, *_args, **_kwargs):
            raise AssertionError("RAG search_knowledge must NOT be called in LOW_MEMORY_MODE=true")

    service = GroqChatService(
        client_factory=lambda _key: _FakeGroqClient(),
        retrieval_service=_ForbiddenRetriever(),  # type: ignore[arg-type]
    )

    orig_service = chat_routes.groq_chat_service
    chat_routes.groq_chat_service = service
    try:
        client = TestClient(app)
        res = client.post(
            "/api/chat/message",
            json={"message": "How do I prevent leaf blight?", "use_rag": True, "language": lang},
        )
    finally:
        chat_routes.groq_chat_service = orig_service

    assert res.status_code == 200, res.text
    body = res.json()
    assert body["success"] is True
    assert body["rag_grounded"] is False
    assert body["knowledge_base_status"] == "retrieval_unavailable"
    assert body["sources"] == []
    assert "low-memory" in (body["evidence_notice"] or "").lower()
    assert "not verified by icar" in (body["evidence_notice"] or "").lower()
    user_prompt = captured_messages[0][1]["content"]
    assert expected_hint in user_prompt
    assert "2-3 sentences" in user_prompt


def test_low_memory_mode_false_keeps_rag_retrieval_enabled(monkeypatch):
    monkeypatch.setenv("LOW_MEMORY_MODE", "false")
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key-placeholder")

    called = {"count": 0}

    class _CountingRetriever:
        def search_knowledge(self, *_args, **_kwargs):
            called["count"] += 1
            return SimpleNamespace(results=[])

    class _FakeCompletions:
        async def create(self, **_kwargs):
            return SimpleNamespace(
                model="llama-3.3-70b-versatile",
                choices=[SimpleNamespace(message=SimpleNamespace(content="No evidence reply."))],
            )

    service = GroqChatService(
        client_factory=lambda _key: SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions())),
        retrieval_service=_CountingRetriever(),  # type: ignore[arg-type]
    )

    orig_service = chat_routes.groq_chat_service
    chat_routes.groq_chat_service = service
    try:
        client = TestClient(app)
        res = client.post(
            "/api/chat/message",
            json={"message": "What about tomato leaf spots?", "use_rag": True},
        )
    finally:
        chat_routes.groq_chat_service = orig_service

    assert res.status_code == 200
    assert called["count"] == 1
    assert res.json()["knowledge_base_status"] == "no_relevant_evidence"


def test_predict_symptom_cues_never_auto_reloads_unloaded_bioclip(monkeypatch):
    clf = BioCLIPPlantClassifier()
    assert clf.is_loaded is False

    def _forbid_load():
        raise AssertionError("predict_symptom_cues must never reload unloaded BioCLIP!")

    monkeypatch.setattr(clf, "load", _forbid_load)
    img = Image.new("RGB", (64, 64), (40, 120, 40))
    assert clf.predict_symptom_cues(img, top_k=3) == []
