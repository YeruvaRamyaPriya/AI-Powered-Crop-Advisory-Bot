from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient
from PIL import Image
import pytest

from app.ai_models.disease_classifier import (
    BaseDiseaseClassifier,
    DiseaseClassificationOutput,
    TorchvisionDiseaseClassifier,
    UnsupportedCropForDiseaseError,
)
from app.ai_models.plant_classifier import BasePlantClassifier, ClassificationOutput
from app.main import app
from app.routes import disease_routes, knowledge_routes
from app.schemas.disease_schema import DiseaseCandidate, DiseaseModelInfo
from app.schemas.plant_schema import ModelMetadata, PlantPredictionCandidate
from app.services.disease_detection_service import DiseaseDetectionService
from app.services.groq_service import GroqChatService
from app.services.plant_identification_service import PlantIdentificationService
from app.services.weather_service import WeatherService

client = TestClient(app)


def _make_image_bytes(fmt: str = "JPEG", size: tuple[int, int] = (224, 224)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", size, color=(40, 130, 45)).save(buf, format=fmt)
    return buf.getvalue()


class _StubPlantClassifier(BasePlantClassifier):
    def __init__(self, crop_name: str = "Tomato", confident: bool = True, loaded: bool = True) -> None:
        self._crop_name = crop_name
        self._confident = confident
        self._loaded = loaded

    @property
    def model_name(self) -> str:
        return "stub-bioclip"

    @property
    def model_version(self) -> str:
        return "test"

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load(self) -> bool:
        return self._loaded

    def predict(self, image: Image.Image, plant_part: str = "unknown", top_k: int = 3):
        return self.predict_with_diagnostics(image=image, plant_part=plant_part, top_k=top_k).candidates

    def get_model_info(self) -> ModelMetadata:
        return ModelMetadata(
            is_model_loaded=self._loaded,
            model_name="stub-bioclip",
            model_version="test",
            device="cpu",
            catalog_size=32,
        )

    def predict_with_diagnostics(self, image: Image.Image, plant_part: str = "unknown", top_k: int = 3) -> ClassificationOutput:
        if self._confident:
            return ClassificationOutput(
                candidates=[
                    PlantPredictionCandidate(plant_name=self._crop_name, scientific_name="Stub sp.", confidence=0.92, similarity_score=0.35),
                    PlantPredictionCandidate(plant_name="Okra", scientific_name="Abelmoschus esculentus", confidence=0.05, similarity_score=0.25),
                    PlantPredictionCandidate(plant_name="Brinjal", scientific_name="Solanum melongena", confidence=0.03, similarity_score=0.22),
                ],
                top1_similarity=0.35,
                top2_similarity=0.25,
                similarity_margin=0.10,
                max_negative_similarity=0.18,
                matched_negative_anchor="none",
            )
        return ClassificationOutput(
            candidates=[
                PlantPredictionCandidate(plant_name=self._crop_name, scientific_name="Stub sp.", confidence=0.40, similarity_score=0.22),
                PlantPredictionCandidate(plant_name="Potato", scientific_name="Solanum tuberosum", confidence=0.38, similarity_score=0.21),
                PlantPredictionCandidate(plant_name="Brinjal", scientific_name="Solanum melongena", confidence=0.22, similarity_score=0.19),
            ],
            top1_similarity=0.22,
            top2_similarity=0.21,
            similarity_margin=0.01,
            max_negative_similarity=0.23,
            matched_negative_anchor="wild_weed_or_mixed_foliage",
        )


class _StubDiseaseClassifier(BaseDiseaseClassifier):
    def __init__(
        self,
        loaded: bool = True,
        top1_conf: float = 0.88,
        top2_conf: float = 0.08,
        is_healthy: bool = False,
        is_ood: bool = False,
        crop_tier: str = "supported",
    ) -> None:
        self._loaded = loaded
        self._top1_conf = top1_conf
        self._top2_conf = top2_conf
        self._is_healthy = is_healthy
        self._is_ood = is_ood
        self._crop_tier = crop_tier
        self.calls: list[str] = []
        self._supported = ["Maize", "Potato", "Tomato"]

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def supported_crops(self) -> list[str]:
        return list(self._supported)

    def load(self) -> bool:
        return self._loaded

    def get_model_info(self) -> DiseaseModelInfo:
        return DiseaseModelInfo(
            is_model_loaded=self._loaded,
            model_version="plantvillage_v1",
            architecture="stub_efficientnet_b0",
            device="cpu",
            supported_crops=list(self._supported),
            class_count=17,
            load_error=None if self._loaded else "Checkpoint missing in test",
        )

    def get_classes_by_crop(self) -> dict[str, list[dict]]:
        return {
            "Tomato": [
                {"class_key": "Tomato___Early_blight", "disease_name": "Early Blight", "is_healthy": False},
                {"class_key": "Tomato___healthy", "disease_name": "Healthy", "is_healthy": True},
            ],
            "Potato": [
                {"class_key": "Potato___Late_blight", "disease_name": "Late Blight", "is_healthy": False},
                {"class_key": "Potato___healthy", "disease_name": "Healthy", "is_healthy": True},
            ],
            "Maize": [
                {"class_key": "Corn_(maize)___Common_rust_", "disease_name": "Common Rust", "is_healthy": False},
                {"class_key": "Corn_(maize)___healthy", "disease_name": "Healthy", "is_healthy": True},
            ],
        }

    def resolve_supported_crop(self, crop_name: str):
        mapping = {c.lower(): c for c in self._supported}
        return mapping.get((crop_name or "").strip().lower())

    def predict_for_crop(self, image: Image.Image, crop_name: str, top_k: int = 3) -> DiseaseClassificationOutput:
        self.calls.append(crop_name)
        canon = self.resolve_supported_crop(crop_name)
        if canon is None:
            raise UnsupportedCropForDiseaseError(crop_name, self._supported)
        d_name = "Healthy" if self._is_healthy else ("Early Blight" if canon == "Tomato" else "Late Blight")
        c_key = f"{canon}___{'healthy' if self._is_healthy else 'Early_blight'}"
        margin = round(self._top1_conf - self._top2_conf, 4)
        return DiseaseClassificationOutput(
            crop=canon,
            candidates=[
                DiseaseCandidate(class_key=c_key, crop=canon, disease_name=d_name, is_healthy=self._is_healthy, confidence=self._top1_conf),
                DiseaseCandidate(class_key=f"{canon}___Late_blight", crop=canon, disease_name="Late Blight", is_healthy=False, confidence=self._top2_conf),
            ],
            top1_confidence=self._top1_conf,
            top2_confidence=self._top2_conf,
            probability_margin=margin,
            calibration_temperature=0.75,
            ood_similarity=0.18 if self._is_ood else 0.72,
            ood_threshold=0.45,
            is_out_of_distribution=self._is_ood,
            crop_support_tier=self._crop_tier,
        )


def test_supported_crops_endpoint_registered():
    res = client.get("/api/disease/supported-crops")
    assert res.status_code == 200
    body = res.json()
    assert "model_info" in body
    assert "classes_by_crop" in body


def test_disease_endpoint_rejects_invalid_empty_and_corrupted_images():
    r_ext = client.post(
        "/api/disease/detect",
        files={"file": ("leaf.txt", b"not an image", "text/plain")},
    )
    assert r_ext.status_code == 415
    assert r_ext.json()["error_code"] == "UNSUPPORTED_FILE_EXTENSION"

    r_empty = client.post(
        "/api/disease/detect",
        files={"file": ("empty.jpg", b"", "image/jpeg")},
    )
    assert r_empty.status_code == 400
    assert r_empty.json()["error_code"] == "EMPTY_FILE"

    r_corrupt = client.post(
        "/api/disease/detect",
        files={"file": ("corrupt.jpg", b"broken-jpeg-payload", "image/jpeg")},
    )
    assert r_corrupt.status_code == 400
    assert r_corrupt.json()["error_code"] == "CORRUPTED_IMAGE"


def test_low_confidence_bioclip_blocks_disease_detection():
    orig_svc = disease_routes.disease_detection_service
    stub_dis = _StubDiseaseClassifier()
    disease_routes.disease_detection_service = DiseaseDetectionService(
        plant_identification_service=PlantIdentificationService(_StubPlantClassifier("Tomato", confident=False)),
        disease_classifier=stub_dis,
        retrieval_service=knowledge_routes.knowledge_retrieval_service,
    )
    try:
        res = client.post(
            "/api/disease/detect",
            files={"file": ("uncertain.jpg", _make_image_bytes(), "image/jpeg")},
            data={"plant_part": "leaf"},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "plant_identification_uncertain"
        assert body["disease_detection_executed"] is False
        assert body["predicted_disease"] is None
        assert body["plant_identification"]["ready_for_disease_detection"] is False
        assert len(stub_dis.calls) == 0
    finally:
        disease_routes.disease_detection_service = orig_svc



def test_unsupported_crop_is_rejected_safely_with_crop_specific_rag():
    orig_svc = disease_routes.disease_detection_service
    stub_dis = _StubDiseaseClassifier()
    disease_routes.disease_detection_service = DiseaseDetectionService(
        plant_identification_service=PlantIdentificationService(_StubPlantClassifier("Rice", confident=True)),
        disease_classifier=stub_dis,
        retrieval_service=knowledge_routes.knowledge_retrieval_service,
    )
    try:
        res = client.post(
            "/api/disease/detect",
            files={"file": ("rice_leaf.jpg", _make_image_bytes(), "image/jpeg")},
            data={"plant_part": "leaf"},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "unsupported_crop"
        assert body["identified_crop"] == "Rice"
        assert body["supported_for_disease_detection"] is False
        assert body["disease_detection_executed"] is False
        assert body["predicted_disease"] is None
        assert "crop_not_supported_by_disease_model" in body["uncertainty_reasons"]
        # RAG must still serve Rice documentation only, never Tomato/Potato/Maize
        ag = body["agricultural_guidance"]
        if ag["rag_grounded"]:
            assert all("Rice" in s["document_title"] for s in ag["sources"])
    finally:
        disease_routes.disease_detection_service = orig_svc



def test_supported_crop_prediction_rag_and_optional_groq(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "dummy-test-key")
    captured = []

    class _MockCompletions:
        async def create(self, **kwargs):
            captured.append(kwargs["messages"][1]["content"])
            return SimpleNamespace(
                model="llama-3.3-70b-versatile",
                choices=[SimpleNamespace(message=SimpleNamespace(content="Non-chemical preventive Tomato guidance grounded in NIPHM."))],
            )

    orig_svc = disease_routes.disease_detection_service
    stub_dis = _StubDiseaseClassifier(top1_conf=0.91, top2_conf=0.06, is_healthy=False)
    mock_chat = GroqChatService(
        client_factory=lambda _k: SimpleNamespace(chat=SimpleNamespace(completions=_MockCompletions())),
        retrieval_service=knowledge_routes.knowledge_retrieval_service,
    )
    disease_routes.disease_detection_service = DiseaseDetectionService(
        plant_identification_service=PlantIdentificationService(_StubPlantClassifier("Tomato", confident=True)),
        disease_classifier=stub_dis,
        retrieval_service=knowledge_routes.knowledge_retrieval_service,
        chat_service=mock_chat,
    )
    try:
        res = client.post(
            "/api/disease/detect",
            files={"file": ("tomato_blight.jpg", _make_image_bytes(), "image/jpeg")},
            data={"plant_part": "leaf", "include_guidance": "true", "explain_with_ai": "true", "language": "en"},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "detected"
        assert body["disease_detection_executed"] is True
        assert body["identified_crop"] == "Tomato"
        assert body["predicted_disease"]["crop"] == "Tomato"
        assert body["predicted_disease"]["disease_name"] == "Early Blight"
        ag = body["agricultural_guidance"]
        assert ag["rag_grounded"] is True
        assert ag["ai_explanation_used"] is True
        assert len(ag["sources"]) >= 1
        assert all("Tomato" in s["document_title"] for s in ag["sources"])
        assert "Do NOT invent pesticides" in captured[-1]
    finally:
        disease_routes.disease_detection_service = orig_svc



def test_uncertain_disease_and_model_not_ready_handling():
    orig_svc = disease_routes.disease_detection_service
    try:
        # 1. Low confidence / narrow margin disease prediction
        disease_routes.disease_detection_service = DiseaseDetectionService(
            plant_identification_service=PlantIdentificationService(_StubPlantClassifier("Tomato", confident=True)),
            disease_classifier=_StubDiseaseClassifier(top1_conf=0.48, top2_conf=0.40),
            retrieval_service=knowledge_routes.knowledge_retrieval_service,
        )
        res_unc = client.post(
            "/api/disease/detect",
            files={"file": ("ambiguous.jpg", _make_image_bytes(), "image/jpeg")},
        )
        assert res_unc.status_code == 200
        b_unc = res_unc.json()
        assert b_unc["status"] == "uncertain_disease"
        assert "below_disease_confidence_threshold" in b_unc["uncertainty_reasons"]
        assert "below_disease_probability_margin" in b_unc["uncertainty_reasons"]
        assert "kvk" in b_unc["low_confidence_guidance"].lower()

        # 2. Healthy prediction
        disease_routes.disease_detection_service = DiseaseDetectionService(
            plant_identification_service=PlantIdentificationService(_StubPlantClassifier("Potato", confident=True)),
            disease_classifier=_StubDiseaseClassifier(top1_conf=0.95, top2_conf=0.03, is_healthy=True),
            retrieval_service=knowledge_routes.knowledge_retrieval_service,
        )
        res_hl = client.post(
            "/api/disease/detect",
            files={"file": ("healthy_potato.jpg", _make_image_bytes(), "image/jpeg")},
        )
        assert res_hl.status_code == 200
        assert res_hl.json()["status"] == "healthy_detected"

        # 3. Disease model weights missing -> HTTP 503
        disease_routes.disease_detection_service = DiseaseDetectionService(
            plant_identification_service=PlantIdentificationService(_StubPlantClassifier("Tomato", confident=True)),
            disease_classifier=_StubDiseaseClassifier(loaded=False),
            retrieval_service=knowledge_routes.knowledge_retrieval_service,
        )
        res_503 = client.post(
            "/api/disease/detect",
            files={"file": ("leaf.jpg", _make_image_bytes(), "image/jpeg")},
        )
        assert res_503.status_code == 503
        assert res_503.json()["error_code"] == "DISEASE_MODEL_NOT_READY"
    finally:
        disease_routes.disease_detection_service = orig_svc



def test_real_checkpoint_crop_isolation_if_trained():
    ckpt_path = Path("app/ai_models/disease_weights/disease_classifier.pt")
    meta_path = Path("app/ai_models/disease_weights/disease_metadata.json")
    if not ckpt_path.exists():
        pytest.skip("Trained disease checkpoint not yet saved in this workspace.")

    clf = TorchvisionDiseaseClassifier(checkpoint_path=ckpt_path, metadata_path=meta_path)
    assert clf.load() is True
    assert set(clf.supported_crops) == {"Maize", "Potato", "Tomato"}

    img = Image.new("RGB", (224, 224), color=(50, 140, 50))
    for crop in ["Tomato", "Potato", "Maize"]:
        out = clf.predict_for_crop(img, crop, top_k=10)
        assert len(out.candidates) >= 1
        assert all(c.crop == crop for c in out.candidates)
        assert abs(sum(c.confidence for c in out.candidates) - 1.0) < 0.02

    with pytest.raises(UnsupportedCropForDiseaseError):
        clf.predict_for_crop(img, "Rice")


def test_real_checkpoint_predicts_heldout_test_samples_and_grounds_rag():
    manifest_path = Path("dataset/disease_splits/split_manifest.json")
    ckpt_path = Path("app/ai_models/disease_weights/disease_classifier.pt")
    if not manifest_path.exists() or not ckpt_path.exists():
        pytest.skip("Disease split manifest or checkpoint not present in this environment.")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    test_rows = [r for r in manifest["plantvillage_splits"] if r["split"] == "test"]
    sample_targets = [
        ("Tomato", "Tomato___Early_blight", "Early Blight"),
        ("Potato", "Potato___Early_blight", "Early Blight"),
        ("Maize", "Corn_(maize)___Common_rust_", "Common Rust"),
    ]

    clf = TorchvisionDiseaseClassifier(checkpoint_path=ckpt_path, metadata_path=Path("app/ai_models/disease_weights/disease_metadata.json"))
    assert clf.load() is True
    orig_svc = disease_routes.disease_detection_service
    try:
        for crop_name, cls_key, expected_disease in sample_targets:
            samples = [r for r in test_rows if r["class_name"] == cls_key][:5]
            assert len(samples) == 5
            correct_count = 0
            for sample in samples:
                img_bytes = Path(sample["rel_path"]).read_bytes()
                disease_routes.disease_detection_service = DiseaseDetectionService(
                    plant_identification_service=PlantIdentificationService(_StubPlantClassifier(crop_name, confident=True)),
                    disease_classifier=clf,
                    retrieval_service=knowledge_routes.knowledge_retrieval_service,
                )
                res = client.post(
                    "/api/disease/detect",
                    files={"file": (Path(sample["rel_path"]).name, img_bytes, "image/jpeg")},
                    data={"plant_part": "leaf", "include_guidance": "true", "explain_with_ai": "false"},
                )
                assert res.status_code == 200
                body = res.json()
                assert body["disease_detection_executed"] is True
                assert body["identified_crop"] == crop_name
                assert body["predicted_disease"]["crop"] == crop_name
                assert all(c["crop"] == crop_name for c in body["alternative_diseases"])
                ag = body["agricultural_guidance"]
                assert ag["rag_grounded"] is True
                assert len(ag["sources"]) >= 1
                assert all(crop_name.lower() in s["document_title"].lower() for s in ag["sources"])
                if body["predicted_disease"]["disease_name"] == expected_disease:
                    correct_count += 1
            assert correct_count >= 4, f"Expected >=4/5 on held-out {cls_key}, got {correct_count}"
    finally:
        disease_routes.disease_detection_service = orig_svc



def test_phase5_multicrop_registry_isolation_and_calibration():
    ckpt_path = Path("app/ai_models/disease_weights/phase5_calibrated_classifier.pt")
    if not ckpt_path.exists():
        pytest.skip("Phase 5 calibrated checkpoint not present in workspace.")

    clf = TorchvisionDiseaseClassifier()
    assert clf.load() is True
    expected_supported = {"Black Gram", "Chilli", "Citrus", "Cotton", "Groundnut", "Sugarcane", "Tomato"}
    expected_experimental = {"Banana", "Guava", "Maize", "Onion", "Potato", "Rice", "Wheat"}
    expected_trained = expected_supported | expected_experimental

    assert set(clf.supported_crops) == expected_supported
    assert set(clf.experimental_crops) == expected_experimental
    assert set(clf.trained_crops) == expected_trained

    info = clf.get_model_info()
    assert info.head_type == "hierarchical"
    assert "T>=1.0" in (info.calibration_method or "")
    assert "domain_robust_hybrid" in (info.ood_method or "")
    assert info.class_count == 91
    assert set(info.supported_crops) == expected_supported
    assert set(info.experimental_crops) == expected_experimental
    assert len(info.unsupported_crops) == 18
    assert len(clf.get_classes_by_crop()) == 14

    res_ep = client.get("/api/disease/supported-crops")
    assert res_ep.status_code == 200
    ep_info = res_ep.json()["model_info"]
    assert set(ep_info["supported_crops"]) == expected_supported
    assert set(ep_info["experimental_crops"]) == expected_experimental
    assert len(ep_info["unsupported_crops"]) == 18

    img = Image.new("RGB", (224, 224), color=(50, 140, 50))
    for crop in sorted(expected_trained):
        out = clf.predict_for_crop(img, crop, top_k=20)
        assert len(out.candidates) >= 3
        assert all(c.crop == crop for c in out.candidates)
        assert abs(sum(c.confidence for c in out.candidates) - 1.0) < 0.02
        assert out.calibration_temperature >= 1.0
        assert out.ood_similarity is not None
        assert out.ood_threshold is not None
        assert out.logit_energy is not None
        assert out.ood_energy_threshold is not None
        assert out.crop_support_tier == ("supported" if crop in expected_supported else "experimental")

    for unsupported in ("Mango", "Papaya", "Neem", "Okra"):
        with pytest.raises(UnsupportedCropForDiseaseError):
            clf.predict_for_crop(img, unsupported)


def test_phase5_ood_uncertainty_and_unsupported_bioclip_crop():
    orig_svc = disease_routes.disease_detection_service
    try:
        # 1. Stub OOD image triggers uncertain_disease even when raw/calibrated top1 is high
        disease_routes.disease_detection_service = DiseaseDetectionService(
            plant_identification_service=PlantIdentificationService(_StubPlantClassifier("Tomato", confident=True)),
            disease_classifier=_StubDiseaseClassifier(top1_conf=0.92, top2_conf=0.05, is_ood=True),
            retrieval_service=knowledge_routes.knowledge_retrieval_service,
        )
        res = client.post(
            "/api/disease/detect",
            files={"file": ("ood_leaf.jpg", _make_image_bytes(), "image/jpeg")},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "uncertain_disease"
        assert body["is_out_of_distribution"] is True
        assert "out_of_distribution_image" in body["uncertainty_reasons"]
        assert "kvk" in body["low_confidence_guidance"].lower()

        # 2. Unsupported BioCLIP crop (Mango) + real non-leaf flat grey image OOD check against Phase 5.1 model
        ckpt_path = Path("app/ai_models/disease_weights/phase5_calibrated_classifier.pt")
        if ckpt_path.exists():
            clf = TorchvisionDiseaseClassifier()
            assert clf.load() is True
            disease_routes.disease_detection_service = DiseaseDetectionService(
                plant_identification_service=PlantIdentificationService(_StubPlantClassifier("Mango", confident=True)),
                disease_classifier=clf,
                retrieval_service=knowledge_routes.knowledge_retrieval_service,
            )
            res_unsup = client.post(
                "/api/disease/detect",
                files={"file": ("mango_leaf.jpg", _make_image_bytes(), "image/jpeg")},
                data={"include_guidance": "true"},
            )
            assert res_unsup.status_code == 200
            b_unsup = res_unsup.json()
            assert b_unsup["status"] == "unsupported_crop"
            assert b_unsup["disease_detection_executed"] is False
            assert b_unsup["supported_for_disease_detection"] is False
            assert b_unsup["identified_crop"] == "Mango"

            # Blank grey non-leaf image submitted as Cotton must fail OOD/confidence gates cleanly
            disease_routes.disease_detection_service = DiseaseDetectionService(
                plant_identification_service=PlantIdentificationService(_StubPlantClassifier("Cotton", confident=True)),
                disease_classifier=clf,
                retrieval_service=knowledge_routes.knowledge_retrieval_service,
            )
            blank_buf = BytesIO()
            Image.new("RGB", (224, 224), color=(205, 205, 205)).save(blank_buf, format="JPEG")
            res_blank = client.post(
                "/api/disease/detect",
                files={"file": ("blank_wall.jpg", blank_buf.getvalue(), "image/jpeg")},
            )
            assert res_blank.status_code == 200
            assert res_blank.json()["status"] == "uncertain_disease"
    finally:
        disease_routes.disease_detection_service = orig_svc



def test_phase5_multicrop_heldout_images_and_rag_grounding():
    manifest_path = Path("dataset/multicrop_splits/split_manifest.json")
    ckpt_path = Path("app/ai_models/disease_weights/phase5_calibrated_classifier.pt")
    if not manifest_path.exists() or not ckpt_path.exists():
        pytest.skip("Phase 5 split manifest or calibrated checkpoint not present.")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    test_rows = [r for r in manifest["multicrop_splits"] if r["split"] == "test"]
    clf = TorchvisionDiseaseClassifier()
    assert clf.load() is True

    # Test ALL 14 trained crops (supported & experimental) end-to-end with crop-locked RAG grounding
    targets = [
        ("Banana", "Banana___Sigatoka_Leaf_Spot", "banana", False, "experimental"),
        ("Black Gram", "Black_Gram___Yellow_Mosaic_Virus", "black gram", False, "supported"),
        ("Chilli", "Chilli___Powdery_Mildew", "chill", False, "supported"),
        ("Citrus", "Citrus___Citrus_Canker", "citrus", False, "supported"),
        ("Cotton", "Cotton___Healthy", "cotton", True, "supported"),
        ("Groundnut", "Groundnut___Rust", "groundnut", False, "supported"),
        ("Guava", "Guava___Healthy", "guava", True, "experimental"),
        ("Maize", "Corn_(maize)___Common_rust_", "maize", False, "experimental"),
        ("Onion", "Onion___Healthy", "onion", True, "experimental"),
        ("Potato", "Potato___Late_blight", "potato", False, "experimental"),
        ("Rice", "Rice___Rice_Blast", "rice", False, "experimental"),
        ("Sugarcane", "Sugarcane___Smut", "sugarcane", False, "supported"),
        ("Tomato", "Tomato___Early_blight", "tomato", False, "supported"),
        ("Wheat", "Wheat___Stripe_Yellow_Rust", "wheat", False, "experimental"),
    ]

    orig_svc = disease_routes.disease_detection_service
    try:
        for crop_name, cls_key, rag_token, expect_healthy, expected_tier in targets:
            samples = [r for r in test_rows if r["class_key"] == cls_key][:1]
            assert len(samples) == 1
            disease_routes.disease_detection_service = DiseaseDetectionService(
                plant_identification_service=PlantIdentificationService(_StubPlantClassifier(crop_name, confident=True)),
                disease_classifier=clf,
                retrieval_service=knowledge_routes.knowledge_retrieval_service,
            )
            sample = samples[0]
            res = client.post(
                "/api/disease/detect",
                files={"file": (Path(sample["rel_path"]).name, Path(sample["rel_path"]).read_bytes(), "image/jpeg")},
                data={"plant_part": "leaf", "include_guidance": "true", "explain_with_ai": "false"},
            )
            assert res.status_code == 200
            body = res.json()
            assert body["disease_detection_executed"] is True
            assert body["identified_crop"] == crop_name
            assert body["crop_support_tier"] == expected_tier
            assert body["supported_for_disease_detection"] is (expected_tier == "supported")
            assert body["predicted_disease"]["crop"] == crop_name
            assert all(c["crop"] == crop_name for c in body["alternative_diseases"])
            assert body["calibration_temperature"] >= 1.0
            if expect_healthy and body["status"] != "uncertain_disease":
                assert body["status"] == "healthy_detected"
            ag = body["agricultural_guidance"]
            assert ag["rag_grounded"] is True, f"Expected RAG grounded guidance for {crop_name}"
            assert len(ag["sources"]) >= 1
            assert all(rag_token in s["document_title"].lower() for s in ag["sources"])
    finally:
        disease_routes.disease_detection_service = orig_svc




def test_experimental_tier_enforces_stricter_thresholds_and_structured_multilingual_guidance(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "dummy-test-key")
    captured_prompts: list[str] = []

    eight_section_json_te = json.dumps(
        {
            "observed_symptoms": "సింగిల్ ఫోటో ఆధారంగా పై ఆకుపై లక్షణాలు పరిశీలించబడ్డాయి (అదృశ్య వేరు/కాండం లక్షణాలు కనిపించవు). NIPHM ప్రకారం పాత ఆకులపై వలయాకార మచ్చలు ఉంటాయి.",
            "contributing_factors": "అధిక గాలి తేమ, అనుకూల ఉష్ణోగ్రత మరియు దెబ్బతిన్న పంట అవశేషాలు సంభావ్య కారకాలు కావచ్చు (ఖచ్చితమైన కారణం కాదు).",
            "preventive_measures": "పొలం పరిశుభ్రత, పంట మార్పిడి, సరైన దూరం, మురుగునీటి పారుదల మరియు నిరోధక టమాటా రకాలను ఎంచుకోండి.",
            "recommended_next_steps": "1. సోకిన ఆకులను గుర్తించండి. 2. తీవ్రంగా దెబ్బతిన్న ఆకులను తొలగించండి. 3. 3-5 రోజులు పర్యవేక్షించండి. 4. NIPHM జీవ/సాగు పద్ధతులు పాటించండి. 5. రసాయన మందులు KVK నిర్ధారణతోనే వాడండి.",
            "expert_consultation": "తెగులు తీవ్రంగా ఉంటే లేదా పొలంలో భిన్నంగా ఉంటే వెంటనే KVK అధికారిని సంప్రదించండి. ఇది ప్రయోగశాల పరీక్ష కాదు.",
        },
        ensure_ascii=False,
    )

    class _StructuredCompletions:
        async def create(self, **kwargs):
            captured_prompts.append(kwargs["messages"][1]["content"])
            return SimpleNamespace(
                model="llama-3.3-70b-versatile",
                choices=[SimpleNamespace(message=SimpleNamespace(content=eight_section_json_te))],
            )

    async def _mock_weather_fetch(url: str, params: dict) -> dict:
        if "geocoding" in url:
            return {"results": [{"name": "Guntur", "admin1": "Andhra Pradesh", "country": "India", "latitude": 16.3067, "longitude": 80.4365}]}
        return {
            "current": {
                "temperature_2m": 30.2,
                "relative_humidity_2m": 78,
                "precipitation": 1.4,
                "rain": 1.4,
                "wind_speed_10m": 8.5,
                "weather_code": 61,
                "time": "2026-12-26T09:00",
            }
        }

    orig_svc = disease_routes.disease_detection_service
    try:
        # 1. Confidence 0.65 passes for 'supported' tier (0.60), fails for 'experimental' tier (0.70); weather unavailable fallback
        disease_routes.disease_detection_service = DiseaseDetectionService(
            plant_identification_service=PlantIdentificationService(_StubPlantClassifier("Tomato", confident=True)),
            disease_classifier=_StubDiseaseClassifier(top1_conf=0.65, top2_conf=0.20, crop_tier="supported"),
            retrieval_service=knowledge_routes.knowledge_retrieval_service,
            weather_service=WeatherService(json_fetcher=lambda _u, _p: (_ for _ in ()).throw(RuntimeError("offline"))),
        )
        res_sup = client.post(
            "/api/disease/detect",
            files={"file": ("tomato_leaf.jpg", _make_image_bytes(), "image/jpeg")},
            data={"language": "hi", "include_guidance": "true", "explain_with_ai": "false", "location_name": "Guntur"},
        )
        assert res_sup.status_code == 200
        b_sup = res_sup.json()
        assert b_sup["status"] == "detected"
        assert b_sup["weather"]["available"] is False
        assert "Weather information unavailable" in b_sup["weather"]["message"]
        assert b_sup["agricultural_guidance"]["language"] == "hi"
        sec_hi = b_sup["agricultural_guidance"]["structured_sections"]
        assert sec_hi is not None and len(sec_hi) == 8
        assert "Weather information unavailable" in sec_hi["weather_observations"]
        assert len(b_sup["agricultural_guidance"]["sources"]) >= 1

        disease_routes.disease_detection_service = DiseaseDetectionService(
            plant_identification_service=PlantIdentificationService(_StubPlantClassifier("Potato", confident=True)),
            disease_classifier=_StubDiseaseClassifier(top1_conf=0.65, top2_conf=0.20, crop_tier="experimental"),
            retrieval_service=knowledge_routes.knowledge_retrieval_service,
        )
        res_exp = client.post(
            "/api/disease/detect",
            files={"file": ("potato_leaf.jpg", _make_image_bytes(), "image/jpeg")},
            data={"language": "en", "include_guidance": "true", "explain_with_ai": "false"},
        )
        assert res_exp.status_code == 200
        b_exp = res_exp.json()
        assert b_exp["status"] == "uncertain_disease"
        assert b_exp["crop_support_tier"] == "experimental"
        assert b_exp["confidence_threshold"] == 0.70
        assert "below_disease_confidence_threshold" in b_exp["uncertainty_reasons"]

        # 2. Groq structured 8-section generation in Telugu + live WeatherService readings
        mock_chat = GroqChatService(
            client_factory=lambda _k: SimpleNamespace(chat=SimpleNamespace(completions=_StructuredCompletions())),
            retrieval_service=knowledge_routes.knowledge_retrieval_service,
        )
        disease_routes.disease_detection_service = DiseaseDetectionService(
            plant_identification_service=PlantIdentificationService(_StubPlantClassifier("Tomato", confident=True)),
            disease_classifier=_StubDiseaseClassifier(top1_conf=0.91, top2_conf=0.05, crop_tier="supported"),
            retrieval_service=knowledge_routes.knowledge_retrieval_service,
            chat_service=mock_chat,
            weather_service=WeatherService(json_fetcher=_mock_weather_fetch),
        )
        res_te = client.post(
            "/api/disease/detect",
            files={"file": ("tomato_te.jpg", _make_image_bytes(), "image/jpeg")},
            data={"language": "te", "include_guidance": "true", "explain_with_ai": "true", "location_name": "Guntur, Andhra Pradesh"},
        )
        assert res_te.status_code == 200
        b_te = res_te.json()
        assert b_te["weather"]["available"] is True
        assert b_te["weather"]["temperature_c"] == 30.2
        assert b_te["weather"]["relative_humidity_pct"] == 78.0
        ag_te = b_te["agricultural_guidance"]
        assert ag_te["language"] == "te"
        assert ag_te["rag_grounded"] is True
        assert ag_te["ai_explanation_used"] is True
        sec = ag_te["structured_sections"]
        assert set(sec.keys()) == {
            "crop_name",
            "observed_symptoms",
            "possible_disease",
            "contributing_factors",
            "weather_observations",
            "preventive_measures",
            "recommended_next_steps",
            "expert_consultation",
        }
        assert "Tomato" in sec["crop_name"]
        assert "Early Blight" in sec["possible_disease"]
        assert "30.2°C" in sec["weather_observations"] and "78%" in sec["weather_observations"]
        assert "KVK" in sec["expert_consultation"]
        assert len(ag_te["sources"]) >= 1
        assert all("Tomato" in s["document_title"] for s in ag_te["sources"])
        assert "Do NOT invent pesticides" in captured_prompts[-1]

        # 3. Groq rate limit triggers safe localized 8-section fallback without failing diagnosis
        from groq import RateLimitError
        rate_chat = GroqChatService(
            client_factory=lambda _k: SimpleNamespace(
                chat=SimpleNamespace(
                    completions=SimpleNamespace(
                        create=lambda **kw: (_ for _ in ()).throw(
                            RateLimitError(
                                "rate limit",
                                response=SimpleNamespace(status_code=429, headers={}, request=None),
                                body=None,
                            )
                        )
                    )
                )
            ),
            retrieval_service=knowledge_routes.knowledge_retrieval_service,
        )
        disease_routes.disease_detection_service = DiseaseDetectionService(
            plant_identification_service=PlantIdentificationService(_StubPlantClassifier("Tomato", confident=True)),
            disease_classifier=_StubDiseaseClassifier(top1_conf=0.91, top2_conf=0.05),
            retrieval_service=knowledge_routes.knowledge_retrieval_service,
            chat_service=rate_chat,
        )
        res_rl = client.post(
            "/api/disease/detect",
            files={"file": ("tomato_rl.jpg", _make_image_bytes(), "image/jpeg")},
            data={"language": "hi", "include_guidance": "true", "explain_with_ai": "true"},
        )
        assert res_rl.status_code == 200
        ag_rl = res_rl.json()["agricultural_guidance"]
        assert ag_rl["ai_explanation_used"] is False
        assert ag_rl["structured_sections"] is not None and len(ag_rl["structured_sections"]) == 8

        # 4. Insufficient evidence fallback cleanly marks insufficient_evidence=True
        disease_routes.disease_detection_service = DiseaseDetectionService(
            plant_identification_service=PlantIdentificationService(_StubPlantClassifier("Tomato", confident=True)),
            disease_classifier=_StubDiseaseClassifier(top1_conf=0.91, top2_conf=0.05),
            retrieval_service=SimpleNamespace(
                search_knowledge=lambda q, top_k=5: SimpleNamespace(results=[])
            ),
        )
        res_no_ev = client.post(
            "/api/disease/detect",
            files={"file": ("tomato_no_ev.jpg", _make_image_bytes(), "image/jpeg")},
            data={"language": "en", "include_guidance": "true", "explain_with_ai": "false"},
        )
        assert res_no_ev.status_code == 200
        ag_no = res_no_ev.json()["agricultural_guidance"]
        assert ag_no["rag_grounded"] is False
        assert ag_no["insufficient_evidence"] is True
        assert ag_no["sources"] == []
    finally:
        disease_routes.disease_detection_service = orig_svc


def test_unsupported_and_uncertain_crop_tiers_and_wide_rag_pool():
    seen_top_k: list[int] = []

    class _RecordingRetriever:
        def search_knowledge(self, query: str, top_k: int = 5):
            seen_top_k.append(top_k)
            return SimpleNamespace(results=[])

    orig_svc = disease_routes.disease_detection_service
    try:
        # 1. Unsupported crop (Mango) must report crop_support_tier == "unsupported"
        disease_routes.disease_detection_service = DiseaseDetectionService(
            plant_identification_service=PlantIdentificationService(_StubPlantClassifier("Mango", confident=True)),
            disease_classifier=_StubDiseaseClassifier(top1_conf=0.90, top2_conf=0.05),
            retrieval_service=_RecordingRetriever(),
        )
        res_unsup = client.post(
            "/api/disease/detect",
            files={"file": ("mango_leaf.jpg", _make_image_bytes(), "image/jpeg")},
            data={"language": "en", "include_guidance": "true", "explain_with_ai": "false"},
        )
        assert res_unsup.status_code == 200
        b_unsup = res_unsup.json()
        assert b_unsup["status"] == "unsupported_crop"
        assert b_unsup["disease_detection_executed"] is False
        assert b_unsup["crop_support_tier"] == "unsupported"
        assert seen_top_k and seen_top_k[-1] >= 15

        # 2. Uncertain plant ID must not leak crop_support_tier="supported"
        disease_routes.disease_detection_service = DiseaseDetectionService(
            plant_identification_service=PlantIdentificationService(_StubPlantClassifier("Tomato", confident=False)),
            disease_classifier=_StubDiseaseClassifier(top1_conf=0.90, top2_conf=0.05),
            retrieval_service=_RecordingRetriever(),
        )
        res_unc = client.post(
            "/api/disease/detect",
            files={"file": ("blurry.jpg", _make_image_bytes(), "image/jpeg")},
            data={"language": "en", "include_guidance": "true", "explain_with_ai": "false"},
        )
        assert res_unc.status_code == 200
        b_unc = res_unc.json()
        assert b_unc["status"] == "plant_identification_uncertain"
        assert b_unc["disease_detection_executed"] is False
        assert b_unc["crop_support_tier"] != "supported"
        assert b_unc["agricultural_guidance"] is None

        # 3. Localized deterministic fallback must never invent chemical dosages in en/hi/te
        for lang_code in ("en", "hi", "te"):
            disease_routes.disease_detection_service = DiseaseDetectionService(
                plant_identification_service=PlantIdentificationService(_StubPlantClassifier("Tomato", confident=True)),
                disease_classifier=_StubDiseaseClassifier(top1_conf=0.92, top2_conf=0.04),
                retrieval_service=_RecordingRetriever(),
            )
            res_l = client.post(
                "/api/disease/detect",
                files={"file": (f"tomato_{lang_code}.jpg", _make_image_bytes(), "image/jpeg")},
                data={"language": lang_code, "include_guidance": "true", "explain_with_ai": "false"},
            )
            assert res_l.status_code == 200
            ag = res_l.json()["agricultural_guidance"]
            assert ag["language"] == lang_code
            assert ag["insufficient_evidence"] is True
            assert ag["structured_sections"] is not None
            assert len(ag["structured_sections"]) == 8
            assert "KVK" in ag["structured_sections"]["recommended_next_steps"]
            assert "KVK" in ag["structured_sections"]["expert_consultation"]
            assert "ml/l" not in ag["structured_sections"]["recommended_next_steps"].lower()
            assert "g/l" not in ag["structured_sections"]["recommended_next_steps"].lower()
    finally:
        disease_routes.disease_detection_service = orig_svc
