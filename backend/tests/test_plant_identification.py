from io import BytesIO
import csv
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from starlette.datastructures import Headers, UploadFile

from app.ai_models.plant_classifier import (
    BasePlantClassifier,
    BioCLIPPlantClassifier,
    ClassificationOutput,
    build_prompts_for_entry,
    load_crop_catalog,
)
from app.main import app
from app.routes import plant_routes
from app.schemas.plant_schema import PlantPredictionCandidate
from app.services.plant_identification_service import PlantIdentificationService
from scripts.evaluate_bioclip import evaluate_dataset

client = TestClient(app)


def make_image_bytes(fmt: str = "PNG", size: tuple[int, int] = (224, 224)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", size, color=(34, 139, 34)).save(buf, format=fmt)
    return buf.getvalue()


def test_home_and_health_preserved():
    home_res = client.get("/")
    assert home_res.status_code == 200
    assert home_res.json() == {
        "message": "Welcome to KrishiMitra AI Backend!",
        "status": "Running successfully",
    }

    health_res = client.get("/health")
    assert health_res.status_code == 200
    assert health_res.json() == {"status": "healthy"}


def test_curated_catalog_has_all_32_indian_crops_and_organ_scoped_prompts():
    catalog = load_crop_catalog()
    assert len(catalog) == 32
    names = {entry.plant_name for entry in catalog}
    expected = {
        "Rice", "Wheat", "Maize", "Sorghum", "Pearl Millet",
        "Tomato", "Potato", "Chilli", "Brinjal", "Okra",
        "Onion", "Cabbage", "Cauliflower", "Chickpea", "Pigeon Pea",
        "Green Gram", "Black Gram", "Groundnut", "Cotton", "Sugarcane",
        "Tobacco", "Mustard", "Sunflower", "Mango", "Banana",
        "Papaya", "Guava", "Citrus", "Neem", "Tulsi",
        "Curry Leaf", "Coconut",
    }
    assert names == expected
    assert all(entry.scientific_name for entry in catalog)
    assert all(entry.taxonomic_lineage for entry in catalog)

    tomato = next(e for e in catalog if e.plant_name == "Tomato")
    leaf_prompts = build_prompts_for_entry(tomato, "leaf")
    assert "Solanum lycopersicum" in leaf_prompts["taxonomic"]
    assert "Tamatar" in leaf_prompts["common_alias"]
    assert "serrated leaflets" in leaf_prompts["organ_specific"]
    # Ensure leaf prompt does not leak fruit descriptions
    assert "tomato berry" not in leaf_prompts["organ_specific"]


def test_rejects_unsupported_extension():
    res = client.post(
        "/api/plant/identify",
        files={"file": ("notes.txt", b"hello world", "text/plain")},
    )
    assert res.status_code == 415
    assert res.json()["error_code"] == "UNSUPPORTED_FILE_EXTENSION"


def test_rejects_empty_file():
    res = client.post(
        "/api/plant/identify",
        files={"file": ("empty.jpg", b"", "image/jpeg")},
    )
    assert res.status_code == 400
    assert res.json()["error_code"] == "EMPTY_FILE"


def test_rejects_corrupted_image():
    res = client.post(
        "/api/plant/identify",
        files={"file": ("fake.jpg", b"not-a-valid-jpeg-payload", "image/jpeg")},
    )
    assert res.status_code == 400
    assert res.json()["error_code"] == "CORRUPTED_IMAGE"


def test_rejects_too_small_image():
    tiny_png = make_image_bytes(fmt="PNG", size=(32, 32))
    res = client.post(
        "/api/plant/identify",
        files={"file": ("tiny.png", tiny_png, "image/png")},
    )
    assert res.status_code == 422
    assert res.json()["error_code"] == "IMAGE_TOO_SMALL"


def test_model_not_ready_returns_503_when_model_unloaded():
    unloaded = BioCLIPPlantClassifier(model_id="hf-hub:nonexistent/bioclip-missing")
    assert unloaded.load() is False
    assert unloaded.is_loaded is False
    assert unloaded.load_error is not None

    original_classifier = plant_routes.plant_identification_service.classifier
    try:
        plant_routes.plant_identification_service.classifier = unloaded
        valid_jpeg = make_image_bytes(fmt="JPEG", size=(224, 224))
        res = client.post(
            "/api/plant/identify",
            files={"file": ("crop.jpg", valid_jpeg, "image/jpeg")},
            data={"plant_part": "leaf"},
        )
        assert res.status_code == 503
        body = res.json()
        assert body["status"] == "model_not_ready"
        assert body["error_code"] == "MODEL_NOT_READY"
        assert body["image_validated"] is True
        assert body["ready_for_disease_detection"] is False
        assert body["predicted_plant"] is None
        assert body["model_info"]["is_model_loaded"] is False
    finally:
        plant_routes.plant_identification_service.classifier = original_classifier


def test_bioclip_loads_once_caches_embeddings_and_exposes_scoring_details():
    with TestClient(app) as lifespan_client:
        classifier = plant_routes.plant_classifier
        # Lifespan startup must NOT eagerly load BioCLIP (preserves low-RAM startup).
        assert classifier.is_loaded is False

        sample_img = make_image_bytes(fmt="JPEG", size=(256, 256))
        res = lifespan_client.post(
            "/api/plant/identify",
            files={"file": ("sample_leaf.jpg", sample_img, "image/jpeg")},
            data={"plant_part": "leaf"},
        )
        assert res.status_code == 200
        assert classifier.is_loaded is True
        assert classifier.device_name == "cpu"
        assert classifier.catalog_size == 32
        assert len(classifier._text_embeddings_cache) == 6
        assert classifier._negative_anchor_embeddings is not None
        cached_leaf_tensor = classifier._text_embeddings_cache["leaf"]
        assert tuple(cached_leaf_tensor.shape[:2]) == (32, 3)

        body = res.json()
        assert body["status"] in ("identified", "low_confidence")
        assert body["predicted_plant"] is not None
        assert body["predicted_plant"]["scientific_name"]
        assert body["predicted_plant"]["similarity_score"] is not None
        assert body["predicted_plant"]["relative_softmax_score"] is not None
        assert set(body["predicted_plant"]["prompt_scores"].keys()) == {
            "taxonomic",
            "common_alias",
            "organ_specific",
        }
        assert len(body["alternative_predictions"]) == 2
        assert body["scoring_details"]["top1_similarity"] is not None
        assert body["scoring_details"]["top2_similarity"] is not None
        assert body["scoring_details"]["similarity_margin"] is not None
        assert body["scoring_details"]["max_negative_anchor_similarity"] is not None
        assert "not calibrated" in body["scoring_details"]["probability_calibration_notice"].lower()
        assert body["thresholds_applied"]["calibration_status"] == "experimental_uncalibrated"
        assert "experimental and uncalibrated" in body["threshold_note"].lower()
        # Cached tensor reused across requests
        assert classifier._text_embeddings_cache["leaf"] is cached_leaf_tensor


class _DiagnosticStubClassifier(BasePlantClassifier):
    def __init__(self, output: ClassificationOutput) -> None:
        self._output = output

    @property
    def model_name(self) -> str:
        return "test-diagnostic-stub"

    @property
    def model_version(self) -> str:
        return "1.0"

    @property
    def is_loaded(self) -> bool:
        return True

    def predict(self, image, plant_part="unknown", top_k=3):
        return self._output.candidates[:top_k]

    def predict_with_diagnostics(self, image, plant_part="unknown", top_k=3):
        return self._output


def _make_upload(name: str = "sample.png") -> UploadFile:
    return UploadFile(
        file=BytesIO(make_image_bytes("PNG", (128, 128))),
        filename=name,
        headers=Headers({"content-type": "image/png"}),
    )


@pytest.mark.anyio
async def test_small_similarity_margin_triggers_low_confidence_even_when_softmax_is_high():
    # Mirrors Test 2 scenario: Papaya (0.3200) vs Okra (0.2964) -> margin 0.0236, softmax 0.9002
    stub = _DiagnosticStubClassifier(
        ClassificationOutput(
            candidates=[
                PlantPredictionCandidate(
                    plant_name="Papaya",
                    scientific_name="Carica papaya",
                    confidence=0.9002,
                    similarity_score=0.3200,
                    relative_softmax_score=0.9002,
                ),
                PlantPredictionCandidate(
                    plant_name="Okra",
                    scientific_name="Abelmoschus esculentus",
                    confidence=0.0750,
                    similarity_score=0.2964,
                    relative_softmax_score=0.0750,
                ),
                PlantPredictionCandidate(
                    plant_name="Cotton",
                    scientific_name="Gossypium hirsutum",
                    confidence=0.0150,
                    similarity_score=0.2800,
                    relative_softmax_score=0.0150,
                ),
            ],
            top1_similarity=0.3200,
            top2_similarity=0.2964,
            similarity_margin=0.0236,
            softmax_scale=100.0,
            max_negative_similarity=0.2100,
            matched_negative_anchor="wild_weed_or_mixed_foliage",
        )
    )
    service = PlantIdentificationService(
        classifier=stub,
        confidence_threshold=0.70,
        min_raw_similarity=0.25,
        min_similarity_margin=0.03,
        negative_anchor_margin=0.01,
        enable_ooc_rejection=True,
    )
    result = await service.identify_plant(_make_upload(), plant_part="whole_plant")
    assert result.status == "low_confidence"
    assert result.ready_for_disease_detection is False
    assert "below_min_similarity_margin" in result.uncertainty_reasons
    assert result.low_confidence_guidance is not None


@pytest.mark.anyio
async def test_out_of_catalog_negative_anchor_rejects_non_crop_image():
    stub = _DiagnosticStubClassifier(
        ClassificationOutput(
            candidates=[
                PlantPredictionCandidate(
                    plant_name="Mustard",
                    scientific_name="Brassica juncea",
                    confidence=0.8200,
                    similarity_score=0.2700,
                    relative_softmax_score=0.8200,
                ),
                PlantPredictionCandidate(
                    plant_name="Sunflower",
                    scientific_name="Helianthus annuus",
                    confidence=0.1000,
                    similarity_score=0.2300,
                    relative_softmax_score=0.1000,
                ),
                PlantPredictionCandidate(
                    plant_name="Tomato",
                    scientific_name="Solanum lycopersicum",
                    confidence=0.0500,
                    similarity_score=0.2200,
                    relative_softmax_score=0.0500,
                ),
            ],
            top1_similarity=0.2700,
            top2_similarity=0.2300,
            similarity_margin=0.0400,
            softmax_scale=100.0,
            max_negative_similarity=0.2850,
            matched_negative_anchor="non_catalog_ornamental_plant",
        )
    )
    service = PlantIdentificationService(
        classifier=stub,
        confidence_threshold=0.70,
        min_raw_similarity=0.25,
        min_similarity_margin=0.03,
        negative_anchor_margin=0.01,
        enable_ooc_rejection=True,
    )
    result = await service.identify_plant(_make_upload(), plant_part="whole_plant")
    assert result.status == "low_confidence"
    assert result.ready_for_disease_detection is False
    assert result.scoring_details.out_of_catalog_suspected is True
    assert "out_of_catalog_or_background_anchor_matched" in result.uncertainty_reasons


@pytest.mark.anyio
async def test_min_raw_similarity_rejects_weak_match_and_env_thresholds_apply(monkeypatch):
    monkeypatch.setenv("PLANT_MIN_RAW_SIMILARITY", "0.35")
    monkeypatch.setenv("PLANT_MIN_SIMILARITY_MARGIN", "0.02")

    stub = _DiagnosticStubClassifier(
        ClassificationOutput(
            candidates=[
                PlantPredictionCandidate(
                    plant_name="Tomato",
                    scientific_name="Solanum lycopersicum",
                    confidence=0.85,
                    similarity_score=0.31,
                    relative_softmax_score=0.85,
                ),
                PlantPredictionCandidate(
                    plant_name="Potato",
                    scientific_name="Solanum tuberosum",
                    confidence=0.10,
                    similarity_score=0.26,
                    relative_softmax_score=0.10,
                ),
            ],
            top1_similarity=0.31,
            top2_similarity=0.26,
            similarity_margin=0.05,
            max_negative_similarity=0.15,
            matched_negative_anchor="blurry_or_unclear_photo",
        )
    )
    service = PlantIdentificationService(classifier=stub)
    assert service.min_raw_similarity == 0.35
    assert service.min_similarity_margin == 0.02
    result = await service.identify_plant(_make_upload(), plant_part="leaf")
    assert result.status == "low_confidence"
    assert result.ready_for_disease_detection is False
    assert "below_min_raw_similarity" in result.uncertainty_reasons


@pytest.mark.anyio
async def test_evaluation_script_computes_accuracy_confusion_margins_far_and_frr(tmp_path: Path):
    tomato_dir = tmp_path / "Tomato"
    rice_dir = tmp_path / "Rice"
    ooc_dir = tmp_path / "out_of_catalog"
    tomato_dir.mkdir()
    rice_dir.mkdir()
    ooc_dir.mkdir()

    def make_colored_png(rgb: tuple[int, int, int]) -> bytes:
        buf = BytesIO()
        Image.new("RGB", (128, 128), color=rgb).save(buf, format="PNG")
        return buf.getvalue()

    (tomato_dir / "t1.png").write_bytes(make_colored_png((200, 20, 20)))
    (rice_dir / "r1.png").write_bytes(make_colored_png((10, 200, 10)))
    (ooc_dir / "w1.png").write_bytes(make_colored_png((50, 50, 50)))

    class _ColorStubClassifier(BasePlantClassifier):
        @property
        def model_name(self) -> str:
            return "color-stub"

        @property
        def model_version(self) -> str:
            return "1.0"

        @property
        def is_loaded(self) -> bool:
            return True

        def predict(self, image, plant_part="unknown", top_k=3):
            return []

        def predict_with_diagnostics(self, image, plant_part="unknown", top_k=3):
            r, g, _ = image.getpixel((0, 0))
            if g > 150:
                # Rice image -> misclassified as Wheat, accepted (false accept)
                return ClassificationOutput(
                    candidates=[
                        PlantPredictionCandidate(plant_name="Wheat", confidence=0.82, similarity_score=0.33),
                        PlantPredictionCandidate(plant_name="Rice", confidence=0.12, similarity_score=0.28),
                    ],
                    top1_similarity=0.33,
                    top2_similarity=0.28,
                    similarity_margin=0.05,
                    max_negative_similarity=0.20,
                )
            if r > 150:
                # Tomato image -> correct top-1, low margin -> false reject
                return ClassificationOutput(
                    candidates=[
                        PlantPredictionCandidate(plant_name="Tomato", confidence=0.75, similarity_score=0.30),
                        PlantPredictionCandidate(plant_name="Potato", confidence=0.20, similarity_score=0.285),
                    ],
                    top1_similarity=0.30,
                    top2_similarity=0.285,
                    similarity_margin=0.015,
                    max_negative_similarity=0.18,
                )
            # OOC image -> rejected via negative anchor
            return ClassificationOutput(
                candidates=[
                    PlantPredictionCandidate(plant_name="Neem", confidence=0.78, similarity_score=0.26),
                    PlantPredictionCandidate(plant_name="Mango", confidence=0.15, similarity_score=0.22),
                ],
                top1_similarity=0.26,
                top2_similarity=0.22,
                similarity_margin=0.04,
                max_negative_similarity=0.29,
                matched_negative_anchor="wild_weed_or_mixed_foliage",
            )

    service = PlantIdentificationService(
        classifier=_ColorStubClassifier(),
        confidence_threshold=0.70,
        min_raw_similarity=0.25,
        min_similarity_margin=0.03,
        negative_anchor_margin=0.01,
    )
    csv_out = tmp_path / "details.csv"
    report = await evaluate_dataset(tmp_path, service, plant_part="leaf", output_csv=csv_out)
    assert report["counts"]["in_catalog_images"] == 2
    assert report["counts"]["out_of_catalog_images"] == 1
    assert report["metrics"]["top1_accuracy"] == 0.5
    assert report["metrics"]["top3_accuracy"] == 1.0
    assert report["metrics"]["false_acceptance_rate_wrong_species"] == 1.0
    assert report["metrics"]["false_acceptance_rate_out_of_catalog"] == 0.0
    assert report["metrics"]["false_rejection_rate_among_top1_correct"] == 1.0
    assert report["confusion_matrix"]["Rice"]["Wheat"] == 1
    assert report["confusion_matrix"]["Tomato"]["Tomato"] == 1
    assert report["similarity_margin_distribution"]["all_in_catalog"]["count"] == 2

    assert csv_out.exists()
    with csv_out.open("r", encoding="utf-8", newline="") as handle:
        csv_rows = list(csv.DictReader(handle))
    assert len(csv_rows) == 3
    by_name = {row["image_filename"]: row for row in csv_rows}
    assert by_name["r1.png"]["actual_crop"] == "Rice"
    assert by_name["r1.png"]["predicted_crop"] == "Wheat"
    assert by_name["r1.png"]["top2_crop"] == "Rice"
    assert by_name["r1.png"]["acceptance_status"] == "accepted"
    assert by_name["r1.png"]["classification_result"] == "incorrect"
    assert by_name["t1.png"]["acceptance_status"] == "rejected"
    assert "below_min_similarity_margin" in by_name["t1.png"]["rejection_reason"]
    assert by_name["t1.png"]["classification_result"] == "correct"
    assert by_name["w1.png"]["actual_crop"] == "out_of_catalog"
    assert by_name["w1.png"]["acceptance_status"] == "rejected"
    assert "out_of_catalog_or_background_anchor_matched" in by_name["w1.png"]["rejection_reason"]


def test_prompt_construction_for_all_plant_parts_without_contradictions():
    catalog = load_crop_catalog()
    tomato = next(e for e in catalog if e.plant_name == "Tomato")

    whole = build_prompts_for_entry(tomato, "whole_plant")
    assert whole["organ_specific"].startswith(
        "a field photograph of the entire Tomato (Solanum lycopersicum) plant"
    )
    assert "close-up" not in whole["organ_specific"].lower()
    assert "compound leaves" in whole["organ_specific"]

    leaf = build_prompts_for_entry(tomato, "leaf")
    assert leaf["organ_specific"].startswith(
        "a close-up photograph of the leaf of Tomato (Solanum lycopersicum)"
    )
    assert "serrated leaflets" in leaf["organ_specific"]
    assert "tomato berry" not in leaf["organ_specific"]

    fruit = build_prompts_for_entry(tomato, "fruit")
    assert fruit["organ_specific"].startswith(
        "a photograph of the fruit of Tomato (Solanum lycopersicum)"
    )
    assert "tomato berry" in fruit["organ_specific"]
    assert "serrated leaflets" not in fruit["organ_specific"]

    flower = build_prompts_for_entry(tomato, "flower")
    assert flower["organ_specific"].startswith(
        "a photograph of the flower of Tomato (Solanum lycopersicum)"
    )
    assert "star-shaped flower" in flower["organ_specific"]

    unknown = build_prompts_for_entry(tomato, "unknown")
    assert "Tomato" in unknown["organ_specific"]
    assert "Solanum lycopersicum" in unknown["organ_specific"]
    for forbidden in ("close-up", "entire", "leaf", "fruit", "flower", "stem"):
        assert forbidden not in unknown["organ_specific"].lower()

    # Taxonomic and common_alias prompts preserved across plant_part hints
    for mode_prompts in (whole, leaf, fruit, flower, unknown):
        assert mode_prompts["taxonomic"] == whole["taxonomic"]
        assert mode_prompts["common_alias"] == whole["common_alias"]

    # Check across the entire 32-crop catalog for any whole_plant / unknown contradictions
    for entry in catalog:
        whole_prompt = build_prompts_for_entry(entry, "whole_plant")["organ_specific"].lower()
        assert "close-up" not in whole_prompt
        unknown_prompt = build_prompts_for_entry(entry, "unknown")["organ_specific"].lower()
        assert "close-up" not in unknown_prompt


@pytest.mark.anyio
async def test_tomato_0301_similarity_0023_margin_908_softmax_passes_updated_gate(monkeypatch):
    monkeypatch.delenv("PLANT_CONFIDENCE_THRESHOLD", raising=False)
    monkeypatch.delenv("PLANT_MIN_RAW_SIMILARITY", raising=False)
    monkeypatch.delenv("PLANT_MIN_SIMILARITY_MARGIN", raising=False)
    monkeypatch.delenv("PLANT_NEGATIVE_ANCHOR_MARGIN", raising=False)

    stub = _DiagnosticStubClassifier(
        ClassificationOutput(
            candidates=[
                PlantPredictionCandidate(
                    plant_name="Tomato",
                    scientific_name="Solanum lycopersicum",
                    confidence=0.9080,
                    similarity_score=0.3010,
                    relative_softmax_score=0.9080,
                ),
                PlantPredictionCandidate(
                    plant_name="Potato",
                    scientific_name="Solanum tuberosum",
                    confidence=0.0750,
                    similarity_score=0.2780,
                    relative_softmax_score=0.0750,
                ),
                PlantPredictionCandidate(
                    plant_name="Chilli",
                    scientific_name="Capsicum annuum",
                    confidence=0.0100,
                    similarity_score=0.2540,
                    relative_softmax_score=0.0100,
                ),
            ],
            top1_similarity=0.3010,
            top2_similarity=0.2780,
            similarity_margin=0.0230,
            softmax_scale=100.0,
            max_negative_similarity=0.1250,
            matched_negative_anchor="wild_weed_or_mixed_foliage",
        )
    )
    service = PlantIdentificationService(classifier=stub)
    assert service.min_similarity_margin == 0.02
    result = await service.identify_plant(_make_upload(), plant_part="leaf")
    assert result.status == "identified"
    assert result.ready_for_disease_detection is True
    assert result.predicted_plant.plant_name == "Tomato"
    assert result.uncertainty_reasons == []


@pytest.mark.anyio
async def test_wrong_species_wheat_rice_0012_margin_still_rejected(monkeypatch):
    monkeypatch.delenv("PLANT_MIN_SIMILARITY_MARGIN", raising=False)

    stub = _DiagnosticStubClassifier(
        ClassificationOutput(
            candidates=[
                PlantPredictionCandidate(
                    plant_name="Rice",
                    scientific_name="Oryza sativa",
                    confidence=0.7678,
                    similarity_score=0.2689,
                    relative_softmax_score=0.7678,
                ),
                PlantPredictionCandidate(
                    plant_name="Wheat",
                    scientific_name="Triticum aestivum",
                    confidence=0.2100,
                    similarity_score=0.2569,
                    relative_softmax_score=0.2100,
                ),
            ],
            top1_similarity=0.2689,
            top2_similarity=0.2569,
            similarity_margin=0.0120,
            softmax_scale=100.0,
            max_negative_similarity=0.1709,
            matched_negative_anchor="wild_weed_or_mixed_foliage",
        )
    )
    service = PlantIdentificationService(classifier=stub)
    result = await service.identify_plant(_make_upload(), plant_part="whole_plant")
    assert result.status == "low_confidence"
    assert result.ready_for_disease_detection is False
    assert "below_min_similarity_margin" in result.uncertainty_reasons


@pytest.mark.anyio
async def test_out_of_catalog_image_rejected_under_002_margin_gate(monkeypatch):
    monkeypatch.delenv("PLANT_MIN_SIMILARITY_MARGIN", raising=False)

    stub = _DiagnosticStubClassifier(
        ClassificationOutput(
            candidates=[
                PlantPredictionCandidate(
                    plant_name="Tomato",
                    scientific_name="Solanum lycopersicum",
                    confidence=0.8800,
                    similarity_score=0.2600,
                    relative_softmax_score=0.8800,
                ),
                PlantPredictionCandidate(
                    plant_name="Potato",
                    scientific_name="Solanum tuberosum",
                    confidence=0.0900,
                    similarity_score=0.2150,
                    relative_softmax_score=0.0900,
                ),
            ],
            top1_similarity=0.2600,
            top2_similarity=0.2150,
            similarity_margin=0.0450,
            softmax_scale=100.0,
            max_negative_similarity=0.2750,
            matched_negative_anchor="non_catalog_ornamental_plant",
        )
    )
    service = PlantIdentificationService(classifier=stub)
    result = await service.identify_plant(_make_upload(), plant_part="whole_plant")
    assert result.status == "low_confidence"
    assert result.ready_for_disease_detection is False
    assert result.scoring_details.out_of_catalog_suspected is True
    assert "out_of_catalog_or_background_anchor_matched" in result.uncertainty_reasons

