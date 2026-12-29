import base64
from io import BytesIO
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient
from PIL import Image
import pytest

from app.ai_models.disease_classifier import DiseaseModelNotReadyError
from app.ai_models.plant_classifier import ModelNotIntegratedError
from app.main import app
from app.schemas.disease_schema import DiseaseDetectResponse, DiseaseModelInfo
from app.schemas.plant_schema import (
    ImageMetadata,
    ModelMetadata,
    PlantIdentificationResponse,
)
from app.services.metrics_service import metrics_registry


def _basic_auth_header(username: str, password: str) -> dict[str, str]:
    token = base64.b64encode(f"{username}:{password}".encode("utf-8")).decode("ascii")
    return {"Authorization": f"Basic {token}"}


def _make_jpeg_bytes(color: tuple[int, int, int] = (40, 140, 50)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (64, 64), color=color).save(buf, format="JPEG")
    return buf.getvalue()


def _sample_image_metadata(filename: str) -> ImageMetadata:
    return ImageMetadata(
        filename=filename,
        content_type="image/jpeg",
        detected_format="JPEG",
        width=64,
        height=64,
        color_mode="RGB",
        file_size_bytes=512,
    )


@pytest.fixture(autouse=True)
def _reset_metrics():
    metrics_registry.reset()
    yield
    metrics_registry.reset()


@pytest.fixture
def client():
    return TestClient(app)


def test_metrics_returns_503_when_credentials_missing_or_blank(client, monkeypatch):
    monkeypatch.delenv("METRICS_USERNAME", raising=False)
    monkeypatch.delenv("METRICS_PASSWORD", raising=False)
    res = client.get("/metrics")
    assert res.status_code == 503
    assert res.json()["error"] == "metrics_not_configured"

    monkeypatch.setenv("METRICS_USERNAME", "prom")
    monkeypatch.setenv("METRICS_PASSWORD", "   ")
    res_blank = client.get("/metrics", headers=_basic_auth_header("prom", "   "))
    assert res_blank.status_code == 503
    assert res_blank.json()["error"] == "metrics_not_configured"


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Authorization": "Bearer some-token"},
        {"Authorization": "Basic !!!not-base64!!!"},
        {"Authorization": "Basic " + base64.b64encode(b"missing-colon").decode("ascii")},
        _basic_auth_header("wrong_user", "super-secret-pass"),
        _basic_auth_header("prom_reader", "wrong_pass"),
    ],
)
def test_metrics_rejects_invalid_basic_auth(client, monkeypatch, headers):
    monkeypatch.setenv("METRICS_USERNAME", "prom_reader")
    monkeypatch.setenv("METRICS_PASSWORD", "super-secret-pass")

    res = client.get("/metrics", headers=headers)
    assert res.status_code == 401
    assert res.headers.get("WWW-Authenticate") == 'Basic realm="KrishiMitra Metrics"'
    assert res.json()["error"] == "metrics_unauthorized"
    assert "super-secret-pass" not in res.text


def test_metrics_authorized_prometheus_format_and_process_gauges(client, monkeypatch):
    monkeypatch.setenv("METRICS_USERNAME", "prom_reader")
    monkeypatch.setenv("METRICS_PASSWORD", "super-secret-pass")
    monkeypatch.setenv("LOW_MEMORY_MODE", "true")

    res = client.get("/metrics", headers=_basic_auth_header("prom_reader", "super-secret-pass"))
    assert res.status_code == 200
    assert res.headers["content-type"].startswith("text/plain; version=0.0.4")
    assert res.headers.get("cache-control") == "no-store"

    body = res.text
    assert 'krishimitra_app_info{version="1.0.0"} 1' in body
    assert "krishimitra_low_memory_mode 1" in body
    assert "krishimitra_process_uptime_seconds " in body
    assert "krishimitra_process_cpu_seconds_total " in body
    assert "krishimitra_process_resident_memory_bytes " in body
    assert "krishimitra_http_requests_in_flight 0" in body
    assert "super-secret-pass" not in body
    assert "prom_reader" not in body


def test_http_metrics_track_counts_status_duration_and_low_cardinality_paths(client, monkeypatch):
    monkeypatch.setenv("METRICS_USERNAME", "prom_reader")
    monkeypatch.setenv("METRICS_PASSWORD", "super-secret-pass")

    assert client.get("/health").status_code == 200
    assert client.get("/health").status_code == 200
    assert client.get("/does/not/exist/user-12345").status_code == 404
    assert client.get("/does/not/exist/user-67890").status_code == 404
    # Route with path parameter should collapse to template instead of raw ID.
    assert client.delete("/api/farms/999991").status_code == 401
    assert client.delete("/api/farms/999992").status_code == 401

    res = client.get("/metrics", headers=_basic_auth_header("prom_reader", "super-secret-pass"))
    assert res.status_code == 200
    body = res.text

    assert 'krishimitra_http_requests_total{method="GET",path="/health",status="200"} 2' in body
    assert 'krishimitra_http_requests_total{method="GET",path="unmatched",status="404"} 2' in body
    assert 'krishimitra_http_requests_total{method="DELETE",path="/api/farms/{farm_id}",status="401"} 2' in body
    assert 'krishimitra_http_request_duration_seconds_count{method="GET",path="/health"} 2' in body
    assert 'krishimitra_http_request_duration_seconds_bucket{method="GET",path="/health",le="+Inf"} 2' in body

    # /metrics scrapes themselves and raw IDs must never appear.
    assert 'path="/metrics"' not in body
    assert "user-12345" not in body
    assert "user-67890" not in body
    assert "999991" not in body
    assert "999992" not in body


def _sample_plant_response(filename: str, status: str = "identified") -> PlantIdentificationResponse:
    return PlantIdentificationResponse(
        status=status,
        ready_for_disease_detection=(status == "identified"),
        confidence_threshold=0.5,
        image_metadata=_sample_image_metadata(filename),
        model_info=ModelMetadata(
            is_model_loaded=True,
            model_name="mobilenet_v3_small_onnx",
            model_version="v1",
            device="cpu",
            catalog_size=14,
        ),
        message=f"Mock plant response ({status}).",
    )


def _sample_disease_model_info() -> DiseaseModelInfo:
    return DiseaseModelInfo(
        is_model_loaded=False,
        model_version="v1",
        architecture="mobilenet_v3_small_onnx",
        device="cpu",
    )


def test_plant_identification_metrics_and_no_filename_leakage(client, monkeypatch):
    monkeypatch.setenv("METRICS_USERNAME", "prom_reader")
    monkeypatch.setenv("METRICS_PASSWORD", "super-secret-pass")

    secret_filename = "secret_farmer_leaf_999.jpg"
    img_bytes = _make_jpeg_bytes()

    with patch(
        "app.routes.plant_routes.plant_identification_service.identify_plant",
        new=AsyncMock(
            side_effect=[
                _sample_plant_response(secret_filename, "identified"),
                _sample_plant_response(secret_filename, "low_confidence"),
                ModelNotIntegratedError(
                    message="not ready",
                    image_metadata=_sample_image_metadata(secret_filename),
                    model_info=ModelMetadata(
                        is_model_loaded=False,
                        model_name="mock",
                        model_version="v1",
                    ),
                ),
            ]
        ),
    ):
        r1 = client.post(
            "/api/plant/identify",
            files={"file": (secret_filename, img_bytes, "image/jpeg")},
        )
        r2 = client.post(
            "/api/plant/identify",
            files={"file": (secret_filename, img_bytes, "image/jpeg")},
        )
        r3 = client.post(
            "/api/plant/identify",
            files={"file": (secret_filename, img_bytes, "image/jpeg")},
        )
    # Invalid empty file triggers ImageValidationError -> 400.
    r4 = client.post(
        "/api/plant/identify",
        files={"file": (secret_filename, b"", "image/jpeg")},
    )

    assert r1.status_code == 200
    assert r2.status_code == 200
    assert r3.status_code == 503
    assert r4.status_code == 400

    metrics_res = client.get("/metrics", headers=_basic_auth_header("prom_reader", "super-secret-pass"))
    body = metrics_res.text
    assert 'outcome="identified"' in body
    assert 'outcome="low_confidence"' in body
    assert 'outcome="model_not_ready"' in body
    assert 'outcome="invalid_image"' in body
    assert "krishimitra_plant_identification_duration_seconds_count" in body
    assert secret_filename not in body
    assert "secret_farmer_leaf_999" not in body


def test_disease_detection_metrics_outcomes_and_error_paths(client, monkeypatch):
    monkeypatch.setenv("METRICS_USERNAME", "prom_reader")
    monkeypatch.setenv("METRICS_PASSWORD", "super-secret-pass")

    secret_filename = "private_tomato_field_777.jpg"
    img_bytes = _make_jpeg_bytes()

    with patch(
        "app.routes.disease_routes.disease_detection_service.detect_disease",
        new=AsyncMock(
            side_effect=DiseaseModelNotReadyError(
                message="disease model missing",
                model_info=_sample_disease_model_info(),
                identified_crop="Tomato",
                image_metadata=_sample_image_metadata(secret_filename),
                plant_identification=_sample_plant_response(secret_filename, "identified"),
            )
        ),
    ):
        r_ready = client.post(
            "/api/disease/detect",
            files={"file": (secret_filename, img_bytes, "image/jpeg")},
        )

    r_invalid = client.post(
        "/api/disease/detect",
        files={"file": (secret_filename, b"", "image/jpeg")},
    )

    assert r_ready.status_code == 503
    assert r_invalid.status_code == 400

    # Verify all outcome category mappings via the registry directly.
    metrics_registry.record_disease_detection("healthy", "lightweight_onnx", 0.12)
    metrics_registry.record_disease_detection("diseased", "lightweight_onnx", 0.18)
    metrics_registry.record_disease_detection("uncertain", "lightweight_onnx", 0.25)
    metrics_registry.record_disease_detection("plant_uncertain", "lightweight_onnx", 0.09)
    metrics_registry.record_disease_detection("unsupported_crop", "lightweight_onnx", 0.07)

    metrics_res = client.get("/metrics", headers=_basic_auth_header("prom_reader", "super-secret-pass"))
    body = metrics_res.text

    assert 'krishimitra_disease_detections_total{outcome="healthy",model_mode="lightweight_onnx"} 1' in body
    assert 'krishimitra_disease_detections_total{outcome="diseased",model_mode="lightweight_onnx"} 1' in body
    assert 'krishimitra_disease_detections_total{outcome="uncertain",model_mode="lightweight_onnx"} 1' in body
    assert 'krishimitra_disease_detections_total{outcome="plant_uncertain",model_mode="lightweight_onnx"} 1' in body
    assert 'krishimitra_disease_detections_total{outcome="unsupported_crop",model_mode="lightweight_onnx"} 1' in body
    assert 'outcome="model_not_ready"' in body
    assert 'outcome="invalid_image"' in body
    assert 'krishimitra_diagnosis_outcomes_total{category="healthy"} 1' in body
    assert 'krishimitra_diagnosis_outcomes_total{category="diseased"} 1' in body
    assert 'krishimitra_diagnosis_outcomes_total{category="uncertain"} 2' in body
    assert 'krishimitra_diagnosis_outcomes_total{category="unsupported_crop"} 1' in body
    assert 'krishimitra_diagnosis_outcomes_total{category="error"} 2' in body
    assert "krishimitra_disease_detection_duration_seconds_count" in body
    assert secret_filename not in body
    assert "private_tomato_field_777" not in body


def test_real_route_plant_and_disease_success_metrics_under_low_memory_mode(client, monkeypatch):
    monkeypatch.setenv("METRICS_USERNAME", "prom_reader")
    monkeypatch.setenv("METRICS_PASSWORD", "super-secret-pass")
    monkeypatch.setenv("LOW_MEMORY_MODE", "true")

    meta = _sample_image_metadata("tomato_private_01.jpg")
    plant_ok = _sample_plant_response("tomato_private_01.jpg", "identified")
    plant_low = _sample_plant_response("tomato_private_01.jpg", "low_confidence")
    disease_healthy = DiseaseDetectResponse(
        status="healthy_detected",
        disease_detection_executed=True,
        identified_crop="Tomato",
        confidence_threshold=0.5,
        min_margin=0.1,
        image_metadata=meta,
        plant_identification=plant_ok,
        model_info=_sample_disease_model_info().model_copy(update={"is_model_loaded": True}),
        message="Healthy tomato detected.",
    )
    disease_detected = disease_healthy.model_copy(
        update={"status": "detected", "message": "Early blight detected."}
    )
    disease_uncertain = disease_healthy.model_copy(
        update={"status": "uncertain_disease", "message": "Disease uncertain."}
    )

    img_bytes = _make_jpeg_bytes()
    with patch(
        "app.routes.plant_routes.plant_identification_service.identify_plant",
        new=AsyncMock(side_effect=[plant_ok, plant_low]),
    ):
        assert client.post(
            "/api/plant/identify",
            files={"file": ("tomato_private_01.jpg", img_bytes, "image/jpeg")},
        ).status_code == 200
        assert client.post(
            "/api/plant/identify",
            files={"file": ("tomato_private_01.jpg", img_bytes, "image/jpeg")},
        ).status_code == 200

    with patch(
        "app.routes.disease_routes.disease_detection_service.detect_disease",
        new=AsyncMock(side_effect=[disease_healthy, disease_detected, disease_uncertain]),
    ):
        assert client.post(
            "/api/disease/detect",
            files={"file": ("tomato_private_01.jpg", img_bytes, "image/jpeg")},
        ).status_code == 200
        assert client.post(
            "/api/disease/detect",
            files={"file": ("tomato_private_01.jpg", img_bytes, "image/jpeg")},
        ).status_code == 200
        assert client.post(
            "/api/disease/detect",
            files={"file": ("tomato_private_01.jpg", img_bytes, "image/jpeg")},
        ).status_code == 200

    metrics_res = client.get("/metrics", headers=_basic_auth_header("prom_reader", "super-secret-pass"))
    body = metrics_res.text
    assert 'outcome="identified"' in body
    assert 'outcome="low_confidence"' in body
    assert 'krishimitra_diagnosis_outcomes_total{category="healthy"} 1' in body
    assert 'krishimitra_diagnosis_outcomes_total{category="diseased"} 1' in body
    assert 'krishimitra_diagnosis_outcomes_total{category="uncertain"} 1' in body
    assert "tomato_private_01.jpg" not in body
