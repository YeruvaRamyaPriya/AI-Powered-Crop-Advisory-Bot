import time
from typing import Literal, Optional

from fastapi import APIRouter, File, Form, UploadFile
from fastapi.responses import JSONResponse

from app.ai_models.disease_classifier import (
    DiseaseModelNotReadyError,
    TorchvisionDiseaseClassifier,
)
from app.ai_models.plant_classifier import ModelNotIntegratedError
from app.routes.chat_routes import groq_chat_service
from app.routes.plant_routes import plant_identification_service
from app.runtime_config import is_low_memory_mode
from app.schemas.disease_schema import (
    DiseaseDetectResponse,
    DiseaseErrorResponse,
    DiseaseModelNotReadyResponse,
    SupportedCropsResponse,
)
from app.schemas.plant_schema import PlantModelNotReadyResponse, PlantPartHint
from app.services.disease_detection_service import DiseaseDetectionService
from app.services.image_validation_service import ImageValidationError
from app.services.metrics_service import get_model_mode_label, metrics_registry
from app.services.weather_service import WeatherService

_DISEASE_STATUS_TO_METRIC = {
    "healthy_detected": "healthy",
    "detected": "diseased",
    "uncertain_disease": "uncertain",
    "plant_identification_uncertain": "plant_uncertain",
    "unsupported_crop": "unsupported_crop",
    "model_not_ready": "model_not_ready",
}

router = APIRouter(prefix="/api/disease", tags=["Plant Disease Detection"])


def _build_default_disease_classifier():
    if is_low_memory_mode():
        from app.ai_models.lightweight_disease_classifier import LightweightONNXDiseaseClassifier

        return LightweightONNXDiseaseClassifier()
    return TorchvisionDiseaseClassifier()


# Shared singletons loaded lazily on first request (ONNX INT8 in LOW_MEMORY_MODE, EfficientNet locally).
disease_classifier = _build_default_disease_classifier()
weather_service = WeatherService()
disease_detection_service = DiseaseDetectionService(
    plant_identification_service=plant_identification_service,
    disease_classifier=disease_classifier,
    chat_service=groq_chat_service,
    weather_service=weather_service,
)


@router.get(
    "/supported-crops",
    response_model=SupportedCropsResponse,
    summary="List crops and disease classes supported by the loaded disease classifier",
)
def get_supported_crops():
    return disease_detection_service.get_supported_crops_info()


@router.post(
    "/detect",
    response_model=DiseaseDetectResponse,
    responses={
        400: {"model": DiseaseErrorResponse, "description": "Empty, malformed, or corrupted image"},
        413: {"model": DiseaseErrorResponse, "description": "Image exceeds maximum allowed size"},
        415: {"model": DiseaseErrorResponse, "description": "Unsupported image format or MIME type"},
        422: {"model": DiseaseErrorResponse, "description": "Image resolution too small or invalid input"},
        503: {
            "model": DiseaseModelNotReadyResponse,
            "description": "BioCLIP or disease model weights failed to load or are not ready",
        },
    },
    summary="Run two-stage BioCLIP plant verification and crop-conditioned disease detection",
    description=(
        "Validates the uploaded image, runs BioCLIP species identification first, confirms "
        "ready_for_disease_detection is true, restricts disease classification strictly to the "
        "verified crop's trained classes, and provides structured multilingual preventive guidance."
    ),
)
async def detect_plant_disease(
    file: UploadFile = File(..., description="Plant photograph (JPEG, PNG, or WEBP, max 10 MB)"),
    additional_files: list[UploadFile] = File(
        default=[],
        description="Optional additional photographs of the same plant (whole plant + leaf)",
    ),
    plant_part: PlantPartHint = Form("unknown"),
    language: Literal["en", "hi", "te"] = Form("en"),
    include_guidance: bool = Form(True),
    explain_with_ai: bool = Form(False),
    location_name: Optional[str] = Form(None, description="Optional farmer location name for Section 5 weather observations"),
    latitude: Optional[float] = Form(None, description="Optional latitude (-90..90) for local weather lookup"),
    longitude: Optional[float] = Form(None, description="Optional longitude (-180..180) for local weather lookup"),
    farmer_confirmed_crop: Optional[str] = Form(
        None,
        description="Optional farmer-confirmed crop when BioCLIP identification was uncertain (strictly labeled farmer_confirmed, never overrides Stage-2 OOD gates)",
    ),
    observed_symptoms: Optional[str] = Form(
        None,
        description="Optional farmer-observed symptom notes (e.g., 'white powdery spots on leaf') used to refine advisory",
    ),
):
    start = time.perf_counter()
    model_mode = get_model_mode_label(disease_detection_service.disease_classifier)
    try:
        result = await disease_detection_service.detect_disease(
            file=file,
            plant_part=plant_part,
            language=language,
            include_guidance=include_guidance,
            explain_with_ai=explain_with_ai,
            location_name=location_name,
            latitude=latitude,
            longitude=longitude,
            additional_files=additional_files,
            farmer_confirmed_crop=farmer_confirmed_crop,
            observed_symptoms=observed_symptoms,
        )
        metrics_registry.record_disease_detection(
            outcome=_DISEASE_STATUS_TO_METRIC.get(result.status, "error"),
            model_mode=model_mode,
            duration_seconds=time.perf_counter() - start,
        )
        return result
    except ImageValidationError as exc:
        metrics_registry.record_disease_detection(
            outcome="invalid_image",
            model_mode=model_mode,
            duration_seconds=time.perf_counter() - start,
        )
        return JSONResponse(
            status_code=exc.status_code,
            content=DiseaseErrorResponse(
                error_code=exc.error_code,
                message=exc.message,
                detail=exc.detail,
            ).model_dump(),
        )
    except ModelNotIntegratedError as exc:
        metrics_registry.record_disease_detection(
            outcome="model_not_ready",
            model_mode=model_mode,
            duration_seconds=time.perf_counter() - start,
        )
        return JSONResponse(
            status_code=503,
            content=PlantModelNotReadyResponse(
                message=exc.message,
                plant_part_hint=plant_part,
                image_metadata=exc.image_metadata,
                model_info=exc.model_info,
            ).model_dump(),
        )
    except DiseaseModelNotReadyError as exc:
        metrics_registry.record_disease_detection(
            outcome="model_not_ready",
            model_mode=model_mode,
            duration_seconds=time.perf_counter() - start,
        )
        return JSONResponse(
            status_code=503,
            content=DiseaseModelNotReadyResponse(
                message=exc.message,
                identified_crop=exc.identified_crop,
                image_metadata=exc.image_metadata,
                plant_identification=exc.plant_identification,
                model_info=exc.model_info,
            ).model_dump(),
        )
    except Exception as exc:
        metrics_registry.record_disease_detection(
            outcome="error",
            model_mode=model_mode,
            duration_seconds=time.perf_counter() - start,
        )
        return JSONResponse(
            status_code=500,
            content=DiseaseErrorResponse(
                error_code="DISEASE_DETECTION_INTERNAL_ERROR",
                message="An unexpected error occurred while processing plant disease detection.",
                detail=str(exc),
            ).model_dump(),
        )
