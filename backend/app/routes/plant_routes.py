import time

from fastapi import APIRouter, File, Form, UploadFile
from fastapi.responses import JSONResponse

from app.ai_models.plant_classifier import BioCLIPPlantClassifier, ModelNotIntegratedError
from app.runtime_config import is_low_memory_mode
from app.schemas.plant_schema import (
    ErrorResponse,
    PlantIdentificationResponse,
    PlantModelNotReadyResponse,
    PlantPartHint,
)
from app.services.image_validation_service import ImageValidationError
from app.services.metrics_service import get_model_mode_label, metrics_registry
from app.services.plant_identification_service import PlantIdentificationService

router = APIRouter(prefix="/api/plant", tags=["Plant Identification"])


def _build_default_plant_classifier():
    if is_low_memory_mode():
        from app.ai_models.lightweight_plant_classifier import LightweightONNXPlantClassifier

        return LightweightONNXPlantClassifier()
    return BioCLIPPlantClassifier()


# Singleton classifier loaded lazily on first request (ONNX INT8 in LOW_MEMORY_MODE, BioCLIP locally).
plant_classifier = _build_default_plant_classifier()
plant_identification_service = PlantIdentificationService(classifier=plant_classifier)


@router.post(
    "/identify",
    response_model=PlantIdentificationResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Empty, malformed, or corrupted image"},
        413: {"model": ErrorResponse, "description": "Image file exceeds maximum allowed size"},
        415: {"model": ErrorResponse, "description": "Unsupported image format or MIME type"},
        422: {"model": ErrorResponse, "description": "Image resolution too small or invalid input"},
        503: {
            "model": PlantModelNotReadyResponse,
            "description": "Image validated, but BioCLIP model weights failed to load or are not ready",
        },
    },
    summary="Identify plant or crop species using pretrained BioCLIP (ViT-B/16)",
    description=(
        "Accepts a multipart image upload (JPEG, PNG, or WEBP), validates file integrity and "
        "dimensions using Pillow, and classifies the plant against a curated 32-species Indian "
        "agricultural crops and plants catalog using cached BioCLIP text embeddings on CPU."
    ),
)
async def identify_plant(
    file: UploadFile = File(..., description="Plant photograph (JPEG, PNG, or WEBP, max 10 MB)"),
    plant_part: PlantPartHint = Form(
        "unknown",
        description="Optional hint of visible plant part: whole_plant, leaf, flower, fruit, stem, or unknown",
    ),
    additional_files: list[UploadFile] = File(
        default=[],
        description="Optional additional photos of the same plant (e.g., whole plant + close leaf)",
    ),
):
    start = time.perf_counter()
    model_mode = get_model_mode_label(plant_identification_service.classifier)
    try:
        result = await plant_identification_service.identify_plant(
            file=file,
            plant_part=plant_part,
            top_k=3,
            additional_files=additional_files,
        )
        outcome = result.status if result.status in {"identified", "low_confidence", "model_not_ready"} else "error"
        metrics_registry.record_plant_identification(
            outcome=outcome,
            model_mode=model_mode,
            duration_seconds=time.perf_counter() - start,
        )
        return result
    except ImageValidationError as exc:
        metrics_registry.record_plant_identification(
            outcome="invalid_image",
            model_mode=model_mode,
            duration_seconds=time.perf_counter() - start,
        )
        return JSONResponse(
            status_code=exc.status_code,
            content=ErrorResponse(
                error_code=exc.error_code,
                message=exc.message,
                detail=exc.detail,
            ).model_dump(),
        )
    except ModelNotIntegratedError as exc:
        metrics_registry.record_plant_identification(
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
    except Exception as exc:
        metrics_registry.record_plant_identification(
            outcome="error",
            model_mode=model_mode,
            duration_seconds=time.perf_counter() - start,
        )
        return JSONResponse(
            status_code=500,
            content=ErrorResponse(
                error_code="INTERNAL_SERVER_ERROR",
                message="An unexpected error occurred while processing the plant image.",
                detail=str(exc),
            ).model_dump(),
        )
