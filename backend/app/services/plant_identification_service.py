import os
from typing import Optional
from fastapi import UploadFile

from app.ai_models.plant_classifier import (
    BasePlantClassifier,
    BioCLIPPlantClassifier,
    ModelNotIntegratedError,
)
from app.runtime_config import is_low_memory_mode
from app.schemas.plant_schema import (
    ImageQualityDiagnostics,
    PlantIdentificationResponse,
    PlantPartHint,
    ScoringDetails,
    UncertaintyThresholds,
)
from app.services.image_quality import analyze_image_quality
from app.services.image_validation_service import validate_and_preprocess_image

def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    return float(raw) if raw is not None and raw.strip() != "" else default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes"}


# Experimental, uncalibrated gating defaults (override via environment variables)
DEFAULT_CONFIDENCE_THRESHOLD = 0.70
DEFAULT_MIN_RAW_SIMILARITY = 0.25
DEFAULT_MIN_SIMILARITY_MARGIN = 0.02
DEFAULT_NEGATIVE_ANCHOR_MARGIN = 0.01
DEFAULT_ENABLE_OOC_REJECTION = True

LOW_CONFIDENCE_GUIDANCE = (
    "Plant species identification is uncertain under the configured similarity and margin gates. "
    "Please capture and upload another clear, well-lit photograph showing the "
    "whole plant, leaf (including edges and venation), flower, or fruit before "
    "attempting disease detection."
)


class PlantIdentificationService:
    """
    Modular plant/crop species identification workflow.
    Validates and preprocesses images before delegating to the pretrained BioCLIP classifier.
    Applies experimental multi-gate uncertainty checks (raw similarity, top-1 vs top-2 margin,
    out-of-catalog negative anchor comparison, and relative softmax threshold).
    Remains strictly decoupled from future disease or pest detection modules.
    """

    def __init__(
        self,
        classifier: BasePlantClassifier | None = None,
        confidence_threshold: float | None = None,
        min_raw_similarity: float | None = None,
        min_similarity_margin: float | None = None,
        negative_anchor_margin: float | None = None,
        enable_ooc_rejection: bool | None = None,
    ) -> None:
        self.classifier = classifier or BioCLIPPlantClassifier()
        self.confidence_threshold = (
            confidence_threshold
            if confidence_threshold is not None
            else _env_float("PLANT_CONFIDENCE_THRESHOLD", DEFAULT_CONFIDENCE_THRESHOLD)
        )
        self.min_raw_similarity = (
            min_raw_similarity
            if min_raw_similarity is not None
            else _env_float("PLANT_MIN_RAW_SIMILARITY", DEFAULT_MIN_RAW_SIMILARITY)
        )
        self.min_similarity_margin = (
            min_similarity_margin
            if min_similarity_margin is not None
            else _env_float("PLANT_MIN_SIMILARITY_MARGIN", DEFAULT_MIN_SIMILARITY_MARGIN)
        )
        self.negative_anchor_margin = (
            negative_anchor_margin
            if negative_anchor_margin is not None
            else _env_float("PLANT_NEGATIVE_ANCHOR_MARGIN", DEFAULT_NEGATIVE_ANCHOR_MARGIN)
        )
        self.enable_ooc_rejection = (
            enable_ooc_rejection
            if enable_ooc_rejection is not None
            else _env_bool("PLANT_ENABLE_OOC_REJECTION", DEFAULT_ENABLE_OOC_REJECTION)
        )

    def get_thresholds(self) -> UncertaintyThresholds:
        return UncertaintyThresholds(
            confidence_threshold=self.confidence_threshold,
            min_raw_similarity=self.min_raw_similarity,
            min_similarity_margin=self.min_similarity_margin,
            negative_anchor_margin=self.negative_anchor_margin,
            out_of_catalog_check_enabled=self.enable_ooc_rejection,
        )

    async def identify_plant(
        self,
        file: UploadFile,
        plant_part: PlantPartHint = "unknown",
        top_k: int = 3,
        additional_files: Optional[list[UploadFile]] = None,
    ) -> PlantIdentificationResponse:
        validated = await validate_and_preprocess_image(file)
        quality_report = analyze_image_quality(validated.image)
        image_quality = ImageQualityDiagnostics(
            quality_status=quality_report.quality_status,
            blur_score=quality_report.blur_score,
            brightness_mean=quality_report.brightness_mean,
            green_vegetation_ratio=quality_report.green_vegetation_ratio,
            is_blurry=quality_report.is_blurry,
            is_too_dark=quality_report.is_too_dark,
            is_overexposed=quality_report.is_overexposed,
            low_plant_visibility=quality_report.low_plant_visibility,
            warnings=list(quality_report.warnings),
            guidance_tips=list(quality_report.guidance_tips),
        )
        all_images = [validated.image]
        for extra in (additional_files or [])[:3]:
            if extra is not None and getattr(extra, "filename", None):
                validated_extra = await validate_and_preprocess_image(extra)
                all_images.append(validated_extra.image)

        model_info = self.classifier.get_model_info()
        thresholds = self.get_thresholds()

        if not self.classifier.is_loaded:
            clf_is_lightweight = bool(getattr(self.classifier, "is_lightweight", False))
            if is_low_memory_mode() and not clf_is_lightweight:
                raise ModelNotIntegratedError(
                    message=(
                        model_info.load_error
                        or "Heavy BioCLIP plant identification is disabled in low-memory mode "
                        "(LOW_MEMORY_MODE=true). Use the lightweight MobileNetV3-Small ONNX model."
                    ),
                    image_metadata=validated.metadata,
                    model_info=model_info,
                )
            load_fn = getattr(self.classifier, "load", None)
            if callable(load_fn) and model_info.load_error is None:
                load_fn()
                model_info = self.classifier.get_model_info()

        if not self.classifier.is_loaded:
            raise ModelNotIntegratedError(
                message=(
                    model_info.load_error
                    or "Image validation succeeded, but the pretrained BioCLIP model is not loaded yet."
                ),
                image_metadata=validated.metadata,
                model_info=model_info,
            )

        if len(all_images) > 1 and hasattr(self.classifier, "predict_multi_with_diagnostics"):
            output = self.classifier.predict_multi_with_diagnostics(
                images=all_images,
                plant_part=plant_part,
                top_k=top_k,
            )
        else:
            output = self.classifier.predict_with_diagnostics(
                image=validated.image,
                plant_part=plant_part,
                top_k=top_k,
            )
        ranked = sorted(output.candidates, key=lambda item: item.confidence, reverse=True)

        if not ranked:
            return PlantIdentificationResponse(
                status="low_confidence",
                ready_for_disease_detection=False,
                predicted_plant=None,
                alternative_predictions=[],
                confidence_threshold=self.confidence_threshold,
                low_confidence_guidance=LOW_CONFIDENCE_GUIDANCE,
                uncertainty_reasons=["no_candidates_returned"],
                thresholds_applied=thresholds,
                plant_part_hint=plant_part,
                image_metadata=validated.metadata,
                image_quality=image_quality,
                images_analyzed_count=len(all_images),
                model_info=model_info,
                message="No candidate plant species met model output criteria.",
            )

        top_prediction = ranked[0]
        alternatives = ranked[1:3]

        top1_sim = output.top1_similarity
        top2_sim = output.top2_similarity
        sim_margin = output.similarity_margin
        max_neg_sim = output.max_negative_similarity

        uncertainty_reasons: list[str] = []
        ooc_suspected = False

        if (
            self.enable_ooc_rejection
            and top1_sim is not None
            and max_neg_sim is not None
            and max_neg_sim >= (top1_sim - self.negative_anchor_margin)
        ):
            ooc_suspected = True
            uncertainty_reasons.append("out_of_catalog_or_background_anchor_matched")

        if top1_sim is not None and top1_sim < self.min_raw_similarity:
            uncertainty_reasons.append("below_min_raw_similarity")

        if sim_margin is not None and sim_margin < self.min_similarity_margin:
            uncertainty_reasons.append("below_min_similarity_margin")

        if top_prediction.confidence < self.confidence_threshold:
            uncertainty_reasons.append("below_confidence_threshold")

        is_confident = len(uncertainty_reasons) == 0

        scoring_details = ScoringDetails(
            top1_similarity=top1_sim,
            top2_similarity=top2_sim,
            similarity_margin=sim_margin,
            relative_softmax_score=top_prediction.confidence,
            softmax_temperature_scale=output.softmax_scale,
            max_negative_anchor_similarity=max_neg_sim,
            matched_negative_anchor=output.matched_negative_anchor,
            out_of_catalog_suspected=ooc_suspected,
        )

        if is_confident:
            message = (
                "Top plant species candidates returned by BioCLIP (scores remain uncalibrated "
                "relative similarity metrics)."
            )
            guidance = None
        elif ooc_suspected:
            message = (
                "Image resembles an out-of-catalog plant, weed, blurry shot, or background; "
                "please upload a clearer photograph of one of the supported crop species."
            )
            guidance = LOW_CONFIDENCE_GUIDANCE
        else:
            message = (
                "Uncertain identification; please provide another photo of the whole plant, "
                "leaf, flower, or fruit."
            )
            guidance = LOW_CONFIDENCE_GUIDANCE
            if image_quality.guidance_tips:
                guidance = f"{LOW_CONFIDENCE_GUIDANCE} Photo check: {' '.join(image_quality.guidance_tips)}"

        return PlantIdentificationResponse(
            status="identified" if is_confident else "low_confidence",
            ready_for_disease_detection=is_confident,
            predicted_plant=top_prediction,
            alternative_predictions=alternatives,
            confidence_threshold=self.confidence_threshold,
            low_confidence_guidance=guidance,
            uncertainty_reasons=uncertainty_reasons,
            scoring_details=scoring_details,
            thresholds_applied=thresholds,
            plant_part_hint=plant_part,
            image_metadata=validated.metadata,
            image_quality=image_quality,
            images_analyzed_count=len(all_images),
            model_info=model_info,
            message=message,
        )
