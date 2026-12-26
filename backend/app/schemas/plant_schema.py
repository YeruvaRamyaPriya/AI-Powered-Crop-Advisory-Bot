from typing import Literal, Optional
from pydantic import BaseModel, Field

PlantPartHint = Literal["unknown", "whole_plant", "leaf", "flower", "fruit", "stem"]


class ImageMetadata(BaseModel):
    filename: str
    content_type: Optional[str] = None
    detected_format: str
    width: int = Field(..., gt=0)
    height: int = Field(..., gt=0)
    color_mode: str
    file_size_bytes: int = Field(..., gt=0)


class PlantPredictionCandidate(BaseModel):
    plant_name: str
    scientific_name: Optional[str] = None
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description=(
            "Relative softmax score across the curated 32-species catalog; "
            "this is NOT a calibrated real-world probability."
        ),
    )
    similarity_score: Optional[float] = Field(
        default=None,
        description="Raw aggregated BioCLIP cosine similarity between image and text embeddings.",
    )
    relative_softmax_score: Optional[float] = Field(
        default=None,
        description="Relative softmax ranking score over the 32-crop catalog (uncalibrated).",
    )
    prompt_scores: Optional[dict[str, float]] = Field(
        default=None,
        description="Per-prompt-family cosine similarities (taxonomic, common_alias, organ_specific).",
    )
    visual_cues_considered: list[str] = Field(default_factory=list)


class ScoringDetails(BaseModel):
    top1_similarity: Optional[float] = None
    top2_similarity: Optional[float] = None
    similarity_margin: Optional[float] = Field(
        default=None,
        description="Difference between top-1 and top-2 raw cosine similarity scores.",
    )
    relative_softmax_score: Optional[float] = Field(
        default=None,
        description="Top-1 relative softmax score across catalog classes (uncalibrated).",
    )
    softmax_temperature_scale: Optional[float] = None
    max_negative_anchor_similarity: Optional[float] = None
    matched_negative_anchor: Optional[str] = None
    out_of_catalog_suspected: bool = False
    probability_calibration_notice: str = (
        "Similarity scores and relative softmax scores are uncalibrated CLIP/BioCLIP outputs "
        "over the closed 32-crop catalog, NOT calibrated statistical probabilities."
    )


class UncertaintyThresholds(BaseModel):
    confidence_threshold: float = Field(..., ge=0.0, le=1.0)
    min_raw_similarity: float
    min_similarity_margin: float
    negative_anchor_margin: float
    out_of_catalog_check_enabled: bool = True
    calibration_status: str = "experimental_uncalibrated"


class ModelMetadata(BaseModel):
    is_model_loaded: bool
    model_name: str
    model_version: str
    device: str = "cpu"
    catalog_size: int = 0
    supported_visual_cues: list[str] = Field(default_factory=list)
    score_disclaimer: str = (
        "Similarity and relative softmax scores are uncalibrated BioCLIP outputs over the "
        "curated crop catalog, not calibrated statistical probabilities."
    )
    load_error: Optional[str] = None


class ImageQualityDiagnostics(BaseModel):
    quality_status: Literal["good", "fair", "poor"]
    blur_score: float
    brightness_mean: float
    green_vegetation_ratio: float
    is_blurry: bool
    is_too_dark: bool
    is_overexposed: bool
    low_plant_visibility: bool
    warnings: list[str] = Field(default_factory=list)
    guidance_tips: list[str] = Field(default_factory=list)


class PlantIdentificationResponse(BaseModel):
    status: Literal["identified", "low_confidence", "model_not_ready"]
    ready_for_disease_detection: bool = Field(
        ...,
        description="True only when plant species identification passes all configured uncertainty gates.",
    )
    predicted_plant: Optional[PlantPredictionCandidate] = None
    alternative_predictions: list[PlantPredictionCandidate] = Field(
        default_factory=list,
        description="Additional top-K visually similar candidate species returned by the classifier.",
    )
    confidence_threshold: float = Field(..., ge=0.0, le=1.0)
    threshold_note: str = (
        "All uncertainty thresholds (PLANT_CONFIDENCE_THRESHOLD, PLANT_MIN_RAW_SIMILARITY, "
        "PLANT_MIN_SIMILARITY_MARGIN, PLANT_NEGATIVE_ANCHOR_MARGIN) are experimental and "
        "uncalibrated pending evaluation on a labeled Indian field dataset."
    )
    low_confidence_guidance: Optional[str] = None
    uncertainty_reasons: list[str] = Field(default_factory=list)
    scoring_details: Optional[ScoringDetails] = None
    thresholds_applied: Optional[UncertaintyThresholds] = None
    plant_part_hint: PlantPartHint = "unknown"
    image_metadata: ImageMetadata
    image_quality: Optional[ImageQualityDiagnostics] = None
    images_analyzed_count: int = 1
    model_info: ModelMetadata
    message: str


class PlantModelNotReadyResponse(BaseModel):
    status: Literal["model_not_ready"] = "model_not_ready"
    error_code: str = "MODEL_NOT_READY"
    image_validated: bool = True
    ready_for_disease_detection: bool = False
    predicted_plant: None = None
    alternative_predictions: list[PlantPredictionCandidate] = Field(default_factory=list)
    plant_part_hint: PlantPartHint = "unknown"
    image_metadata: ImageMetadata
    image_quality: Optional[ImageQualityDiagnostics] = None
    images_analyzed_count: int = 1
    model_info: ModelMetadata
    message: str


class ErrorResponse(BaseModel):
    error_code: str
    message: str
    detail: Optional[str] = None
