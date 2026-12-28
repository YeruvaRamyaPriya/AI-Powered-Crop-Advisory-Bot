from typing import Literal, Optional
from pydantic import BaseModel, Field

from app.schemas.chat_schema import ChatSourceCitation
from app.schemas.plant_schema import (
    ImageMetadata,
    ImageQualityDiagnostics,
    PlantIdentificationResponse,
    PlantPartHint,
)

DiseaseDetectionStatus = Literal[
    "detected",
    "healthy_detected",
    "uncertain_disease",
    "unsupported_crop",
    "plant_identification_uncertain",
    "model_not_ready",
]


class ZeroShotSymptomCue(BaseModel):
    key: str
    label: str
    similarity: float
    relative_score: float = Field(..., ge=0.0, le=1.0)
    rag_keywords: Optional[str] = None


class DiseaseCandidate(BaseModel):
    class_key: str
    crop: str
    disease_name: str
    is_healthy: bool
    category_type: str = "disease"
    raw_confidence: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Uncalibrated softmax probability prior to per-crop temperature scaling.",
    )
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Temperature-calibrated (when available) normalized softmax probability strictly over classes belonging to the verified crop.",
    )


class DiseaseModelInfo(BaseModel):
    is_model_loaded: bool
    model_version: str
    architecture: str
    head_type: str = "shared"
    calibration_method: Optional[str] = None
    ood_method: Optional[str] = None
    device: str = "cpu"
    supported_crops: list[str] = Field(default_factory=list)
    experimental_crops: list[str] = Field(default_factory=list)
    unsupported_crops: list[str] = Field(default_factory=list)
    crop_support_registry: dict[str, str] = Field(default_factory=dict)
    class_count: int = 0
    dataset_source: Optional[str] = None
    dataset_license: Optional[str] = None
    load_error: Optional[str] = None


class WeatherForecastDay(BaseModel):
    date: str
    temp_max_c: Optional[float] = None
    temp_min_c: Optional[float] = None
    precipitation_mm: Optional[float] = None
    precipitation_probability_pct: Optional[float] = None
    weather_condition: Optional[str] = None


class WeatherSnapshot(BaseModel):
    available: bool = False
    status: Literal["available", "unavailable"] = "unavailable"
    location_name: Optional[str] = None
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    temperature_c: Optional[float] = None
    relative_humidity_pct: Optional[float] = None
    precipitation_mm: Optional[float] = None
    rain_mm: Optional[float] = None
    wind_speed_kmh: Optional[float] = None
    weather_condition: Optional[str] = None
    observed_at: Optional[str] = None
    source_provider: Optional[str] = None
    forecast_days: list[WeatherForecastDay] = Field(default_factory=list)
    forecast_summary: Optional[str] = None
    message: str = "Weather information unavailable"


class StructuredDiseaseGuidance(BaseModel):
    crop_name: str
    observed_symptoms: str
    possible_disease: str
    contributing_factors: str
    weather_observations: str
    preventive_measures: str
    recommended_next_steps: str
    expert_consultation: str


class DiseaseGuidanceSummary(BaseModel):
    summary: str
    language: Literal["en", "hi", "te"] = "en"
    rag_grounded: bool = False
    insufficient_evidence: bool = False
    knowledge_base_status: str = "disabled"
    structured_sections: Optional[StructuredDiseaseGuidance] = None
    sources: list[ChatSourceCitation] = Field(default_factory=list)
    retrieved_excerpts: list[str] = Field(default_factory=list)
    ai_explanation_used: bool = False
    ai_model: Optional[str] = None
    nonchemical_priority_notice: str = (
        "Preventive, cultural, mechanical, and biological control methods are prioritized. "
        "Consult a local Krishi Vigyan Kendra (KVK) or qualified agricultural officer before "
        "applying any chemical pesticides or dosages."
    )


class DiseaseDetectResponse(BaseModel):
    success: bool = True
    status: DiseaseDetectionStatus
    disease_detection_executed: bool
    identified_crop: Optional[str] = None
    crop_identification_source: Literal["bioclip", "farmer_confirmed"] = "bioclip"
    bioclip_verified: bool = True
    screening_mode: Literal["trained_crop_head", "zero_shot_bioclip_rag", "uncertain_blocked"] = "trained_crop_head"
    advisory_mode: bool = False
    zero_shot_symptom_cues: list[ZeroShotSymptomCue] = Field(default_factory=list)
    observed_symptoms_input: Optional[str] = None
    supported_for_disease_detection: bool = False
    crop_support_tier: str = "supported"
    predicted_disease: Optional[DiseaseCandidate] = None
    alternative_diseases: list[DiseaseCandidate] = Field(default_factory=list)
    confidence_threshold: float = Field(..., ge=0.0, le=1.0)
    min_margin: float = Field(..., ge=0.0, le=1.0)
    probability_margin: Optional[float] = None
    calibration_temperature: Optional[float] = None
    ood_similarity: Optional[float] = None
    ood_threshold: Optional[float] = None
    logit_energy: Optional[float] = None
    ood_energy_threshold: Optional[float] = None
    is_out_of_distribution: bool = False
    confidence_calibration_note: Optional[str] = None
    uncertainty_reasons: list[str] = Field(default_factory=list)
    low_confidence_guidance: Optional[str] = None
    plant_part_hint: PlantPartHint = "unknown"
    image_metadata: ImageMetadata
    image_quality: Optional[ImageQualityDiagnostics] = None
    images_analyzed_count: int = 1
    plant_identification: PlantIdentificationResponse
    model_info: DiseaseModelInfo
    weather: Optional[WeatherSnapshot] = None
    agricultural_guidance: Optional[DiseaseGuidanceSummary] = None
    quick_recommendation: Optional[str] = None
    concise_suggestion: Optional[str] = None
    message: str


class DiseaseModelNotReadyResponse(BaseModel):
    success: bool = False
    status: Literal["model_not_ready"] = "model_not_ready"
    error_code: str = "DISEASE_MODEL_NOT_READY"
    disease_detection_executed: bool = False
    identified_crop: Optional[str] = None
    image_metadata: ImageMetadata
    plant_identification: PlantIdentificationResponse
    model_info: DiseaseModelInfo
    message: str


class SupportedCropsResponse(BaseModel):
    model_info: DiseaseModelInfo
    classes_by_crop: dict[str, list[dict]]


class DiseaseErrorResponse(BaseModel):
    success: bool = False
    error_code: str
    message: str
    detail: Optional[str] = None
