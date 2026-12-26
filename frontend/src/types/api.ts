// Mirrors the exact FastAPI Pydantic schemas from backend/app/schemas/

export type PlantPartHint = 'unknown' | 'whole_plant' | 'leaf' | 'flower' | 'fruit' | 'stem'

export type SupportedLanguage = 'en' | 'hi' | 'te'

export interface ImageMetadata {
  filename: string
  content_type?: string | null
  detected_format: string
  width: number
  height: number
  color_mode: string
  file_size_bytes: number
}

export interface PlantPredictionCandidate {
  plant_name: string
  scientific_name?: string | null
  confidence: number
  similarity_score?: number | null
  relative_softmax_score?: number | null
  prompt_scores?: Record<string, number> | null
  visual_cues_considered: string[]
}

export interface ScoringDetails {
  top1_similarity?: number | null
  top2_similarity?: number | null
  similarity_margin?: number | null
  relative_softmax_score?: number | null
  softmax_temperature_scale?: number | null
  max_negative_anchor_similarity?: number | null
  matched_negative_anchor?: string | null
  out_of_catalog_suspected: boolean
  probability_calibration_notice: string
}

export interface UncertaintyThresholds {
  confidence_threshold: number
  min_raw_similarity: number
  min_similarity_margin: number
  negative_anchor_margin: number
  out_of_catalog_check_enabled: boolean
  calibration_status: string
}

export interface PlantModelMetadata {
  is_model_loaded: boolean
  model_name: string
  model_version: string
  device: string
  catalog_size: number
  supported_visual_cues: string[]
  score_disclaimer: string
  load_error?: string | null
}

export type PlantIdentificationStatus = 'identified' | 'low_confidence' | 'model_not_ready'

export interface ImageQualityDiagnostics {
  quality_status: 'good' | 'fair' | 'poor'
  blur_score: number
  brightness_mean: number
  green_vegetation_ratio: number
  is_blurry: boolean
  is_too_dark: boolean
  is_overexposed: boolean
  low_plant_visibility: boolean
  warnings: string[]
  guidance_tips: string[]
}

export interface PlantIdentificationResponse {
  status: PlantIdentificationStatus
  ready_for_disease_detection: boolean
  predicted_plant?: PlantPredictionCandidate | null
  alternative_predictions: PlantPredictionCandidate[]
  confidence_threshold: number
  threshold_note: string
  low_confidence_guidance?: string | null
  uncertainty_reasons: string[]
  scoring_details?: ScoringDetails | null
  thresholds_applied?: UncertaintyThresholds | null
  plant_part_hint: PlantPartHint
  image_metadata: ImageMetadata
  image_quality?: ImageQualityDiagnostics | null
  images_analyzed_count?: number
  model_info: PlantModelMetadata
  message: string
}

export interface PlantModelNotReadyResponse {
  status: 'model_not_ready'
  error_code: string
  image_validated: boolean
  ready_for_disease_detection: boolean
  predicted_plant: null
  alternative_predictions: PlantPredictionCandidate[]
  plant_part_hint: PlantPartHint
  image_metadata: ImageMetadata
  model_info: PlantModelMetadata
  message: string
}

export interface ApiErrorResponse {
  success?: boolean
  error_code?: string
  message?: string
  detail?: string | null
}

// --- Chat ---
export interface ChatMessageRequest {
  message: string
  top_k?: number
  use_rag?: boolean
}

export interface ChatSourceCitation {
  document_title: string
  source_organization?: string | null
  page_number: number
  source_url?: string | null
  similarity_score: number
}

export type KnowledgeBaseStatus =
  | 'grounded'
  | 'no_relevant_evidence'
  | 'retrieval_unavailable'
  | 'disabled'

export interface ChatMessageResponse {
  success: boolean
  reply: string
  model: string
  rag_grounded: boolean
  knowledge_base_status: KnowledgeBaseStatus
  sources: ChatSourceCitation[]
  evidence_notice?: string | null
}

// --- Disease ---
export type DiseaseDetectionStatus =
  | 'detected'
  | 'healthy_detected'
  | 'uncertain_disease'
  | 'unsupported_crop'
  | 'plant_identification_uncertain'
  | 'model_not_ready'

export interface DiseaseCandidate {
  class_key: string
  crop: string
  disease_name: string
  is_healthy: boolean
  category_type: string
  raw_confidence?: number | null
  confidence: number
}

export type CropSupportTier = 'supported' | 'experimental' | 'unsupported'

export interface DiseaseModelInfo {
  is_model_loaded: boolean
  model_version: string
  architecture: string
  head_type: string
  calibration_method?: string | null
  ood_method?: string | null
  device: string
  supported_crops: string[]
  experimental_crops: string[]
  unsupported_crops: string[]
  crop_support_registry: Record<string, CropSupportTier | string>
  class_count: number
  dataset_source?: string | null
  dataset_license?: string | null
  load_error?: string | null
}

export interface WeatherForecastDay {
  date: string
  temp_max_c?: number | null
  temp_min_c?: number | null
  precipitation_mm?: number | null
  precipitation_probability_pct?: number | null
  weather_condition?: string | null
}

export interface WeatherSnapshot {
  available: boolean
  status: 'available' | 'unavailable'
  location_name?: string | null
  latitude?: number | null
  longitude?: number | null
  temperature_c?: number | null
  relative_humidity_pct?: number | null
  precipitation_mm?: number | null
  rain_mm?: number | null
  wind_speed_kmh?: number | null
  weather_condition?: string | null
  observed_at?: string | null
  source_provider?: string | null
  forecast_days?: WeatherForecastDay[]
  forecast_summary?: string | null
  message: string
}

export interface StructuredDiseaseGuidance {
  crop_name: string
  observed_symptoms: string
  possible_disease: string
  contributing_factors: string
  weather_observations: string
  preventive_measures: string
  recommended_next_steps: string
  expert_consultation: string
}

export interface DiseaseGuidanceSummary {
  summary: string
  language?: SupportedLanguage
  rag_grounded: boolean
  insufficient_evidence?: boolean
  knowledge_base_status: string
  structured_sections?: StructuredDiseaseGuidance | null
  sources: ChatSourceCitation[]
  retrieved_excerpts: string[]
  ai_explanation_used: boolean
  ai_model?: string | null
  nonchemical_priority_notice: string
}

export interface ZeroShotSymptomCue {
  key: string
  label: string
  similarity: number
  relative_score: number
  rag_keywords?: string | null
}

export interface DiseaseDetectResponse {
  success: boolean
  status: DiseaseDetectionStatus
  disease_detection_executed: boolean
  identified_crop?: string | null
  crop_identification_source?: 'bioclip' | 'farmer_confirmed'
  bioclip_verified?: boolean
  screening_mode?: 'trained_crop_head' | 'zero_shot_bioclip_rag' | 'uncertain_blocked'
  advisory_mode?: boolean
  zero_shot_symptom_cues?: ZeroShotSymptomCue[]
  observed_symptoms_input?: string | null
  supported_for_disease_detection: boolean
  crop_support_tier?: CropSupportTier | string
  predicted_disease?: DiseaseCandidate | null
  alternative_diseases: DiseaseCandidate[]
  confidence_threshold: number
  min_margin: number
  probability_margin?: number | null
  calibration_temperature?: number | null
  ood_similarity?: number | null
  ood_threshold?: number | null
  logit_energy?: number | null
  ood_energy_threshold?: number | null
  is_out_of_distribution: boolean
  confidence_calibration_note?: string | null
  uncertainty_reasons: string[]
  low_confidence_guidance?: string | null
  plant_part_hint: PlantPartHint
  image_metadata: ImageMetadata
  image_quality?: ImageQualityDiagnostics | null
  images_analyzed_count?: number
  plant_identification: PlantIdentificationResponse
  model_info: DiseaseModelInfo
  weather?: WeatherSnapshot | null
  agricultural_guidance?: DiseaseGuidanceSummary | null
  message: string
}

export interface DiseaseModelNotReadyResponse {
  success: false
  status: 'model_not_ready'
  error_code: string
  disease_detection_executed: false
  identified_crop?: string | null
  image_metadata: ImageMetadata
  plant_identification: PlantIdentificationResponse
  model_info: DiseaseModelInfo
  message: string
}

export interface SupportedCropClass {
  class_key?: string
  disease_name?: string
  is_healthy?: boolean
  category_type?: string
  support_status?: CropSupportTier | string
  [key: string]: unknown
}

export interface SupportedCropsResponse {
  model_info: DiseaseModelInfo
  classes_by_crop: Record<string, SupportedCropClass[]>
}

// --- Knowledge RAG ---
export interface KnowledgeSearchRequest {
  query: string
  top_k?: number
}

export interface RetrievedKnowledgeChunk {
  chunk_text: string
  document_title: string
  document_name: string
  page_number: number
  chunk_index: number
  similarity_score: number
  ranking_score?: number | null
  content_category?: string | null
  quality_status?: string | null
  source_organization?: string | null
  publication_date?: string | null
  source_url?: string | null
  provenance_notice: string
}

export interface KnowledgeSearchResponse {
  success: boolean
  query: string
  top_k: number
  total_results: number
  results: RetrievedKnowledgeChunk[]
  embedding_model: string
  message: string
}

export interface HealthResponse {
  status: string
}
