import { apiClient, normalizeApiError } from './apiClient'
import type {
  DiseaseDetectResponse,
  PlantPartHint,
  SupportedCropsResponse,
  SupportedLanguage,
} from '../types/api'

export interface DetectDiseaseOptions {
  plantPart?: PlantPartHint
  language?: SupportedLanguage
  includeGuidance?: boolean
  explainWithAi?: boolean
  locationName?: string
  latitude?: number | null
  longitude?: number | null
  additionalFiles?: File[]
  farmerConfirmedCrop?: string
  observedSymptoms?: string
}

export async function getSupportedCrops(): Promise<SupportedCropsResponse> {
  try {
    const response = await apiClient.get<SupportedCropsResponse>('/api/disease/supported-crops', {
      timeout: 30000,
    })
    return response.data
  } catch (error) {
    throw normalizeApiError(error)
  }
}

export async function detectDisease(
  file: File,
  options: DetectDiseaseOptions = {},
): Promise<DiseaseDetectResponse> {
  const formData = new FormData()
  formData.append('file', file)
  for (const extra of (options.additionalFiles ?? []).slice(0, 3)) {
    formData.append('additional_files', extra)
  }
  formData.append('plant_part', options.plantPart ?? 'unknown')
  formData.append('language', options.language ?? 'en')
  formData.append('include_guidance', String(options.includeGuidance ?? true))
  formData.append('explain_with_ai', String(options.explainWithAi ?? true))
  if (options.locationName?.trim()) {
    formData.append('location_name', options.locationName.trim())
  }
  if (options.latitude !== undefined && options.latitude !== null) {
    formData.append('latitude', String(options.latitude))
  }
  if (options.longitude !== undefined && options.longitude !== null) {
    formData.append('longitude', String(options.longitude))
  }
  if (options.farmerConfirmedCrop?.trim()) {
    formData.append('farmer_confirmed_crop', options.farmerConfirmedCrop.trim())
  }
  if (options.observedSymptoms?.trim()) {
    formData.append('observed_symptoms', options.observedSymptoms.trim())
  }

  try {
    const response = await apiClient.post<DiseaseDetectResponse>(
      '/api/disease/detect',
      formData,
      {
        // Let the browser set multipart/form-data Content-Type with the proper boundary
        timeout: 150000,
      },
    )
    return response.data
  } catch (error) {
    throw normalizeApiError(error)
  }
}
