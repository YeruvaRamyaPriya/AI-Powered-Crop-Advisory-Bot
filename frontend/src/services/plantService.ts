import { apiClient, normalizeApiError } from './apiClient'
import type { PlantIdentificationResponse, PlantPartHint } from '../types/api'

export async function identifyPlant(
  file: File,
  plantPart: PlantPartHint = 'unknown',
  additionalFiles: File[] = [],
): Promise<PlantIdentificationResponse> {
  const formData = new FormData()
  formData.append('file', file)
  formData.append('plant_part', plantPart)
  for (const extra of additionalFiles.slice(0, 3)) {
    formData.append('additional_files', extra)
  }

  try {
    const response = await apiClient.post<PlantIdentificationResponse>(
      '/api/plant/identify',
      formData,
      {
        timeout: 120000,
      },
    )
    return response.data
  } catch (error) {
    throw normalizeApiError(error)
  }
}
