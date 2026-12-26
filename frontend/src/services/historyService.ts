import { apiClient, normalizeApiError } from './apiClient'
import type {
  DiseaseDetectResponse,
  SupportedLanguage,
  WeatherSnapshot,
} from '../types/api'

export interface HistorySummaryRecord {
  id: string
  user_id: string
  farm_id: string | null
  filename: string
  has_image: boolean
  image_url: string | null
  plant_name: string | null
  crop_identification_source: string
  bioclip_verified: boolean
  plant_status: string
  plant_confidence: number | null
  disease_name: string | null
  disease_status: string | null
  disease_confidence: number | null
  is_healthy: boolean | null
  crop_support_tier: string | null
  language: SupportedLanguage
  summary: string
  created_at: string
}

export interface HistoryDetailRecord extends HistorySummaryRecord {
  weather: WeatherSnapshot | null
  structured_sections: Record<string, string> | null
  sources: Array<Record<string, unknown>>
  report: DiseaseDetectResponse | null
}

export async function fileToCompressedBase64(file: File): Promise<string | null> {
  try {
    const dataUrl = await new Promise<string>((resolve, reject) => {
      const reader = new FileReader()
      reader.onload = () => resolve(String(reader.result || ''))
      reader.onerror = () => reject(new Error('read failed'))
      reader.readAsDataURL(file)
    })
    return dataUrl || null
  } catch {
    return null
  }
}

export async function listDiagnosisHistory(limit = 30): Promise<HistorySummaryRecord[]> {
  try {
    const res = await apiClient.get<{ success: boolean; total: number; items: HistorySummaryRecord[] }>(
      '/api/history',
      { params: { limit } },
    )
    return res.data.items ?? []
  } catch (err) {
    throw normalizeApiError(err)
  }
}

export async function saveDiagnosisHistory(payload: {
  farm_id?: string | null
  filename: string
  image_data_base64?: string | null
  report: DiseaseDetectResponse
}): Promise<HistoryDetailRecord> {
  try {
    const res = await apiClient.post<HistoryDetailRecord>('/api/history', payload)
    return res.data
  } catch (err) {
    throw normalizeApiError(err)
  }
}

export async function getDiagnosisHistoryDetail(recordId: string): Promise<HistoryDetailRecord> {
  try {
    const res = await apiClient.get<HistoryDetailRecord>(
      `/api/history/${encodeURIComponent(recordId)}`,
    )
    return res.data
  } catch (err) {
    throw normalizeApiError(err)
  }
}

export async function deleteDiagnosisHistoryItem(recordId: string): Promise<void> {
  try {
    await apiClient.delete(`/api/history/${encodeURIComponent(recordId)}`)
  } catch (err) {
    throw normalizeApiError(err)
  }
}

export async function fetchProtectedHistoryImageBlobUrl(recordId: string): Promise<string | null> {
  try {
    const res = await apiClient.get<Blob>(
      `/api/history/${encodeURIComponent(recordId)}/image`,
      { responseType: 'blob' },
    )
    return URL.createObjectURL(res.data)
  } catch {
    return null
  }
}
