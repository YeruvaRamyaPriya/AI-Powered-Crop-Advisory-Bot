import { apiClient, normalizeApiError } from './apiClient'

export interface BackendFarmRecord {
  id: string
  user_id: string
  name: string
  location: string
  size_acres: number
  soil_type: string
  irrigation_type: string
  crops: string[]
  notes: string
  created_at: string
  updated_at: string
}

export interface FarmPayload {
  name: string
  location: string
  size_acres: number
  soil_type: string
  irrigation_type: string
  crops: string[]
  notes: string
}

export async function listFarms(): Promise<BackendFarmRecord[]> {
  try {
    const res = await apiClient.get<{ success: boolean; farms: BackendFarmRecord[] }>('/api/farms')
    return res.data.farms ?? []
  } catch (err) {
    throw normalizeApiError(err)
  }
}

export async function createFarmRecord(payload: FarmPayload): Promise<BackendFarmRecord> {
  try {
    const res = await apiClient.post<BackendFarmRecord>('/api/farms', payload)
    return res.data
  } catch (err) {
    throw normalizeApiError(err)
  }
}

export async function updateFarmRecord(
  farmId: string,
  payload: Partial<FarmPayload>,
): Promise<BackendFarmRecord> {
  try {
    const res = await apiClient.put<BackendFarmRecord>(`/api/farms/${encodeURIComponent(farmId)}`, payload)
    return res.data
  } catch (err) {
    throw normalizeApiError(err)
  }
}

export async function deleteFarmRecord(farmId: string): Promise<void> {
  try {
    await apiClient.delete(`/api/farms/${encodeURIComponent(farmId)}`)
  } catch (err) {
    throw normalizeApiError(err)
  }
}
