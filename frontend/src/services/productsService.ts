import { apiClient, normalizeApiError } from './apiClient'

export interface ProductRecord {
  id: string
  product_name: string
  brand: string | null
  product_category: string | null
  active_ingredient: string | null
  target_crop: string | null
  target_disease: string | null
  description: string | null
  usage_instructions: string | null
  safety_precautions: string | null
  image_url: string | null
  manufacturer: string | null
  source: string | null
  is_verified: boolean
  created_at: string
}

export interface ProductRecommendationRecord {
  id: string
  diagnosis_id: string
  product_id: string
  recommendation_reason: string | null
  created_at: string
  product: ProductRecord
}

export async function listProducts(params?: {
  search?: string
  category?: string
  target_crop?: string
  target_disease?: string
  verified_only?: boolean
  limit?: number
}): Promise<ProductRecord[]> {
  try {
    const res = await apiClient.get<{
      success: boolean
      total: number
      products: ProductRecord[]
    }>('/api/products', { params })
    return res.data.products ?? []
  } catch (err) {
    throw normalizeApiError(err)
  }
}

export async function listMatchingVerifiedProducts(params: {
  crop: string
  disease?: string
  limit?: number
}): Promise<ProductRecord[]> {
  try {
    const res = await apiClient.get<{
      success: boolean
      total: number
      products: ProductRecord[]
    }>('/api/products/matching', { params })
    return res.data.products ?? []
  } catch (err) {
    throw normalizeApiError(err)
  }
}

export async function listRecommendations(params?: {
  diagnosis_id?: string
  limit?: number
}): Promise<ProductRecommendationRecord[]> {
  try {
    const res = await apiClient.get<{
      success: boolean
      total: number
      recommendations: ProductRecommendationRecord[]
    }>('/api/recommendations', { params })
    return res.data.recommendations ?? []
  } catch (err) {
    throw normalizeApiError(err)
  }
}

export async function createRecommendation(payload: {
  diagnosis_id: string
  product_id: string
  recommendation_reason?: string
}): Promise<ProductRecommendationRecord> {
  try {
    const res = await apiClient.post<ProductRecommendationRecord>('/api/recommendations', payload)
    return res.data
  } catch (err) {
    throw normalizeApiError(err)
  }
}

export async function deleteRecommendation(recommendationId: string): Promise<void> {
  try {
    await apiClient.delete(`/api/recommendations/${encodeURIComponent(recommendationId)}`)
  } catch (err) {
    throw normalizeApiError(err)
  }
}
