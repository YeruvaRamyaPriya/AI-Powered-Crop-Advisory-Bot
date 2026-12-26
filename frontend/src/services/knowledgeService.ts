import { apiClient, normalizeApiError } from './apiClient'
import type { KnowledgeSearchRequest, KnowledgeSearchResponse } from '../types/api'

export async function searchKnowledge(
  payload: KnowledgeSearchRequest,
): Promise<KnowledgeSearchResponse> {
  try {
    const response = await apiClient.post<KnowledgeSearchResponse>('/api/knowledge/search', {
      query: payload.query.trim(),
      top_k: payload.top_k ?? 5,
    })
    return response.data
  } catch (error) {
    throw normalizeApiError(error)
  }
}
