import { apiClient, normalizeApiError } from './apiClient'
import type { ChatMessageRequest, ChatMessageResponse } from '../types/api'

export async function sendChatMessage(payload: ChatMessageRequest): Promise<ChatMessageResponse> {
  try {
    const response = await apiClient.post<ChatMessageResponse>('/api/chat/message', {
      message: payload.message.trim(),
      top_k: payload.top_k ?? 4,
      use_rag: payload.use_rag ?? true,
    })
    return response.data
  } catch (error) {
    throw normalizeApiError(error)
  }
}
