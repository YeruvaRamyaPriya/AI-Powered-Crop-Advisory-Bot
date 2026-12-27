import { apiClient, normalizeApiError } from './apiClient'
import type {
  ChatMessageRequest,
  ChatMessageResponse,
  ChatSourceCitation,
  KnowledgeBaseStatus,
  SupportedLanguage,
} from '../types/api'
import type {
  ChatConversationDetailRecord,
  ChatConversationMessageRecord,
  ChatConversationSummaryRecord,
} from '../utils/chatHistory'

export type {
  ChatConversationDetailRecord,
  ChatConversationMessageRecord,
  ChatConversationSummaryRecord,
} from '../utils/chatHistory'

export interface CreateChatConversationPayload {
  title?: string | null
  language?: SupportedLanguage
}

export interface AddChatConversationMessagePayload {
  sender: 'user' | 'assistant'
  message_text: string
  language?: SupportedLanguage
  model_name?: string | null
  rag_grounded?: boolean
  knowledge_base_status?: KnowledgeBaseStatus | null
  sources?: ChatSourceCitation[] | null
  evidence_notice?: string | null
}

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

export async function listChatConversations(limit = 100): Promise<ChatConversationSummaryRecord[]> {
  try {
    const response = await apiClient.get<{
      success: boolean
      total: number
      conversations: ChatConversationSummaryRecord[]
    }>('/api/chat/conversations', { params: { limit } })
    return response.data.conversations ?? []
  } catch (error) {
    throw normalizeApiError(error)
  }
}

export async function createChatConversation(
  payload: CreateChatConversationPayload,
): Promise<ChatConversationDetailRecord> {
  try {
    const response = await apiClient.post<ChatConversationDetailRecord>(
      '/api/chat/conversations',
      payload,
    )
    return response.data
  } catch (error) {
    throw normalizeApiError(error)
  }
}

export async function getChatConversation(
  conversationId: string,
): Promise<ChatConversationDetailRecord> {
  try {
    const response = await apiClient.get<ChatConversationDetailRecord>(
      `/api/chat/conversations/${encodeURIComponent(conversationId)}`,
    )
    return response.data
  } catch (error) {
    throw normalizeApiError(error)
  }
}

export async function addChatConversationMessage(
  conversationId: string,
  payload: AddChatConversationMessagePayload,
): Promise<ChatConversationMessageRecord> {
  try {
    const response = await apiClient.post<ChatConversationMessageRecord>(
      `/api/chat/conversations/${encodeURIComponent(conversationId)}/messages`,
      payload,
    )
    return response.data
  } catch (error) {
    throw normalizeApiError(error)
  }
}

export async function deleteChatConversation(conversationId: string): Promise<void> {
  try {
    await apiClient.delete(`/api/chat/conversations/${encodeURIComponent(conversationId)}`)
  } catch (error) {
    throw normalizeApiError(error)
  }
}
