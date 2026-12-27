import type {
  ChatSourceCitation,
  KnowledgeBaseStatus,
  SupportedLanguage,
} from '../types/api'
import type { ChatMessageItem } from '../types/app'

export type ChatChannel = 'chat' | 'voice'
export const VOICE_TITLE_PREFIX = '[Voice] '
const MAX_TITLE_LENGTH = 255

export interface ChatConversationMessageRecord {
  id: string
  conversation_id: string
  sender: 'user' | 'assistant'
  message_text: string
  language: SupportedLanguage | null
  model_name: string | null
  rag_grounded?: boolean
  knowledge_base_status?: KnowledgeBaseStatus | null
  sources?: ChatSourceCitation[]
  evidence_notice?: string | null
  created_at: string
}

export interface ChatConversationSummaryRecord {
  id: string
  user_id: string
  title: string | null
  language: SupportedLanguage
  message_count: number
  created_at: string
  updated_at: string
}

export interface ChatConversationDetailRecord extends ChatConversationSummaryRecord {
  messages: ChatConversationMessageRecord[]
}

export function isVoiceConversationTitle(title: string | null | undefined): boolean {
  if (!title) return false
  return title.trimStart().startsWith('[Voice]')
}

export function formatConversationDisplayTitle(
  title: string | null | undefined,
  channel: ChatChannel,
): string {
  const raw = (title ?? '').trim()
  if (!raw) {
    return channel === 'voice' ? 'Voice conversation' : 'New chat conversation'
  }
  if (channel === 'voice') {
    const stripped = raw.replace(/^\[Voice\]\s*/i, '').trim()
    return stripped || 'Voice conversation'
  }
  return raw
}

export function buildConversationTitle(firstText: string, channel: ChatChannel): string {
  const cleaned = firstText.replace(/\s+/g, ' ').trim()
  const prefix = channel === 'voice' ? VOICE_TITLE_PREFIX : ''
  const maxBody = MAX_TITLE_LENGTH - prefix.length
  const fallback = channel === 'voice' ? 'Voice conversation' : 'New chat conversation'
  const body = cleaned ? cleaned.slice(0, Math.min(80, maxBody)) : fallback
  return `${prefix}${body}`.slice(0, MAX_TITLE_LENGTH)
}

export function partitionConversationsByChannel(
  conversations: ChatConversationSummaryRecord[],
): {
  chat: ChatConversationSummaryRecord[]
  voice: ChatConversationSummaryRecord[]
} {
  const chat: ChatConversationSummaryRecord[] = []
  const voice: ChatConversationSummaryRecord[] = []
  for (const conv of conversations) {
    if (isVoiceConversationTitle(conv.title)) {
      voice.push(conv)
    } else {
      chat.push(conv)
    }
  }
  return { chat, voice }
}

export function mapConversationMessageToItem(
  msg: ChatConversationMessageRecord,
  fallbackLanguage: SupportedLanguage = 'en',
): ChatMessageItem {
  return {
    id: msg.id,
    role: msg.sender,
    content: msg.message_text,
    timestamp: msg.created_at,
    language: msg.language ?? fallbackLanguage,
    model: msg.model_name ?? undefined,
    ragGrounded: msg.rag_grounded ?? undefined,
    knowledgeBaseStatus: msg.knowledge_base_status ?? undefined,
    sources: Array.isArray(msg.sources) && msg.sources.length > 0 ? msg.sources : undefined,
    evidenceNotice: msg.evidence_notice ?? undefined,
  }
}

export function mergeChatMessageWithoutDuplicate(
  existing: ChatMessageItem[],
  incoming: ChatMessageItem,
): ChatMessageItem[] {
  if (existing.some((item) => item.id === incoming.id)) {
    return existing.map((item) => (item.id === incoming.id ? { ...item, ...incoming } : item))
  }
  return [...existing, incoming]
}
