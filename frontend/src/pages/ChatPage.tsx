import { useEffect, useRef, useState, type FormEvent, type KeyboardEvent } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import {
  Bot,
  Globe2,
  History,
  Loader2,
  Mic,
  Plus,
  Send,
  ShieldCheck,
  Sparkles,
  Trash2,
} from 'lucide-react'
import { ChatBubble } from '../components/ChatBubble'
import { Button } from '../components/ui/Button'
import { useApp } from '../context/AppContext'
import { useToast } from '../context/ToastContext'
import { ApiClientError, sendChatMessage } from '../services'
import type { SupportedLanguage } from '../types/api'
import { formatConversationDisplayTitle } from '../utils/chatHistory'
import { LANGUAGE_OPTIONS } from '../utils/chatI18n'

export function ChatPage() {
  const {
    isAuthenticated,
    settings,
    updateSettings,
    chatMessages,
    chatConversations,
    activeChatConversationId,
    chatHistoryLoading,
    addChatMessage,
    clearChatMessages,
    selectChatConversation,
    startNewChatConversation,
    deleteChatConversationById,
    persistConversationMessage,
  } = useApp()
  const { showToast } = useToast()
  const [searchParams, setSearchParams] = useSearchParams()

  const [input, setInput] = useState('')
  const [useRag, setUseRag] = useState(settings.useRagByDefault)
  const [topK, setTopK] = useState(settings.defaultTopK)
  const [isSending, setIsSending] = useState(false)
  const [lastFailedMessage, setLastFailedMessage] = useState<string | null>(null)

  const bottomRef = useRef<HTMLDivElement>(null)
  const inFlightRef = useRef(false)
  const langConfig = LANGUAGE_OPTIONS[settings.language]

  useEffect(() => {
    const prefill = searchParams.get('q')
    if (prefill && prefill.trim()) {
      setInput(prefill.trim())
      setSearchParams({}, { replace: true })
    }
  }, [searchParams, setSearchParams])

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [chatMessages, isSending])

  const submitMessage = async (textToSend: string) => {
    const trimmed = textToSend.trim()
    if (!trimmed || isSending || inFlightRef.current) return

    inFlightRef.current = true
    setInput('')
    setLastFailedMessage(null)
    const activeLang = settings.language
    const userEntry = addChatMessage({
      role: 'user',
      content: trimmed,
      language: activeLang,
    })

    let targetConversationId: string | null = activeChatConversationId
    const userSavePromise = isAuthenticated
      ? persistConversationMessage('chat', {
          conversationId: targetConversationId,
          firstMessageTitle: trimmed,
          tempId: userEntry.id,
          role: 'user',
          content: trimmed,
          language: activeLang,
        })
          .then((res) => {
            targetConversationId = res.conversationId
            return res
          })
          .catch(() => {
            showToast('Could not save message to chat history.', 'info')
            return { conversationId: null, messageId: null, saved: false }
          })
      : Promise.resolve({ conversationId: null, messageId: null, saved: false })

    setIsSending(true)
    try {
      const response = await sendChatMessage({
        message: trimmed,
        top_k: topK,
        use_rag: useRag,
      })

      const assistantEntry = addChatMessage({
        role: 'assistant',
        content: response.reply,
        language: activeLang,
        model: response.model,
        ragGrounded: response.rag_grounded,
        knowledgeBaseStatus: response.knowledge_base_status,
        sources: response.sources,
        evidenceNotice: response.evidence_notice,
      })

      if (isAuthenticated) {
        const savedUser = await userSavePromise
        const convIdForReply = savedUser.conversationId ?? targetConversationId
        if (convIdForReply) {
          await persistConversationMessage('chat', {
            conversationId: convIdForReply,
            tempId: assistantEntry.id,
            role: 'assistant',
            content: response.reply,
            language: activeLang,
            model: response.model,
            ragGrounded: response.rag_grounded,
            knowledgeBaseStatus: response.knowledge_base_status,
            sources: response.sources,
            evidenceNotice: response.evidence_notice,
          }).catch(() => {
            showToast('Reply shown, but failed to save to chat history.', 'info')
          })
        }
      }
    } catch (err) {
      const apiErr = err instanceof ApiClientError ? err : null
      const msg =
        apiErr?.message || 'Unable to get a response from the agricultural assistant right now.'
      setLastFailedMessage(trimmed)
      addChatMessage({
        role: 'assistant',
        content: msg,
        language: activeLang,
        error: true,
      })
      showToast(msg, 'error')
    } finally {
      setIsSending(false)
      inFlightRef.current = false
    }
  }

  const handleSubmit = (event: FormEvent) => {
    event.preventDefault()
    void submitMessage(input)
  }

  const handleKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault()
      void submitMessage(input)
    }
  }

  const handleLanguageChange = (lang: SupportedLanguage) => {
    updateSettings({ language: lang })
  }

  return (
    <div className="flex h-[calc(100vh-8.5rem)] min-h-[540px] flex-col overflow-hidden rounded-3xl border border-[#DCE7DD] bg-white shadow-[0_4px_24px_-12px_rgba(20,83,45,0.12)] dark:border-emerald-950 dark:bg-[#111c16]">
      {/* Chat Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#E3ECE4] bg-mint-50/60 px-4 py-3 sm:px-6 dark:border-emerald-950 dark:bg-[#0f1913]">
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-forest-800 text-white shadow-sm dark:bg-leaf-600">
            <Bot className="h-5 w-5" />
          </div>
          <div>
            <h2 className="font-display text-sm font-bold text-charcoal-900 sm:text-base dark:text-white">
              KrishiMitra AI Assistant
            </h2>
            <p className="flex items-center gap-1.5 text-[11px] text-charcoal-500 dark:text-emerald-200/70">
              <ShieldCheck className="h-3.5 w-3.5 text-leaf-600 dark:text-mint-300" />
              Groq LLM · {useRag ? `RAG Grounded (top ${topK})` : 'RAG Disabled'}
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {/* Language Switcher */}
          <div className="inline-flex items-center rounded-xl border border-[#CBD8CD] bg-white p-0.5 dark:border-emerald-900 dark:bg-[#0e1712]">
            <Globe2 className="mx-2 hidden h-3.5 w-3.5 text-charcoal-400 sm:block" />
            {(['en', 'hi', 'te'] as SupportedLanguage[]).map((code) => (
              <button
                key={code}
                type="button"
                onClick={() => handleLanguageChange(code)}
                className={`cursor-pointer rounded-lg px-2.5 py-1 text-xs font-semibold transition ${
                  settings.language === code
                    ? 'bg-forest-800 text-white dark:bg-leaf-600'
                    : 'text-charcoal-600 hover:bg-mint-50 dark:text-emerald-200/75 dark:hover:bg-forest-900/40'
                }`}
              >
                {LANGUAGE_OPTIONS[code].nativeLabel}
              </button>
            ))}
          </div>

          <Link to="/voice">
            <Button variant="secondary" size="sm" leftIcon={<Mic className="h-3.5 w-3.5" />}>
              <span className="hidden sm:inline">Voice Mode</span>
              <span className="sm:hidden">Voice</span>
            </Button>
          </Link>

          {chatMessages.length > 0 && (
            <Button
              variant="ghost"
              size="sm"
              leftIcon={<Trash2 className="h-3.5 w-3.5" />}
              onClick={() => {
                clearChatMessages()
                showToast('Chat history cleared.', 'info')
              }}
            >
              Clear
            </Button>
          )}
        </div>
      </div>

      {/* Compact Saved Conversations Bar (Authenticated) */}
      {isAuthenticated && (chatConversations.length > 0 || activeChatConversationId) && (
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#E3ECE4] bg-white px-4 py-2 text-xs sm:px-6 dark:border-emerald-950 dark:bg-[#111c16]">
          <div className="flex min-w-0 flex-1 items-center gap-2">
            <History className="h-3.5 w-3.5 shrink-0 text-forest-700 dark:text-mint-300" />
            <select
              aria-label="Saved chat conversations"
              value={activeChatConversationId ?? ''}
              disabled={chatHistoryLoading || isSending}
              onChange={(e) => {
                const nextId = e.target.value
                if (!nextId) {
                  startNewChatConversation()
                  return
                }
                void selectChatConversation(nextId).catch(() => {
                  showToast('Unable to load selected conversation.', 'error')
                })
              }}
              className="max-w-xs truncate rounded-lg border border-[#CBD8CD] bg-canvas px-2.5 py-1 text-xs text-charcoal-800 focus:border-forest-700 focus:outline-none dark:border-emerald-900 dark:bg-[#0e1712] dark:text-emerald-100"
            >
              {!activeChatConversationId && <option value="">New conversation</option>}
              {chatConversations.map((conv) => (
                <option key={conv.id} value={conv.id}>
                  {formatConversationDisplayTitle(conv.title, 'chat')} ({conv.message_count})
                </option>
              ))}
            </select>
          </div>
          <div className="flex items-center gap-1.5">
            <Button
              variant="outline"
              size="sm"
              leftIcon={<Plus className="h-3 w-3" />}
              disabled={isSending}
              onClick={() => {
                startNewChatConversation()
                setLastFailedMessage(null)
              }}
            >
              New
            </Button>
            {activeChatConversationId && (
              <Button
                variant="ghost"
                size="sm"
                leftIcon={<Trash2 className="h-3 w-3" />}
                disabled={isSending}
                onClick={() => {
                  void deleteChatConversationById(activeChatConversationId)
                    .then(() => showToast('Conversation deleted.', 'info'))
                    .catch(() => showToast('Unable to delete conversation.', 'error'))
                }}
              >
                Delete
              </Button>
            )}
          </div>
        </div>
      )}

      {/* Messages Area */}
      <div className="flex-1 overflow-y-auto px-4 py-5 sm:px-6">
        {chatHistoryLoading ? (
          <div className="flex h-full items-center justify-center gap-2 text-sm text-charcoal-500 dark:text-emerald-200/70">
            <Loader2 className="h-4 w-4 animate-spin text-forest-700 dark:text-mint-300" />
            <span>Loading saved conversation…</span>
          </div>
        ) : chatMessages.length === 0 ? (
          <div className="mx-auto flex h-full max-w-2xl flex-col items-center justify-center py-6 text-center">
            <div className="mb-4 flex h-14 w-14 items-center justify-center rounded-2xl bg-mint-100 text-forest-800 dark:bg-forest-900/70 dark:text-mint-300">
              <Sparkles className="h-7 w-7" />
            </div>
            <h3 className="font-display text-xl font-extrabold text-charcoal-900 sm:text-2xl dark:text-white">
              {langConfig.welcomeTitle}
            </h3>
            <p className="mt-2 max-w-lg text-sm leading-relaxed text-charcoal-500 dark:text-emerald-200/75">
              {langConfig.welcomeSubtitle}
            </p>

            <div className="mt-6 grid w-full gap-2.5 sm:grid-cols-2">
              {langConfig.suggestions.map((suggestion) => (
                <button
                  key={suggestion}
                  type="button"
                  onClick={() => void submitMessage(suggestion)}
                  className="cursor-pointer rounded-2xl border border-[#DCE7DD] bg-mint-50/50 p-3.5 text-left text-xs font-medium leading-relaxed text-charcoal-800 transition hover:border-leaf-500/60 hover:bg-mint-100/70 dark:border-emerald-900 dark:bg-[#0e1913] dark:text-emerald-100 dark:hover:border-leaf-500/60"
                >
                  {suggestion}
                </button>
              ))}
            </div>
          </div>
        ) : (
          <div className="mx-auto max-w-3xl space-y-5">
            {chatMessages.map((msg) => (
              <ChatBubble key={msg.id} message={msg} />
            ))}

            {isSending && (
              <div className="flex items-start gap-3">
                <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-forest-800 text-white dark:bg-leaf-600">
                  <Bot className="h-5 w-5" />
                </div>
                <div className="flex items-center gap-2.5 rounded-2xl rounded-tl-md border border-[#DCE7DD] bg-mint-50/60 px-4 py-3 text-sm text-charcoal-600 dark:border-emerald-950 dark:bg-[#0e1913] dark:text-emerald-200">
                  <Loader2 className="h-4 w-4 animate-spin text-forest-700 dark:text-mint-300" />
                  <span>
                    {useRag
                      ? 'Searching knowledge base and generating grounded reply…'
                      : 'Generating reply…'}
                  </span>
                </div>
              </div>
            )}
            {lastFailedMessage && !isSending && (
              <div className="flex justify-center">
                <Button
                  variant="outline"
                  size="sm"
                  onClick={() => void submitMessage(lastFailedMessage)}
                >
                  Retry last question
                </Button>
              </div>
            )}

            <div ref={bottomRef} />
          </div>
        )}
      </div>

      {/* Composer */}
      <form
        onSubmit={handleSubmit}
        className="border-t border-[#E3ECE4] bg-white px-4 py-3 sm:px-6 dark:border-emerald-950 dark:bg-[#0f1913]"
      >
        <div className="mx-auto max-w-3xl space-y-2">
          <div className="flex items-end gap-2.5">
            <textarea
              rows={1}
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={handleKeyDown}
              placeholder={langConfig.placeholder}
              disabled={isSending}
              maxLength={2000}
              className="max-h-32 min-h-[46px] flex-1 resize-y rounded-2xl border border-[#CBD8CD] bg-canvas px-4 py-3 text-sm text-charcoal-900 placeholder:text-charcoal-400 focus:border-forest-700 focus:bg-white focus:outline-none focus:ring-2 focus:ring-forest-700/15 disabled:opacity-60 dark:border-emerald-900 dark:bg-[#0e1712] dark:text-emerald-50 dark:placeholder:text-emerald-200/45"
            />
            <Button
              type="submit"
              size="md"
              disabled={!input.trim() || isSending}
              loading={isSending}
              className="h-[46px] w-[46px] shrink-0 rounded-2xl p-0 sm:w-auto sm:px-5"
              aria-label="Send message"
            >
              <Send className="h-4 w-4" />
              <span className="hidden sm:inline">Send</span>
            </Button>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-charcoal-500 dark:text-emerald-200/60">
            <span>{langConfig.languageHint}</span>
            <div className="flex items-center gap-3">
              <label className="inline-flex cursor-pointer items-center gap-1.5">
                <input
                  type="checkbox"
                  checked={useRag}
                  onChange={(e) => setUseRag(e.target.checked)}
                  className="rounded border-[#CBD8CD] text-forest-800"
                />
                <span>Use RAG</span>
              </label>
              {useRag && (
                <label className="inline-flex items-center gap-1">
                  <span>Passages:</span>
                  <select
                    value={topK}
                    onChange={(e) => setTopK(Number(e.target.value))}
                    className="rounded border border-[#CBD8CD] bg-white px-1.5 py-0.5 text-[11px] dark:border-emerald-900 dark:bg-[#111c16]"
                  >
                    {[2, 4, 6, 8].map((n) => (
                      <option key={n} value={n}>
                        {n}
                      </option>
                    ))}
                  </select>
                </label>
              )}
            </div>
          </div>
        </div>
      </form>
    </div>
  )
}
