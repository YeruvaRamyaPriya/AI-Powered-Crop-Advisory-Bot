import { useCallback, useEffect, useMemo, useRef, useState, type FormEvent } from 'react'
import { Link } from 'react-router-dom'
import {
  AlertTriangle,
  ArrowRight,
  Globe2,
  History,
  Loader2,
  Lock,
  MessageSquareText,
  Mic,
  MicOff,
  Pause,
  Play,
  Plus,
  RotateCcw,
  ScanSearch,
  Send,
  ShieldCheck,
  Sparkles,
  Trash2,
  Volume2,
  VolumeX,
} from 'lucide-react'
import { ChatBubble } from '../components/ChatBubble'
import { Logo } from '../components/Logo'
import { VoiceOrb } from '../components/VoiceOrb'
import { Badge } from '../components/ui/Badge'
import { Button } from '../components/ui/Button'
import { Card } from '../components/ui/Card'
import { useApp } from '../context/AppContext'
import { useToast } from '../context/ToastContext'
import { useSpeechRecognition } from '../hooks/useSpeechRecognition'
import { useSpeechSynthesis } from '../hooks/useSpeechSynthesis'
import { ApiClientError, sendChatMessage } from '../services'
import type { SupportedLanguage } from '../types/api'
import type { VoicePhase } from '../types/voice'
import { formatConversationDisplayTitle } from '../utils/chatHistory'
import { VOICE_LANGUAGE_CONFIG } from '../utils/voiceConfig'

function replyMentionsPhoto(text: string): boolean {
  return /\b(image|photo|picture|photograph|upload|leaf scan)\b|ఫోటో|చిత్రం|फोटो|तस्वीर|छवि/i.test(text)
}

export function VoiceAssistantPage() {
  const {
    isAuthenticated,
    settings,
    updateSettings,
    voiceMessages,
    voiceConversations,
    activeVoiceConversationId,
    voiceHistoryLoading,
    addVoiceMessage,
    clearVoiceMessages,
    selectVoiceConversation,
    startNewVoiceConversation,
    persistConversationMessage,
  } = useApp()
  const { showToast } = useToast()

  const language = settings.language
  const langConfig = VOICE_LANGUAGE_CONFIG[language]

  const [isSending, setIsSending] = useState(false)
  const [textInput, setTextInput] = useState('')
  const [autoSpeak, setAutoSpeak] = useState(settings.voiceAutoSpeak)
  const [muted, setMuted] = useState(settings.voiceMuted)
  const [useRag, setUseRag] = useState(settings.useRagByDefault)
  const [topK, setTopK] = useState(settings.defaultTopK)
  const [activeTranscript, setActiveTranscript] = useState('')
  const [apiError, setApiError] = useState<string | null>(null)
  const [lastFailedQuestion, setLastFailedQuestion] = useState<string | null>(null)

  const inFlightRef = useRef(false)
  const lastSubmissionRef = useRef<{ text: string; at: number } | null>(null)
  const historyEndRef = useRef<HTMLDivElement>(null)

  const tts = useSpeechSynthesis(language)

  const sendVoiceQuestion = useCallback(
    async (rawText: string) => {
      const cleaned = rawText.trim()
      if (!cleaned) return

      // Guard against duplicate API submissions (e.g., rapid taps or double recognition end events)
      const now = Date.now()
      if (inFlightRef.current) return
      if (
        lastSubmissionRef.current &&
        lastSubmissionRef.current.text === cleaned &&
        now - lastSubmissionRef.current.at < 2500
      ) {
        return
      }

      inFlightRef.current = true
      lastSubmissionRef.current = { text: cleaned, at: now }
      setApiError(null)
      setLastFailedQuestion(null)
      setActiveTranscript(cleaned)
      tts.stop()

      const userEntry = addVoiceMessage({
        role: 'user',
        content: cleaned,
        language,
      })

      let targetConversationId: string | null = activeVoiceConversationId
      const userSavePromise = isAuthenticated
        ? persistConversationMessage('voice', {
            conversationId: targetConversationId,
            firstMessageTitle: cleaned,
            tempId: userEntry.id,
            role: 'user',
            content: cleaned,
            language,
          })
            .then((res) => {
              targetConversationId = res.conversationId
              return res
            })
            .catch(() => {
              showToast('Could not save voice message to history.', 'info')
              return { conversationId: null, messageId: null, saved: false }
            })
        : Promise.resolve({ conversationId: null, messageId: null, saved: false })

      setIsSending(true)
      try {
        const response = await sendChatMessage({
          message: cleaned,
          top_k: topK,
          use_rag: useRag,
        })

        const assistantEntry = addVoiceMessage({
          role: 'assistant',
          content: response.reply,
          language,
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
            await persistConversationMessage('voice', {
              conversationId: convIdForReply,
              tempId: assistantEntry.id,
              role: 'assistant',
              content: response.reply,
              language,
              model: response.model,
              ragGrounded: response.rag_grounded,
              knowledgeBaseStatus: response.knowledge_base_status,
              sources: response.sources,
              evidenceNotice: response.evidence_notice,
            }).catch(() => {
              showToast('Reply shown, but failed to save to voice history.', 'info')
            })
          }
        }

        if (autoSpeak && !muted) {
          const started = tts.speak(response.reply, language)
          if (!started && language !== 'en' && tts.voiceMatchQuality === 'unavailable') {
            showToast(VOICE_LANGUAGE_CONFIG[language].noVoiceWarning, 'info')
          }
        }
      } catch (err) {
        const apiErr = err instanceof ApiClientError ? err : null
        const msg =
          apiErr?.message ||
          'Unable to reach the KrishiMitra AI chat service. Please check if the backend is running.'
        setApiError(msg)
        setLastFailedQuestion(cleaned)
        addVoiceMessage({
          role: 'assistant',
          content: msg,
          language,
          error: true,
        })
        showToast(msg, 'error')
      } finally {
        setIsSending(false)
        inFlightRef.current = false
      }
    },
    [
      activeVoiceConversationId,
      addVoiceMessage,
      autoSpeak,
      isAuthenticated,
      language,
      muted,
      persistConversationMessage,
      showToast,
      topK,
      tts,
      useRag,
    ],
  )

  const stt = useSpeechRecognition({
    lang: langConfig.speechLang,
    onFinalTranscript: (transcript) => {
      void sendVoiceQuestion(transcript)
    },
    onError: (msg) => {
      if (msg) showToast(msg, 'error')
    },
  })

  // Keep local settings synced with persisted preferences
  const toggleAutoSpeak = () => {
    const next = !autoSpeak
    setAutoSpeak(next)
    updateSettings({ voiceAutoSpeak: next })
    if (!next && tts.isSpeaking) {
      tts.stop()
    }
  }

  const toggleMute = () => {
    const next = !muted
    setMuted(next)
    updateSettings({ voiceMuted: next })
    if (next && tts.isSpeaking) {
      tts.stop()
    }
  }

  const handleLanguageChange = (nextLang: SupportedLanguage) => {
    if (nextLang === language) return
    stt.abortListening()
    tts.stop()
    stt.clearError()
    tts.clearError()
    setApiError(null)
    updateSettings({ language: nextLang })
  }

  const lastUserMessage = useMemo(
    () => [...voiceMessages].reverse().find((m) => m.role === 'user') ?? null,
    [voiceMessages],
  )

  const lastAssistantMessage = useMemo(
    () => [...voiceMessages].reverse().find((m) => m.role === 'assistant' && !m.error) ?? null,
    [voiceMessages],
  )

  useEffect(() => {
    historyEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [voiceMessages, isSending])

  const phase: VoicePhase = useMemo(() => {
    if (stt.isRequestingPermission) return 'requesting_permission'
    if (stt.isListening) return 'listening'
    if (isSending) return 'processing'
    if (tts.isPaused) return 'paused'
    if (tts.isSpeaking) return 'speaking'
    if (stt.error || apiError) return 'error'
    return 'idle'
  }, [apiError, isSending, stt.error, stt.isListening, stt.isRequestingPermission, tts.isPaused, tts.isSpeaking])

  const statusText = useMemo(() => {
    switch (phase) {
      case 'requesting_permission':
        return 'Requesting microphone permission…'
      case 'listening':
        return langConfig.listeningLabel
      case 'processing':
        return langConfig.processingLabel
      case 'speaking':
        return langConfig.speakingLabel
      case 'paused':
        return langConfig.pausedLabel
      case 'error':
        return 'Needs attention'
      default:
        return langConfig.readyLabel
    }
  }, [langConfig, phase])

  const handleOrbClick = () => {
    setApiError(null)
    stt.clearError()
    tts.clearError()

    if (stt.isListening) {
      stt.stopListening()
      return
    }
    if (tts.isPaused) {
      tts.resume()
      return
    }
    if (tts.isSpeaking) {
      tts.stop()
      return
    }
    if (isSending || stt.isRequestingPermission) {
      return
    }

    void stt.startListening()
  }

  const handleReplay = () => {
    if (!lastAssistantMessage) return
    if (muted) {
      setMuted(false)
      updateSettings({ voiceMuted: false })
    }
    stt.abortListening()
    const started = tts.speak(lastAssistantMessage.content, lastAssistantMessage.language)
    if (!started && tts.voiceMatchQuality === 'unavailable') {
      showToast(VOICE_LANGUAGE_CONFIG[lastAssistantMessage.language].noVoiceWarning, 'info')
    }
  }

  const handleTextSubmit = (event: FormEvent) => {
    event.preventDefault()
    const trimmed = textInput.trim()
    if (!trimmed || isSending) return
    setTextInput('')
    stt.abortListening()
    void sendVoiceQuestion(trimmed)
  }

  const handleClear = () => {
    stt.abortListening()
    tts.stop()
    setActiveTranscript('')
    setApiError(null)
    stt.clearError()
    tts.clearError()
    clearVoiceMessages()
    showToast('Voice conversation cleared.', 'info')
  }

  const displayedQuestion =
    stt.interimTranscript || stt.lastFinalTranscript || activeTranscript || lastUserMessage?.content || ''

  const showTtsUnavailableNotice =
    tts.isSupported && tts.voicesLoaded && tts.voiceMatchQuality === 'unavailable'

  return (
    <div className="mx-auto max-w-5xl space-y-6 pb-8 animate-fade-up">
      {/* Top Header */}
      <Card className="bg-gradient-to-br from-white via-mint-50/60 to-mint-100/40 dark:from-[#111c16] dark:via-[#0f1c14] dark:to-[#13251a]">
        <div className="flex flex-col justify-between gap-4 md:flex-row md:items-center">
          <div className="space-y-1.5">
            <div className="flex flex-wrap items-center gap-2.5">
              <Logo size="sm" />
              <Badge variant="green">
                <Sparkles className="h-3 w-3" />
                Voice Assistant
              </Badge>
            </div>
            <h2 className="font-display text-2xl font-extrabold tracking-tight text-charcoal-900 dark:text-white">
              Multilingual AI Voice Assistant
            </h2>
            <p className="max-w-xl text-sm text-charcoal-500 dark:text-emerald-200/75">
              Speak your farming questions in English, हिन्दी, or తెలుగు. Powered by the same
              RAG-grounded Groq backend as the text chatbot.
            </p>
          </div>

          <div className="flex flex-col items-start gap-2.5 md:items-end">
            {/* Language selector */}
            <div
              role="group"
              aria-label="Select voice language"
              className="inline-flex items-center rounded-xl border border-[#CBD8CD] bg-white p-1 shadow-xs dark:border-emerald-900 dark:bg-[#0e1712]"
            >
              <Globe2 className="mx-2 hidden h-4 w-4 text-charcoal-400 sm:block" />
              {(['en', 'hi', 'te'] as SupportedLanguage[]).map((code) => (
                <button
                  key={code}
                  type="button"
                  onClick={() => handleLanguageChange(code)}
                  className={`cursor-pointer rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                    language === code
                      ? 'bg-forest-800 text-white shadow-sm dark:bg-leaf-600'
                      : 'text-charcoal-700 hover:bg-mint-50 dark:text-emerald-100/80 dark:hover:bg-forest-900/40'
                  }`}
                >
                  {VOICE_LANGUAGE_CONFIG[code].nativeLabel}
                </button>
              ))}
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <Badge variant={stt.isSupported ? 'green' : 'amber'} className="text-[11px]">
                {stt.isSupported ? `STT: ${langConfig.speechLang}` : 'STT Unsupported'}
              </Badge>
              <Badge
                variant={
                  !tts.isSupported
                    ? 'amber'
                    : tts.voiceMatchQuality === 'exact'
                      ? 'green'
                      : tts.voiceMatchQuality === 'fallback_lang'
                        ? 'blue'
                        : 'amber'
                }
                className="text-[11px]"
              >
                {!tts.isSupported
                  ? 'TTS Unsupported'
                  : tts.voiceMatchQuality === 'unavailable' && tts.voicesLoaded
                    ? `No ${langConfig.label} Voice`
                    : `TTS Ready`}
              </Badge>
              <Link
                to="/chat"
                className="inline-flex items-center gap-1 rounded-full border border-[#CBD8CD] bg-white px-2.5 py-0.5 text-[11px] font-semibold text-charcoal-700 transition hover:bg-mint-50 dark:border-emerald-900 dark:bg-[#0e1712] dark:text-emerald-100"
              >
                <MessageSquareText className="h-3 w-3" />
                Text Chat
              </Link>
            </div>
          </div>
        </div>
      </Card>

      {/* Browser / Voice Compatibility Notices */}
      {(!stt.isSupported || showTtsUnavailableNotice) && (
        <div className="space-y-2">
          {!stt.isSupported && (
            <div className="flex items-start gap-2.5 rounded-2xl border border-amber-200 bg-amber-50/90 px-4 py-3 text-xs leading-relaxed text-amber-950 dark:border-amber-800/70 dark:bg-amber-950/40 dark:text-amber-100">
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600 dark:text-amber-400" />
              <p>
                <strong>Speech recognition unavailable:</strong> This browser does not support the
                Web Speech Recognition API. Use Google Chrome or Microsoft Edge for voice input, or
                type your question in the text fallback box below.
              </p>
            </div>
          )}
          {showTtsUnavailableNotice && (
            <div className="flex items-start gap-2.5 rounded-2xl border border-amber-200 bg-amber-50/90 px-4 py-3 text-xs leading-relaxed text-amber-950 dark:border-amber-800/70 dark:bg-amber-950/40 dark:text-amber-100">
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600 dark:text-amber-400" />
              <p>{langConfig.noVoiceWarning}</p>
            </div>
          )}
        </div>
      )}

      {/* Center Interactive Voice Stage */}
      <Card className="relative overflow-hidden py-8 sm:py-10">
        <div
          aria-hidden="true"
          className="pointer-events-none absolute -right-16 -top-16 h-56 w-56 rounded-full bg-mint-100/70 blur-3xl dark:bg-forest-900/30"
        />
        <div
          aria-hidden="true"
          className="pointer-events-none absolute -bottom-16 -left-16 h-56 w-56 rounded-full bg-leaf-400/15 blur-3xl dark:bg-leaf-600/10"
        />

        <div className="relative z-10 flex flex-col items-center text-center">
          {/* Status Pill */}
          <div
            aria-live="polite"
            className={`mb-4 inline-flex items-center gap-2 rounded-full border px-4 py-1.5 text-xs font-semibold transition ${
              phase === 'listening'
                ? 'border-leaf-500/40 bg-mint-100 text-forest-900 dark:border-mint-300/40 dark:bg-emerald-950 dark:text-mint-200'
                : phase === 'speaking'
                  ? 'border-forest-700/30 bg-emerald-50 text-forest-900 dark:border-emerald-700 dark:bg-emerald-950/70 dark:text-emerald-200'
                  : phase === 'processing' || phase === 'requesting_permission'
                    ? 'border-sky-200 bg-sky-50 text-sky-800 dark:border-sky-800 dark:bg-sky-950/50 dark:text-sky-200'
                    : phase === 'paused'
                      ? 'border-amber-200 bg-amber-50 text-amber-800 dark:border-amber-800 dark:bg-amber-950/50 dark:text-amber-200'
                      : phase === 'error'
                        ? 'border-red-200 bg-red-50 text-red-700 dark:border-red-800 dark:bg-red-950/50 dark:text-red-200'
                        : 'border-[#DCE7DD] bg-white text-charcoal-700 dark:border-emerald-900 dark:bg-[#0e1712] dark:text-emerald-100'
            }`}
          >
            <span
              className={`h-2 w-2 rounded-full ${
                phase === 'listening'
                  ? 'animate-ping bg-leaf-600 dark:bg-mint-300'
                  : phase === 'speaking'
                    ? 'animate-pulse bg-emerald-600'
                    : phase === 'processing' || phase === 'requesting_permission'
                      ? 'animate-pulse bg-sky-500'
                      : phase === 'paused'
                        ? 'bg-amber-500'
                        : phase === 'error'
                          ? 'bg-red-500'
                          : 'bg-charcoal-400'
              }`}
            />
            <span>{statusText}</span>
          </div>

          {/* Animated Microphone & Waveform */}
          <VoiceOrb
            phase={phase}
            disabled={isSending || stt.isRequestingPermission}
            onClick={handleOrbClick}
          />

          <p className="mt-3 max-w-md text-xs text-charcoal-500 dark:text-emerald-200/70">
            {stt.isListening
              ? 'Speak naturally, then pause or tap Stop when finished.'
              : langConfig.tapHint}
          </p>

          {/* Active Control Strip */}
          <div className="mt-6 flex flex-wrap items-center justify-center gap-2.5">
            {stt.isListening ? (
              <Button
                variant="danger"
                size="sm"
                leftIcon={<MicOff className="h-4 w-4" />}
                onClick={stt.stopListening}
              >
                Stop Listening
              </Button>
            ) : (
              <Button
                size="sm"
                disabled={isSending || stt.isRequestingPermission}
                leftIcon={<Mic className="h-4 w-4" />}
                onClick={() => {
                  tts.stop()
                  setApiError(null)
                  void stt.startListening()
                }}
              >
                Start Listening
              </Button>
            )}

            {tts.isSpeaking && !tts.isPaused && (
              <Button
                variant="secondary"
                size="sm"
                leftIcon={<Pause className="h-4 w-4" />}
                onClick={tts.pause}
              >
                Pause Speech
              </Button>
            )}

            {tts.isPaused && (
              <Button
                variant="secondary"
                size="sm"
                leftIcon={<Play className="h-4 w-4" />}
                onClick={tts.resume}
              >
                Resume Speech
              </Button>
            )}

            <Button
              variant="outline"
              size="sm"
              disabled={!lastAssistantMessage}
              leftIcon={<RotateCcw className="h-4 w-4" />}
              onClick={handleReplay}
            >
              Replay
            </Button>

            <Button
              variant={muted ? 'secondary' : 'outline'}
              size="sm"
              leftIcon={muted ? <VolumeX className="h-4 w-4" /> : <Volume2 className="h-4 w-4" />}
              onClick={toggleMute}
              aria-pressed={muted}
            >
              {muted ? 'Unmute' : 'Mute'}
            </Button>

            <Button
              variant={autoSpeak ? 'secondary' : 'ghost'}
              size="sm"
              onClick={toggleAutoSpeak}
              aria-pressed={autoSpeak}
            >
              Auto-speak: {autoSpeak ? 'On' : 'Off'}
            </Button>

            {voiceMessages.length > 0 && (
              <Button
                variant="ghost"
                size="sm"
                leftIcon={<Trash2 className="h-4 w-4" />}
                onClick={handleClear}
              >
                Clear
              </Button>
            )}
          </div>

          {/* Errors */}
          {(stt.error || tts.error || apiError) && (
            <div
              role="alert"
              className="mt-5 flex w-full max-w-xl flex-wrap items-center justify-between gap-3 rounded-xl border border-red-200 bg-red-50/90 px-4 py-3 text-left text-xs leading-relaxed text-red-900 dark:border-red-800/80 dark:bg-red-950/50 dark:text-red-100"
            >
              <span className="flex-1">{stt.error || tts.error || apiError}</span>
              {apiError && lastFailedQuestion && !isSending && (
                <Button
                  variant="outline"
                  size="sm"
                  onClick={() => void sendVoiceQuestion(lastFailedQuestion)}
                >
                  Retry
                </Button>
              )}
            </div>
          )}

          {/* Live Recognized Question / Latest Transcript */}
          {(displayedQuestion || stt.interimTranscript) && (
            <div className="mt-6 w-full max-w-2xl rounded-2xl border border-[#DCE7DD] bg-mint-50/60 p-4 text-left dark:border-emerald-900 dark:bg-[#0e1913]">
              <p className="text-[11px] font-semibold uppercase tracking-wider text-forest-800 dark:text-mint-300">
                {stt.isListening ? 'Hearing you say…' : 'Recognized Farmer Question'}
              </p>
              <p className="mt-1 text-sm font-medium leading-relaxed text-charcoal-900 dark:text-white">
                “{displayedQuestion}”
              </p>
            </div>
          )}
        </div>
      </Card>

      {/* Latest AI Response highlight with Diagnose shortcut if relevant */}
      {lastAssistantMessage && (
        <Card className="space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <ShieldCheck className="h-5 w-5 text-forest-700 dark:text-mint-300" />
              <h3 className="font-display text-base font-bold text-charcoal-900 dark:text-white">
                Latest AI Response
              </h3>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              {replyMentionsPhoto(lastAssistantMessage.content) && (
                <Link to="/diagnose">
                  <Button
                    variant="secondary"
                    size="sm"
                    leftIcon={<ScanSearch className="h-3.5 w-3.5" />}
                    rightIcon={<ArrowRight className="h-3.5 w-3.5" />}
                  >
                    Upload Plant Photo
                  </Button>
                </Link>
              )}
              <Button
                variant="outline"
                size="sm"
                leftIcon={<Volume2 className="h-3.5 w-3.5" />}
                onClick={handleReplay}
              >
                Listen Again
              </Button>
            </div>
          </div>

          <ChatBubble message={lastAssistantMessage} />
        </Card>
      )}

      {/* Sample Voice Prompts when empty */}
      {voiceMessages.length === 0 && (
        <Card className="space-y-3">
          <p className="text-xs font-semibold uppercase tracking-wider text-charcoal-500 dark:text-emerald-200/65">
            Try asking ({langConfig.label})
          </p>
          <div className="grid gap-2.5 sm:grid-cols-3">
            {langConfig.samplePrompts.map((prompt) => (
              <button
                key={prompt}
                type="button"
                disabled={isSending}
                onClick={() => void sendVoiceQuestion(prompt)}
                className="cursor-pointer rounded-xl border border-[#DCE7DD] bg-canvas p-3.5 text-left text-xs font-medium leading-relaxed text-charcoal-800 transition hover:border-leaf-500/60 hover:bg-mint-50 dark:border-emerald-900 dark:bg-[#0e1913] dark:text-emerald-100 dark:hover:border-leaf-500/60"
              >
                “{prompt}”
              </button>
            ))}
          </div>
        </Card>
      )}

      {/* Full Voice Conversation History */}
      {(voiceMessages.length > 0 || voiceConversations.length > 0 || voiceHistoryLoading) && (
        <Card className="space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="font-display text-base font-bold text-charcoal-900 dark:text-white">
              Conversation History ({voiceMessages.length})
            </h3>
            <div className="flex flex-wrap items-center gap-2">
              {isAuthenticated && voiceConversations.length > 0 && (
                <>
                  <div className="flex items-center gap-1.5">
                    <History className="h-3.5 w-3.5 text-forest-700 dark:text-mint-300" />
                    <select
                      aria-label="Saved voice conversations"
                      value={activeVoiceConversationId ?? ''}
                      disabled={voiceHistoryLoading || isSending}
                      onChange={(e) => {
                        const nextId = e.target.value
                        if (!nextId) {
                          startNewVoiceConversation()
                          return
                        }
                        void selectVoiceConversation(nextId).catch(() => {
                          showToast('Unable to load selected voice conversation.', 'error')
                        })
                      }}
                      className="max-w-[200px] truncate rounded-lg border border-[#CBD8CD] bg-canvas px-2 py-1 text-xs text-charcoal-800 focus:border-forest-700 focus:outline-none dark:border-emerald-900 dark:bg-[#0e1712] dark:text-emerald-100"
                    >
                      {!activeVoiceConversationId && <option value="">New voice session</option>}
                      {voiceConversations.map((conv) => (
                        <option key={conv.id} value={conv.id}>
                          {formatConversationDisplayTitle(conv.title, 'voice')} ({conv.message_count})
                        </option>
                      ))}
                    </select>
                  </div>
                  <Button
                    variant="outline"
                    size="sm"
                    leftIcon={<Plus className="h-3 w-3" />}
                    disabled={isSending}
                    onClick={() => {
                      stt.abortListening()
                      tts.stop()
                      setActiveTranscript('')
                      startNewVoiceConversation()
                    }}
                  >
                    New
                  </Button>
                </>
              )}
              <span className="text-xs text-charcoal-400">Text only · No audio stored</span>
            </div>
          </div>

          {voiceHistoryLoading ? (
            <div className="flex items-center justify-center gap-2 py-6 text-sm text-charcoal-500 dark:text-emerald-200/70">
              <Loader2 className="h-4 w-4 animate-spin text-forest-700 dark:text-mint-300" />
              <span>Loading voice history…</span>
            </div>
          ) : (
            <div className="max-h-[420px] space-y-5 overflow-y-auto pr-1">
              {voiceMessages.map((msg) => (
                <ChatBubble key={msg.id} message={msg} />
              ))}
              <div ref={historyEndRef} />
            </div>
          )}
        </Card>
      )}

      {/* Bottom Text Input Fallback & RAG controls */}
      <Card className="space-y-3">
        <form onSubmit={handleTextSubmit} className="flex flex-col gap-2.5 sm:flex-row">
          <input
            type="text"
            value={textInput}
            onChange={(e) => setTextInput(e.target.value)}
            placeholder={langConfig.fallbackPlaceholder}
            disabled={isSending}
            maxLength={2000}
            className="flex-1 rounded-xl border border-[#CBD8CD] bg-canvas px-4 py-3 text-sm text-charcoal-900 placeholder:text-charcoal-400 focus:border-forest-700 focus:bg-white focus:outline-none focus:ring-2 focus:ring-forest-700/15 disabled:opacity-60 dark:border-emerald-900 dark:bg-[#0e1712] dark:text-emerald-50"
          />
          <Button
            type="submit"
            disabled={!textInput.trim() || isSending}
            loading={isSending}
            leftIcon={<Send className="h-4 w-4" />}
          >
            Ask
          </Button>
        </form>

        <div className="flex flex-wrap items-center justify-between gap-3 text-[11px] text-charcoal-500 dark:text-emerald-200/65">
          <span className="inline-flex items-center gap-1.5">
            <Lock className="h-3.5 w-3.5 text-forest-700 dark:text-mint-300" />
            Privacy: Microphone activates only on tap, never records in the background, and stores
            no audio.
          </span>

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
      </Card>
    </div>
  )
}
