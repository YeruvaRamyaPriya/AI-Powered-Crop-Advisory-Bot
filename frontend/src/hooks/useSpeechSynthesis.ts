import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import type { SupportedLanguage } from '../types/api'
import type { VoiceMatchQuality } from '../types/voice'
import { sanitizeForSpeech, VOICE_LANGUAGE_CONFIG } from '../utils/voiceConfig'

function findMatchingVoice(
  voices: SpeechSynthesisVoice[],
  language: SupportedLanguage,
): { voice: SpeechSynthesisVoice | null; quality: VoiceMatchQuality } {
  if (voices.length === 0) return { voice: null, quality: 'unavailable' }

  const config = VOICE_LANGUAGE_CONFIG[language]
  const exactTarget = config.speechLang.toLowerCase()

  const exact = voices.find((v) => v.lang.toLowerCase().replace('_', '-') === exactTarget)
  if (exact) return { voice: exact, quality: 'exact' }

  for (const prefix of config.voicePrefixes) {
    const match = voices.find((v) => v.lang.toLowerCase().replace('_', '-').startsWith(prefix))
    if (match) {
      return {
        voice: match,
        quality: prefix === config.voicePrefixes[0] ? 'exact' : 'fallback_lang',
      }
    }
  }

  return { voice: null, quality: 'unavailable' }
}

export function useSpeechSynthesis(language: SupportedLanguage) {
  const isSupported =
    typeof window !== 'undefined' &&
    'speechSynthesis' in window &&
    typeof SpeechSynthesisUtterance !== 'undefined'

  const [voices, setVoices] = useState<SpeechSynthesisVoice[]>(() =>
    isSupported ? window.speechSynthesis.getVoices() : [],
  )
  const [isSpeaking, setIsSpeaking] = useState(false)
  const [isPaused, setIsPaused] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [activeText, setActiveText] = useState<string | null>(null)
  const mountedRef = useRef(true)

  useEffect(() => {
    if (!isSupported) return
    const loadVoices = () => {
      if (!mountedRef.current) return
      setVoices(window.speechSynthesis.getVoices())
    }
    loadVoices()
    window.speechSynthesis.addEventListener('voiceschanged', loadVoices)
    return () => {
      window.speechSynthesis.removeEventListener('voiceschanged', loadVoices)
    }
  }, [isSupported])

  const stop = useCallback(() => {
    if (!isSupported) return
    try {
      window.speechSynthesis.cancel()
    } catch {
      // Ignore cancel errors
    }
    if (mountedRef.current) {
      setIsSpeaking(false)
      setIsPaused(false)
      setActiveText(null)
    }
  }, [isSupported])

  // Cleanup on unmount
  useEffect(() => {
    mountedRef.current = true
    return () => {
      mountedRef.current = false
      if (isSupported) {
        try {
          window.speechSynthesis.cancel()
        } catch {
          // Ignore
        }
      }
    }
  }, [isSupported])

  const voiceMatch = useMemo(() => findMatchingVoice(voices, language), [voices, language])

  const speak = useCallback(
    (rawText: string, overrideLang?: SupportedLanguage): boolean => {
      if (!isSupported) {
        setError('Text-to-speech is not supported in this browser. Read the response on screen.')
        return false
      }

      const targetLang = overrideLang ?? language
      const cleanText = sanitizeForSpeech(rawText)
      if (!cleanText) return false

      const match = findMatchingVoice(voices, targetLang)
      // Never pretend a Hindi/Telugu response was read aloud in the wrong language if no voice exists
      if (voices.length > 0 && !match.voice && targetLang !== 'en') {
        const msg = VOICE_LANGUAGE_CONFIG[targetLang].noVoiceWarning
        setError(msg)
        return false
      }

      try {
        window.speechSynthesis.cancel()
      } catch {
        // Ignore
      }

      setError(null)
      const utterance = new SpeechSynthesisUtterance(cleanText)
      utterance.lang = match.voice?.lang ?? VOICE_LANGUAGE_CONFIG[targetLang].speechLang
      if (match.voice) {
        utterance.voice = match.voice
      }
      utterance.rate = targetLang === 'en' ? 0.98 : 0.94
      utterance.pitch = 1.0

      utterance.onstart = () => {
        if (!mountedRef.current) return
        setIsSpeaking(true)
        setIsPaused(false)
        setActiveText(cleanText)
      }

      utterance.onend = () => {
        if (!mountedRef.current) return
        setIsSpeaking(false)
        setIsPaused(false)
        setActiveText(null)
      }

      utterance.onerror = (event) => {
        if (!mountedRef.current) return
        setIsSpeaking(false)
        setIsPaused(false)
        setActiveText(null)
        if (event.error !== 'interrupted' && event.error !== 'canceled') {
          setError(
            `Audio playback failed (${event.error}). You can read the complete response below.`,
          )
        }
      }

      try {
        window.speechSynthesis.speak(utterance)
        return true
      } catch {
        setError('Could not start speech playback on this browser.')
        return false
      }
    },
    [isSupported, language, voices],
  )

  const pause = useCallback(() => {
    if (!isSupported || !isSpeaking || isPaused) return
    try {
      window.speechSynthesis.pause()
      setIsPaused(true)
    } catch {
      // Ignore
    }
  }, [isSupported, isPaused, isSpeaking])

  const resume = useCallback(() => {
    if (!isSupported || !isPaused) return
    try {
      window.speechSynthesis.resume()
      setIsPaused(false)
    } catch {
      // Ignore
    }
  }, [isSupported, isPaused])

  const clearError = useCallback(() => setError(null), [])

  return {
    isSupported,
    isSpeaking,
    isPaused,
    activeText,
    error,
    voicesLoaded: voices.length > 0,
    matchedVoice: voiceMatch.voice,
    voiceMatchQuality: voiceMatch.quality,
    speak,
    pause,
    resume,
    stop,
    clearError,
  }
}
