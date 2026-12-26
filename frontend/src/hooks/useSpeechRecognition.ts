import { useCallback, useEffect, useRef, useState } from 'react'
import type {
  SpeechRecognitionConstructor,
  SpeechRecognitionErrorEventLike,
  SpeechRecognitionEventLike,
  SpeechRecognitionLike,
} from '../types/voice'

function getSpeechRecognitionCtor(): SpeechRecognitionConstructor | null {
  if (typeof window === 'undefined') return null
  return window.SpeechRecognition ?? window.webkitSpeechRecognition ?? null
}

function mapRecognitionError(errorCode: string, lang: string): string {
  switch (errorCode) {
    case 'not-allowed':
    case 'service-not-allowed':
      return 'Microphone permission was denied. Please allow microphone access in your browser settings or use the text input below.'
    case 'audio-capture':
      return 'No working microphone was detected on this device. Please connect a microphone or use the text input below.'
    case 'no-speech':
      return 'No speech was detected. Please tap the microphone and speak closer to the mic.'
    case 'network':
      return 'Speech recognition could not reach the browser speech service. Check your internet connection or use the text input below.'
    case 'language-not-supported':
      return `Speech recognition for language "${lang}" is not supported by this browser. Try typing your question or switching language.`
    case 'aborted':
      return ''
    default:
      return `Speech recognition error (${errorCode}). Please try again or use the text input below.`
  }
}

export interface UseSpeechRecognitionOptions {
  lang: string
  onFinalTranscript: (transcript: string) => void
  onError?: (message: string) => void
}

export function useSpeechRecognition({
  lang,
  onFinalTranscript,
  onError,
}: UseSpeechRecognitionOptions) {
  const ctor = getSpeechRecognitionCtor()
  const isSupported = ctor !== null

  const [isRequestingPermission, setIsRequestingPermission] = useState(false)
  const [isListening, setIsListening] = useState(false)
  const [interimTranscript, setInterimTranscript] = useState('')
  const [lastFinalTranscript, setLastFinalTranscript] = useState('')
  const [error, setError] = useState<string | null>(null)
  const [permissionDenied, setPermissionDenied] = useState(false)

  const recognitionRef = useRef<SpeechRecognitionLike | null>(null)
  const finalCallbackRef = useRef(onFinalTranscript)
  const errorCallbackRef = useRef(onError)
  const emittedFinalRef = useRef(false)
  const collectedFinalRef = useRef('')
  const mountedRef = useRef(true)

  useEffect(() => {
    finalCallbackRef.current = onFinalTranscript
  }, [onFinalTranscript])

  useEffect(() => {
    errorCallbackRef.current = onError
  }, [onError])

  const cleanupRecognition = useCallback((abort = false) => {
    const rec = recognitionRef.current
    if (!rec) return
    rec.onstart = null
    rec.onend = null
    rec.onerror = null
    rec.onresult = null
    try {
      if (abort) rec.abort()
      else rec.stop()
    } catch {
      // Ignore already-stopped errors
    }
    recognitionRef.current = null
  }, [])

  const stopListening = useCallback(() => {
    cleanupRecognition(false)
    if (mountedRef.current) {
      setIsListening(false)
      setIsRequestingPermission(false)
    }
  }, [cleanupRecognition])

  const abortListening = useCallback(() => {
    cleanupRecognition(true)
    if (mountedRef.current) {
      setIsListening(false)
      setIsRequestingPermission(false)
      setInterimTranscript('')
    }
  }, [cleanupRecognition])

  // Ensure recognition stops cleanly if the selected language changes while listening
  useEffect(() => {
    if (isListening || isRequestingPermission) {
      abortListening()
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [lang])

  // Full cleanup on unmount
  useEffect(() => {
    mountedRef.current = true
    return () => {
      mountedRef.current = false
      cleanupRecognition(true)
    }
  }, [cleanupRecognition])

  const startListening = useCallback(async () => {
    const RecognitionCtor = getSpeechRecognitionCtor()
    if (!RecognitionCtor) {
      const msg =
        'Your browser does not support Web Speech Recognition. Please use Google Chrome, Microsoft Edge, or type your question below.'
      setError(msg)
      errorCallbackRef.current?.(msg)
      return false
    }

    if (isListening || isRequestingPermission) return false

    setError(null)
    setInterimTranscript('')
    setLastFinalTranscript('')
    collectedFinalRef.current = ''
    emittedFinalRef.current = false
    setPermissionDenied(false)

    // Explicitly request mic permission first (only when user taps mic).
    // Stop stream tracks immediately so we never hold an open recording stream.
    if (navigator.mediaDevices && typeof navigator.mediaDevices.getUserMedia === 'function') {
      setIsRequestingPermission(true)
      try {
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true })
        stream.getTracks().forEach((track) => track.stop())
      } catch (permErr) {
        if (!mountedRef.current) return false
        setIsRequestingPermission(false)
        const errName = permErr instanceof Error ? permErr.name : ''
        const isDenied = errName === 'NotAllowedError' || errName === 'PermissionDeniedError'
        setPermissionDenied(isDenied)
        const msg = isDenied
          ? 'Microphone access was blocked. Allow microphone permission in your browser address bar, or use the text input below.'
          : errName === 'NotFoundError'
            ? 'No microphone device found. Connect a microphone or type your question below.'
            : 'Could not access the microphone. Check device permissions or use the text input below.'
        setError(msg)
        errorCallbackRef.current?.(msg)
        return false
      }
      if (!mountedRef.current) return false
      setIsRequestingPermission(false)
    }

    cleanupRecognition(true)

    const recognition = new RecognitionCtor()
    recognition.lang = lang
    recognition.continuous = false // Single-utterance only; never record in background
    recognition.interimResults = true
    recognition.maxAlternatives = 1

    recognition.onstart = () => {
      if (!mountedRef.current) return
      setIsListening(true)
    }

    recognition.onresult = (event: SpeechRecognitionEventLike) => {
      if (!mountedRef.current) return
      let interim = ''
      let finalChunk = ''

      for (let i = event.resultIndex; i < event.results.length; i += 1) {
        const result = event.results[i]
        const text = result[0]?.transcript ?? ''
        if (result.isFinal) {
          finalChunk += text
        } else {
          interim += text
        }
      }

      if (finalChunk.trim()) {
        collectedFinalRef.current = `${collectedFinalRef.current} ${finalChunk}`.trim()
        setLastFinalTranscript(collectedFinalRef.current)
      }
      setInterimTranscript(interim.trim())
    }

    recognition.onerror = (event: SpeechRecognitionErrorEventLike) => {
      if (!mountedRef.current) return
      if (event.error === 'not-allowed' || event.error === 'service-not-allowed') {
        setPermissionDenied(true)
      }
      const msg = mapRecognitionError(event.error, lang)
      if (msg) {
        setError(msg)
        errorCallbackRef.current?.(msg)
      }
      setIsListening(false)
      setInterimTranscript('')
    }

    recognition.onend = () => {
      if (!mountedRef.current) return
      setIsListening(false)
      setInterimTranscript('')
      recognitionRef.current = null

      const finalized = collectedFinalRef.current.trim()
      if (finalized && !emittedFinalRef.current) {
        emittedFinalRef.current = true
        finalCallbackRef.current(finalized)
      }
    }

    recognitionRef.current = recognition
    try {
      recognition.start()
      return true
    } catch {
      cleanupRecognition(true)
      const msg = 'Could not start speech recognition. Please try again.'
      setError(msg)
      errorCallbackRef.current?.(msg)
      return false
    }
  }, [cleanupRecognition, isListening, isRequestingPermission, lang])

  const clearError = useCallback(() => setError(null), [])

  return {
    isSupported,
    isRequestingPermission,
    isListening,
    interimTranscript,
    lastFinalTranscript,
    error,
    permissionDenied,
    startListening,
    stopListening,
    abortListening,
    clearError,
  }
}
