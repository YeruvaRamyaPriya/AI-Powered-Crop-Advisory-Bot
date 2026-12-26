import { Loader2, Mic, MicOff, Pause, Square, Volume2 } from 'lucide-react'
import type { VoicePhase } from '../types/voice'

interface VoiceOrbProps {
  phase: VoicePhase
  disabled?: boolean
  onClick: () => void
}

const WAVE_BAR_COUNT = 28

export function VoiceOrb({ phase, disabled = false, onClick }: VoiceOrbProps) {
  const isListening = phase === 'listening'
  const isSpeaking = phase === 'speaking'
  const isProcessing = phase === 'processing' || phase === 'requesting_permission'
  const isPaused = phase === 'paused'
  const isError = phase === 'error'
  const isActive = isListening || isSpeaking

  const ariaLabel = isListening
    ? 'Stop listening'
    : isSpeaking
      ? 'Stop speaking'
      : isProcessing
        ? 'Processing request'
        : isPaused
          ? 'Resume speech'
          : 'Start listening with microphone'

  const orbBg = isError
    ? 'from-red-600 to-red-700 shadow-red-900/25'
    : isListening
      ? 'from-leaf-600 via-forest-700 to-forest-900 shadow-leaf-600/40'
      : isSpeaking
        ? 'from-forest-700 via-leaf-500 to-emerald-600 shadow-forest-800/35'
        : isPaused
          ? 'from-amber-600 to-amber-700 shadow-amber-900/25'
          : 'from-forest-800 to-leaf-600 shadow-forest-950/25'

  return (
    <div className="relative flex h-56 w-56 items-center justify-center sm:h-64 sm:w-64">
      {/* Concentric animated pulse rings */}
      {isActive && (
        <>
          <span
            aria-hidden="true"
            className="animate-voice-ring pointer-events-none absolute inset-5 rounded-full border-2 border-leaf-500/45 dark:border-mint-300/40"
          />
          <span
            aria-hidden="true"
            style={{ animationDelay: '0.7s' }}
            className="animate-voice-ring pointer-events-none absolute inset-5 rounded-full border-2 border-forest-700/35 dark:border-leaf-400/35"
          />
          <span
            aria-hidden="true"
            style={{ animationDelay: '1.4s' }}
            className="animate-voice-ring pointer-events-none absolute inset-5 rounded-full border border-mint-300/50"
          />
        </>
      )}

      {/* Circular audio waveform ticks */}
      <svg
        viewBox="0 0 240 240"
        className="pointer-events-none absolute inset-0 h-full w-full"
        aria-hidden="true"
      >
        <circle
          cx="120"
          cy="120"
          r="92"
          fill="none"
          stroke="currentColor"
          strokeWidth="1.5"
          strokeDasharray="3 6"
          className={
            isActive
              ? 'text-leaf-500/55 dark:text-mint-300/45'
              : 'text-[#C6DAC9] dark:text-emerald-900/80'
          }
        />
        {Array.from({ length: WAVE_BAR_COUNT }).map((_, i) => {
          const angle = (i / WAVE_BAR_COUNT) * 360
          const barHeight = isActive ? 14 + ((i * 7) % 14) : 7
          const delay = `${((i % 8) * 0.11).toFixed(2)}s`
          return (
            <g key={i} transform={`rotate(${angle} 120 120)`}>
              <rect
                x="118.2"
                y={22 - (barHeight - 7) * 0.5}
                width="3.6"
                height={barHeight}
                rx="1.8"
                style={{
                  animationDelay: isActive ? delay : undefined,
                  transformOrigin: '120px 25.5px',
                }}
                className={
                  isActive
                    ? `animate-voice-bar ${
                        isListening
                          ? 'fill-leaf-500 dark:fill-mint-300'
                          : 'fill-forest-700 dark:fill-emerald-300'
                      }`
                    : isProcessing
                      ? 'fill-forest-700/45 dark:fill-mint-300/35'
                      : 'fill-[#C8DACB] dark:fill-emerald-900/75'
                }
              />
            </g>
          )
        })}
      </svg>

      {/* Center interactive button */}
      <button
        type="button"
        onClick={onClick}
        disabled={disabled && !isListening && !isSpeaking && !isPaused}
        aria-label={ariaLabel}
        aria-pressed={isListening}
        className={`group relative z-10 flex h-28 w-28 cursor-pointer items-center justify-center rounded-full bg-gradient-to-br text-white shadow-xl transition-all duration-200 hover:scale-[1.04] focus-visible:outline-none focus-visible:ring-4 focus-visible:ring-leaf-400/50 active:scale-[0.97] disabled:cursor-not-allowed disabled:opacity-60 sm:h-32 sm:w-32 ${orbBg}`}
      >
        <div className="pointer-events-none absolute inset-1.5 rounded-full border border-white/25" />

        {isProcessing ? (
          <Loader2 className="h-11 w-11 animate-spin" />
        ) : isListening ? (
          <div className="flex flex-col items-center gap-1">
            <Square className="h-8 w-8 fill-white" />
            <span className="text-[10px] font-semibold uppercase tracking-wider text-white/90">
              Stop
            </span>
          </div>
        ) : isSpeaking ? (
          <div className="flex flex-col items-center gap-1">
            <Volume2 className="h-10 w-10 animate-pulse" />
            <span className="text-[10px] font-semibold uppercase tracking-wider text-white/90">
              Speaking
            </span>
          </div>
        ) : isPaused ? (
          <Pause className="h-10 w-10" />
        ) : isError ? (
          <MicOff className="h-10 w-10" />
        ) : (
          <Mic className="h-11 w-11 transition-transform duration-200 group-hover:scale-110" />
        )}
      </button>
    </div>
  )
}
