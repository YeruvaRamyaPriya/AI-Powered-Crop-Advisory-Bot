import { RefreshCw, Wifi, WifiOff } from 'lucide-react'
import type { BackendStatus } from '../hooks/useBackendStatus'

export function BackendStatusBadge({
  status,
  onRefresh,
  compact = false,
}: {
  status: BackendStatus
  onRefresh?: () => void
  compact?: boolean
}) {
  const config =
    status === 'online'
      ? {
          label: compact ? 'API Online' : 'Backend Connected',
          dot: 'bg-emerald-500',
          cls: 'border-emerald-200 bg-emerald-50 text-emerald-800 dark:border-emerald-800/70 dark:bg-emerald-950/60 dark:text-emerald-200',
          Icon: Wifi,
        }
      : status === 'offline'
        ? {
            label: compact ? 'API Offline' : 'Backend Unreachable',
            dot: 'bg-red-500',
            cls: 'border-red-200 bg-red-50 text-red-700 dark:border-red-800/70 dark:bg-red-950/60 dark:text-red-200',
            Icon: WifiOff,
          }
        : {
            label: compact ? 'Checking…' : 'Checking Backend…',
            dot: 'bg-amber-400 animate-pulse',
            cls: 'border-amber-200 bg-amber-50 text-amber-800 dark:border-amber-800/70 dark:bg-amber-950/60 dark:text-amber-200',
            Icon: RefreshCw,
          }

  return (
    <button
      type="button"
      onClick={onRefresh}
      title="Click to check FastAPI backend connectivity (/health)"
      className={`inline-flex cursor-pointer items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs font-medium transition hover:opacity-85 ${config.cls}`}
    >
      <span className={`h-2 w-2 rounded-full ${config.dot}`} />
      <span>{config.label}</span>
    </button>
  )
}
