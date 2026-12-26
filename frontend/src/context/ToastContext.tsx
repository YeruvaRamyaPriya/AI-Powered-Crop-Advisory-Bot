import { createContext, useCallback, useContext, useState, type ReactNode } from 'react'
import { AlertCircle, CheckCircle2, Info, X } from 'lucide-react'
import { createId } from '../utils/formatters'

type ToastVariant = 'success' | 'error' | 'info'

interface ToastItem {
  id: string
  message: string
  variant: ToastVariant
}

interface ToastContextValue {
  showToast: (message: string, variant?: ToastVariant) => void
}

const ToastContext = createContext<ToastContextValue | undefined>(undefined)

export function ToastProvider({ children }: { children: ReactNode }) {
  const [toasts, setToasts] = useState<ToastItem[]>([])

  const dismiss = useCallback((id: string) => {
    setToasts((prev) => prev.filter((item) => item.id !== id))
  }, [])

  const showToast = useCallback(
    (message: string, variant: ToastVariant = 'info') => {
      const id = createId('toast')
      setToasts((prev) => [...prev.slice(-3), { id, message, variant }])
      window.setTimeout(() => dismiss(id), 4200)
    },
    [dismiss],
  )

  return (
    <ToastContext.Provider value={{ showToast }}>
      {children}
      <div
        className="pointer-events-none fixed bottom-4 right-4 z-50 flex w-full max-w-sm flex-col gap-2 px-4 sm:px-0"
        aria-live="polite"
      >
        {toasts.map((toast) => {
          const Icon =
            toast.variant === 'success'
              ? CheckCircle2
              : toast.variant === 'error'
                ? AlertCircle
                : Info
          const styles =
            toast.variant === 'success'
              ? 'border-emerald-200 bg-white text-emerald-950 dark:border-emerald-800/70 dark:bg-[#13221a] dark:text-emerald-100'
              : toast.variant === 'error'
                ? 'border-red-200 bg-white text-red-950 dark:border-red-800/70 dark:bg-[#231414] dark:text-red-100'
                : 'border-mint-200 bg-white text-charcoal-900 dark:border-forest-700/70 dark:bg-[#131d17] dark:text-emerald-50'
          const iconColor =
            toast.variant === 'success'
              ? 'text-leaf-600 dark:text-emerald-400'
              : toast.variant === 'error'
                ? 'text-red-600 dark:text-red-400'
                : 'text-forest-700 dark:text-mint-300'

          return (
            <div
              key={toast.id}
              className={`pointer-events-auto animate-fade-up flex items-start gap-3 rounded-xl border p-3.5 shadow-lg shadow-black/5 ${styles}`}
              role="status"
            >
              <Icon className={`mt-0.5 h-5 w-5 shrink-0 ${iconColor}`} />
              <p className="flex-1 text-sm font-medium leading-snug">{toast.message}</p>
              <button
                type="button"
                onClick={() => dismiss(toast.id)}
                className="rounded-md p-0.5 opacity-60 transition hover:opacity-100"
                aria-label="Dismiss notification"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
          )
        })}
      </div>
    </ToastContext.Provider>
  )
}

export function useToast() {
  const ctx = useContext(ToastContext)
  if (!ctx) throw new Error('useToast must be used inside ToastProvider')
  return ctx
}
