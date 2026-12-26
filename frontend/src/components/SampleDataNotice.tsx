import { Info } from 'lucide-react'

export function SampleDataNotice({
  message,
  className = '',
}: {
  message: string
  className?: string
}) {
  return (
    <div
      className={`flex items-start gap-2.5 rounded-xl border border-amber-200/90 bg-amber-50/80 px-3.5 py-2.5 text-xs leading-relaxed text-amber-900 dark:border-amber-800/60 dark:bg-amber-950/40 dark:text-amber-200 ${className}`}
    >
      <Info className="mt-0.5 h-4 w-4 shrink-0 text-amber-600 dark:text-amber-400" />
      <p>{message}</p>
    </div>
  )
}
