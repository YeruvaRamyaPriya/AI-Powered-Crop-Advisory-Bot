import type { ReactNode } from 'react'

type BadgeVariant = 'green' | 'forest' | 'amber' | 'red' | 'slate' | 'blue'

const variants: Record<BadgeVariant, string> = {
  green: 'bg-mint-100 text-forest-800 border-mint-200 dark:bg-emerald-900/50 dark:text-emerald-200 dark:border-emerald-800/70',
  forest: 'bg-forest-800 text-white border-forest-800 dark:bg-leaf-600 dark:border-leaf-600',
  amber: 'bg-amber-50 text-amber-800 border-amber-200 dark:bg-amber-950/60 dark:text-amber-200 dark:border-amber-800/70',
  red: 'bg-red-50 text-red-700 border-red-200 dark:bg-red-950/60 dark:text-red-200 dark:border-red-800/70',
  slate: 'bg-slate-100 text-slate-700 border-slate-200 dark:bg-slate-800/70 dark:text-slate-200 dark:border-slate-700',
  blue: 'bg-sky-50 text-sky-800 border-sky-200 dark:bg-sky-950/60 dark:text-sky-200 dark:border-sky-800/70',
}

export function Badge({
  variant = 'green',
  className = '',
  children,
}: {
  variant?: BadgeVariant
  className?: string
  children: ReactNode
}) {
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-semibold ${variants[variant]} ${className}`}
    >
      {children}
    </span>
  )
}
