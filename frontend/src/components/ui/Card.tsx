import type { HTMLAttributes, ReactNode } from 'react'

export interface CardProps extends HTMLAttributes<HTMLDivElement> {
  padded?: boolean
  hoverable?: boolean
  children: ReactNode
}

export function Card({
  padded = true,
  hoverable = false,
  className = '',
  children,
  ...props
}: CardProps) {
  return (
    <div
      className={`rounded-2xl border border-[#DCE7DD] bg-white shadow-[0_2px_12px_-4px_rgba(20,83,45,0.06)] dark:border-emerald-950 dark:bg-[#111c16] dark:shadow-none ${
        padded ? 'p-5 sm:p-6' : ''
      } ${
        hoverable
          ? 'transition-all duration-200 hover:-translate-y-0.5 hover:border-leaf-400/50 hover:shadow-[0_12px_28px_-10px_rgba(20,83,45,0.14)]'
          : ''
      } ${className}`}
      {...props}
    >
      {children}
    </div>
  )
}
