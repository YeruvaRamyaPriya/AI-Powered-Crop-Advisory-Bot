import type { ButtonHTMLAttributes, ReactNode } from 'react'
import { Loader2 } from 'lucide-react'

type ButtonVariant = 'primary' | 'secondary' | 'outline' | 'ghost' | 'danger'
type ButtonSize = 'sm' | 'md' | 'lg'

export interface ButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: ButtonVariant
  size?: ButtonSize
  loading?: boolean
  leftIcon?: ReactNode
  rightIcon?: ReactNode
}

const variantClasses: Record<ButtonVariant, string> = {
  primary:
    'bg-forest-800 text-white shadow-sm shadow-forest-950/15 hover:bg-forest-900 focus-visible:ring-forest-600 dark:bg-leaf-600 dark:hover:bg-leaf-500',
  secondary:
    'bg-mint-100 text-forest-900 hover:bg-mint-200 focus-visible:ring-leaf-500 dark:bg-forest-800/60 dark:text-mint-100 dark:hover:bg-forest-800',
  outline:
    'border border-forest-800/20 bg-white text-charcoal-900 hover:border-forest-700/40 hover:bg-mint-50 focus-visible:ring-forest-600 dark:border-emerald-900/80 dark:bg-[#111c16] dark:text-emerald-50 dark:hover:bg-forest-900/40',
  ghost:
    'text-charcoal-700 hover:bg-mint-100/70 hover:text-forest-900 focus-visible:ring-forest-600 dark:text-emerald-100/80 dark:hover:bg-forest-900/40 dark:hover:text-white',
  danger:
    'bg-red-600 text-white hover:bg-red-700 focus-visible:ring-red-500 dark:bg-red-700 dark:hover:bg-red-600',
}

const sizeClasses: Record<ButtonSize, string> = {
  sm: 'px-3 py-1.5 text-xs font-medium rounded-lg gap-1.5',
  md: 'px-4 py-2.5 text-sm font-semibold rounded-xl gap-2',
  lg: 'px-6 py-3 text-base font-semibold rounded-xl gap-2.5',
}

export function Button({
  variant = 'primary',
  size = 'md',
  loading = false,
  leftIcon,
  rightIcon,
  disabled,
  className = '',
  children,
  ...props
}: ButtonProps) {
  return (
    <button
      disabled={disabled || loading}
      className={`inline-flex cursor-pointer items-center justify-center whitespace-nowrap transition-all duration-150 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-offset-2 disabled:cursor-not-allowed disabled:opacity-55 ${variantClasses[variant]} ${sizeClasses[size]} ${className}`}
      {...props}
    >
      {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : leftIcon}
      {children}
      {!loading && rightIcon}
    </button>
  )
}
