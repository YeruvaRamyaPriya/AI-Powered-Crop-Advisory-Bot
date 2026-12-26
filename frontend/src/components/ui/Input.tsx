import type { InputHTMLAttributes, ReactNode, SelectHTMLAttributes, TextareaHTMLAttributes } from 'react'

interface FieldWrapperProps {
  label?: string
  error?: string
  hint?: string
  id?: string
  children: ReactNode
}

function FieldWrapper({ label, error, hint, id, children }: FieldWrapperProps) {
  return (
    <div className="space-y-1.5">
      {label && (
        <label
          htmlFor={id}
          className="block text-sm font-medium text-charcoal-900 dark:text-emerald-100"
        >
          {label}
        </label>
      )}
      {children}
      {error ? (
        <p className="text-xs font-medium text-red-600 dark:text-red-400" role="alert">
          {error}
        </p>
      ) : hint ? (
        <p className="text-xs text-charcoal-500 dark:text-emerald-200/60">{hint}</p>
      ) : null}
    </div>
  )
}

const baseInputClasses =
  'w-full rounded-xl border border-[#CBD8CD] bg-white px-3.5 py-2.5 text-sm text-charcoal-900 placeholder:text-charcoal-400 transition focus:border-forest-700 focus:outline-none focus:ring-2 focus:ring-forest-700/15 disabled:cursor-not-allowed disabled:opacity-60 dark:border-emerald-900/80 dark:bg-[#0e1712] dark:text-emerald-50 dark:placeholder:text-emerald-200/40 dark:focus:border-leaf-400 dark:focus:ring-leaf-400/20'

export interface InputProps extends InputHTMLAttributes<HTMLInputElement> {
  label?: string
  error?: string
  hint?: string
  leftIcon?: ReactNode
  rightSlot?: ReactNode
}

export function Input({
  label,
  error,
  hint,
  id,
  leftIcon,
  rightSlot,
  className = '',
  ...props
}: InputProps) {
  return (
    <FieldWrapper label={label} error={error} hint={hint} id={id}>
      <div className="relative">
        {leftIcon && (
          <div className="pointer-events-none absolute inset-y-0 left-0 flex items-center pl-3.5 text-charcoal-400 dark:text-emerald-200/50">
            {leftIcon}
          </div>
        )}
        <input
          id={id}
          className={`${baseInputClasses} ${leftIcon ? 'pl-10' : ''} ${rightSlot ? 'pr-11' : ''} ${
            error ? 'border-red-400 focus:border-red-500 focus:ring-red-500/15' : ''
          } ${className}`}
          {...props}
        />
        {rightSlot && (
          <div className="absolute inset-y-0 right-0 flex items-center pr-2.5">{rightSlot}</div>
        )}
      </div>
    </FieldWrapper>
  )
}

export interface TextareaProps extends TextareaHTMLAttributes<HTMLTextAreaElement> {
  label?: string
  error?: string
  hint?: string
}

export function Textarea({ label, error, hint, id, className = '', ...props }: TextareaProps) {
  return (
    <FieldWrapper label={label} error={error} hint={hint} id={id}>
      <textarea
        id={id}
        className={`${baseInputClasses} min-h-[88px] resize-y ${
          error ? 'border-red-400 focus:border-red-500 focus:ring-red-500/15' : ''
        } ${className}`}
        {...props}
      />
    </FieldWrapper>
  )
}

export interface SelectProps extends SelectHTMLAttributes<HTMLSelectElement> {
  label?: string
  error?: string
  hint?: string
}

export function Select({ label, error, hint, id, className = '', children, ...props }: SelectProps) {
  return (
    <FieldWrapper label={label} error={error} hint={hint} id={id}>
      <select
        id={id}
        className={`${baseInputClasses} ${
          error ? 'border-red-400 focus:border-red-500 focus:ring-red-500/15' : ''
        } ${className}`}
        {...props}
      >
        {children}
      </select>
    </FieldWrapper>
  )
}
