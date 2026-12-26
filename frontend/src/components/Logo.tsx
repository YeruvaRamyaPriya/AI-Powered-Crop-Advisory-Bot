import { Sprout } from 'lucide-react'

export function Logo({
  size = 'md',
  showTagline = false,
  className = '',
}: {
  size?: 'sm' | 'md' | 'lg'
  showTagline?: boolean
  className?: string
}) {
  const iconBox =
    size === 'sm' ? 'h-8 w-8 rounded-lg' : size === 'lg' ? 'h-12 w-12 rounded-2xl' : 'h-9 w-9 rounded-xl'
  const iconSize = size === 'sm' ? 'h-4 w-4' : size === 'lg' ? 'h-6 w-6' : 'h-5 w-5'
  const textSize = size === 'sm' ? 'text-base' : size === 'lg' ? 'text-2xl' : 'text-lg'

  return (
    <div className={`flex items-center gap-2.5 ${className}`}>
      <div
        className={`flex items-center justify-center bg-gradient-to-br from-forest-800 to-leaf-600 text-white shadow-sm shadow-forest-950/20 ${iconBox}`}
      >
        <Sprout className={iconSize} strokeWidth={2.2} />
      </div>
      <div className="leading-tight">
        <div className={`font-display font-bold tracking-tight text-charcoal-900 dark:text-white ${textSize}`}>
          KrishiMitra <span className="text-leaf-600 dark:text-mint-300">AI</span>
        </div>
        {showTagline && (
          <p className="text-[11px] font-medium text-charcoal-500 dark:text-emerald-200/70">
            Intelligent Agricultural Assistant
          </p>
        )}
      </div>
    </div>
  )
}
