import { Link, useLocation } from 'react-router-dom'
import { Mic } from 'lucide-react'

export function FloatingVoiceButton() {
  const location = useLocation()

  // Hide on the dedicated voice assistant screen
  if (location.pathname.startsWith('/voice')) return null

  return (
    <Link
      to="/voice"
      aria-label="Open KrishiMitra AI Voice Assistant"
      title="Open AI Voice Assistant"
      className="group fixed bottom-5 right-5 z-40 flex h-14 w-14 items-center justify-center rounded-full bg-gradient-to-br from-forest-800 to-leaf-600 text-white shadow-lg shadow-forest-950/30 ring-4 ring-white/80 transition-all duration-200 hover:-translate-y-0.5 hover:scale-105 hover:shadow-xl focus-visible:outline-none focus-visible:ring-4 focus-visible:ring-leaf-400/60 dark:ring-[#0c1410]"
    >
      <Mic className="h-6 w-6 transition-transform duration-200 group-hover:scale-110" />
      <span className="sr-only">Open AI Voice Assistant</span>
    </Link>
  )
}
