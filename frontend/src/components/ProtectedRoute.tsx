import type { ReactNode } from 'react'
import { Navigate, useLocation } from 'react-router-dom'
import { Loader2 } from 'lucide-react'
import { useApp } from '../context/AppContext'

export function ProtectedRoute({ children }: { children: ReactNode }) {
  const { isAuthenticated, authLoading } = useApp()
  const location = useLocation()

  if (authLoading) {
    return (
      <div className="flex min-h-screen flex-col items-center justify-center gap-3 bg-canvas dark:bg-[#0c1410]">
        <Loader2 className="h-8 w-8 animate-spin text-forest-700 dark:text-mint-300" />
        <p className="text-sm font-medium text-charcoal-600 dark:text-emerald-200/75">
          Verifying farmer session…
        </p>
      </div>
    )
  }

  if (!isAuthenticated) {
    return <Navigate to="/login" replace state={{ from: location.pathname }} />
  }

  return <>{children}</>
}
