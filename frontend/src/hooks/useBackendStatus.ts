import { useCallback, useEffect, useState } from 'react'
import { checkBackendHealth } from '../services'

export type BackendStatus = 'checking' | 'online' | 'offline'

export function useBackendStatus(pollIntervalMs = 30000) {
  const [status, setStatus] = useState<BackendStatus>('checking')
  const [lastChecked, setLastChecked] = useState<Date | null>(null)

  const refresh = useCallback(async () => {
    try {
      const res = await checkBackendHealth()
      setStatus(res.status === 'healthy' ? 'online' : 'offline')
    } catch {
      setStatus('offline')
    } finally {
      setLastChecked(new Date())
    }
  }, [])

  useEffect(() => {
    void refresh()
    const timer = window.setInterval(() => {
      void refresh()
    }, pollIntervalMs)
    return () => window.clearInterval(timer)
  }, [refresh, pollIntervalMs])

  return { status, lastChecked, refresh }
}
