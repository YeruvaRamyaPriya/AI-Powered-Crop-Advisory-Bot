import { useState, type ReactNode } from 'react'
import { Link, NavLink, useLocation, useNavigate } from 'react-router-dom'
import {
  BookOpen,
  LayoutDashboard,
  LogOut,
  MapPin,
  Menu,
  MessageSquareText,
  Mic,
  Moon,
  PackageCheck,
  ScanSearch,
  Settings,
  Sun,
  UserCircle2,
  X,
} from 'lucide-react'
import { BackendStatusBadge } from '../components/BackendStatusBadge'
import { FloatingVoiceButton } from '../components/FloatingVoiceButton'
import { Logo } from '../components/Logo'
import { useApp } from '../context/AppContext'
import { useBackendStatus } from '../hooks/useBackendStatus'
import type { SupportedLanguage } from '../types/api'
import { UI_TEXT } from '../utils/uiI18n'

export function AppLayout({ children }: { children: ReactNode }) {
  const [sidebarOpen, setSidebarOpen] = useState(false)
  const { user, signOut, settings, updateSettings } = useApp()
  const { status, refresh } = useBackendStatus()
  const location = useLocation()
  const navigate = useNavigate()
  const t = UI_TEXT[settings.language] ?? UI_TEXT.en

  const navItems = [
    { to: '/dashboard', label: t.nav.dashboard, icon: LayoutDashboard },
    { to: '/diagnose', label: t.nav.diagnose, icon: ScanSearch },
    { to: '/chat', label: t.nav.chat, icon: MessageSquareText },
    { to: '/voice', label: t.nav.voice, icon: Mic },
    { to: '/knowledge', label: t.nav.knowledge, icon: BookOpen },
    { to: '/products', label: t.nav.products, icon: PackageCheck },
    { to: '/farms', label: t.nav.farms, icon: MapPin },
    { to: '/settings', label: t.nav.settings, icon: Settings },
  ]

  const activeTitle =
    navItems.find((item) => location.pathname.startsWith(item.to))?.label ?? 'KrishiMitra AI'

  const toggleTheme = () => {
    const isDark = document.documentElement.classList.contains('dark')
    updateSettings({ theme: isDark ? 'light' : 'dark' })
  }

  const handleLogout = async () => {
    await signOut()
    navigate('/')
  }

  const sidebarContent = (
    <div className="flex h-full flex-col">
      <div className="flex h-16 items-center justify-between border-b border-[#E3ECE4] px-5 dark:border-emerald-950">
        <Link to="/" onClick={() => setSidebarOpen(false)}>
          <Logo size="sm" />
        </Link>
        <button
          type="button"
          className="rounded-lg p-1.5 text-charcoal-500 hover:bg-mint-100 lg:hidden dark:text-emerald-200 dark:hover:bg-forest-900/50"
          onClick={() => setSidebarOpen(false)}
          aria-label="Close sidebar"
        >
          <X className="h-5 w-5" />
        </button>
      </div>

      <nav className="flex-1 space-y-1 overflow-y-auto px-3 py-4">
        <p className="px-3 pb-2 text-[11px] font-semibold uppercase tracking-wider text-charcoal-400 dark:text-emerald-300/50">
          Workspace
        </p>
        {navItems.map((item) => {
          const Icon = item.icon
          return (
            <NavLink
              key={item.to}
              to={item.to}
              onClick={() => setSidebarOpen(false)}
              className={({ isActive }) =>
                `flex items-center gap-3 rounded-xl px-3 py-2.5 text-sm font-medium transition-all ${
                  isActive
                    ? 'bg-forest-800 text-white shadow-sm shadow-forest-950/15 dark:bg-leaf-600'
                    : 'text-charcoal-700 hover:bg-mint-100/80 hover:text-forest-900 dark:text-emerald-100/80 dark:hover:bg-forest-900/40 dark:hover:text-white'
                }`
              }
            >
              <Icon className="h-4 w-4 shrink-0" />
              <span>{item.label}</span>
            </NavLink>
          )
        })}
      </nav>

      <div className="border-t border-[#E3ECE4] p-4 dark:border-emerald-950">
        {user ? (
          <div className="flex items-center justify-between gap-2 rounded-xl bg-mint-50 p-2.5 dark:bg-[#14231b]">
            <div className="flex min-w-0 items-center gap-2.5">
              <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-forest-800 text-xs font-bold text-white dark:bg-leaf-600">
                {user.name
                  .split(' ')
                  .map((p) => p[0])
                  .join('')
                  .slice(0, 2)
                  .toUpperCase()}
              </div>
              <div className="min-w-0">
                <p className="truncate text-xs font-semibold text-charcoal-900 dark:text-white">
                  {user.name}
                </p>
                <p className="truncate text-[11px] text-charcoal-500 dark:text-emerald-200/60">
                  {user.farmLocation || user.email}
                </p>
              </div>
            </div>
            <button
              type="button"
              onClick={() => void handleLogout()}
              className="rounded-lg p-1.5 text-charcoal-500 transition hover:bg-white hover:text-red-600 dark:text-emerald-200/70 dark:hover:bg-red-950/40 dark:hover:text-red-400"
              title={t.nav.signOut}
              aria-label={t.nav.signOut}
            >
              <LogOut className="h-4 w-4" />
            </button>
          </div>
        ) : (
          <Link
            to="/login"
            onClick={() => setSidebarOpen(false)}
            className="flex items-center gap-2.5 rounded-xl border border-dashed border-forest-700/30 bg-mint-50/70 p-3 text-xs font-medium text-forest-900 transition hover:bg-mint-100 dark:border-emerald-800 dark:bg-[#14231b] dark:text-emerald-100"
          >
            <UserCircle2 className="h-5 w-5 shrink-0 text-forest-700 dark:text-mint-300" />
            <span>{t.nav.signIn}</span>
          </Link>
        )}
      </div>
    </div>
  )

  return (
    <div className="flex min-h-screen bg-canvas dark:bg-[#0c1410]">
      {/* Desktop sidebar */}
      <aside className="sticky top-0 hidden h-screen w-64 shrink-0 border-r border-[#DCE7DD] bg-white lg:block dark:border-emerald-950 dark:bg-[#0f1913]">
        {sidebarContent}
      </aside>

      {/* Mobile slide-over drawer */}
      {sidebarOpen && (
        <div className="fixed inset-0 z-50 flex lg:hidden">
          <div
            className="fixed inset-0 bg-charcoal-900/45 backdrop-blur-xs"
            onClick={() => setSidebarOpen(false)}
          />
          <aside className="relative z-10 h-full w-72 max-w-[85vw] border-r border-[#DCE7DD] bg-white shadow-xl dark:border-emerald-950 dark:bg-[#0f1913]">
            {sidebarContent}
          </aside>
        </div>
      )}

      {/* Main area */}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-30 flex h-16 items-center justify-between gap-3 border-b border-[#DCE7DD]/90 bg-white/90 px-4 backdrop-blur-md sm:px-6 dark:border-emerald-950 dark:bg-[#0f1913]/90">
          <div className="flex min-w-0 items-center gap-3">
            <button
              type="button"
              onClick={() => setSidebarOpen(true)}
              className="inline-flex h-9 w-9 items-center justify-center rounded-xl text-charcoal-700 hover:bg-mint-100 lg:hidden dark:text-emerald-100 dark:hover:bg-forest-900/40"
              aria-label="Open navigation"
            >
              <Menu className="h-5 w-5" />
            </button>
            <h1 className="truncate font-display text-base font-bold text-charcoal-900 sm:text-lg dark:text-white">
              {activeTitle}
            </h1>
          </div>

          <div className="flex items-center gap-2 sm:gap-3">
            <div className="hidden sm:block">
              <BackendStatusBadge status={status} onRefresh={() => void refresh()} />
            </div>
            <div className="sm:hidden">
              <BackendStatusBadge status={status} onRefresh={() => void refresh()} compact />
            </div>

            <select
              aria-label="Preferred language"
              value={settings.language}
              onChange={(e) => updateSettings({ language: e.target.value as SupportedLanguage })}
              className="rounded-lg border border-[#CBD8CD] bg-white px-2.5 py-1.5 text-xs font-medium text-charcoal-900 focus:border-forest-700 focus:outline-none dark:border-emerald-900 dark:bg-[#111c16] dark:text-emerald-50"
            >
              <option value="en">EN</option>
              <option value="hi">हिन्दी</option>
              <option value="te">తెలుగు</option>
            </select>

            <button
              type="button"
              onClick={toggleTheme}
              className="inline-flex h-9 w-9 items-center justify-center rounded-xl border border-[#DCE7DD] text-charcoal-700 transition hover:bg-mint-50 dark:border-emerald-900 dark:text-emerald-100 dark:hover:bg-forest-900/40"
              aria-label="Toggle color theme"
            >
              <Sun className="hidden h-4 w-4 dark:block" />
              <Moon className="block h-4 w-4 dark:hidden" />
            </button>
          </div>
        </header>

        <main className="mx-auto w-full max-w-7xl flex-1 px-4 py-6 sm:px-6 lg:px-8">{children}</main>
      </div>

      <FloatingVoiceButton />
    </div>
  )
}
