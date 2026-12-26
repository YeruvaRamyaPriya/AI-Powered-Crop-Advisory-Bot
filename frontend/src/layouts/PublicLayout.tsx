import { useState, type ReactNode } from 'react'
import { Link, NavLink } from 'react-router-dom'
import { Menu, X } from 'lucide-react'
import { Logo } from '../components/Logo'
import { Button } from '../components/ui/Button'
import { useApp } from '../context/AppContext'
import type { SupportedLanguage } from '../types/api'
import { UI_TEXT } from '../utils/uiI18n'

const NAV_LINKS = [
  { label: 'Features', href: '/#features' },
  { label: 'How It Works', href: '/#how-it-works' },
  { label: 'Crops', href: '/#crops' },
  { label: 'AI Assistant', href: '/#assistant' },
]

export function PublicLayout({ children }: { children: ReactNode }) {
  const [menuOpen, setMenuOpen] = useState(false)
  const { user, settings, updateSettings } = useApp()
  const t = UI_TEXT[settings.language] ?? UI_TEXT.en

  return (
    <div className="flex min-h-screen flex-col bg-canvas dark:bg-[#0c1410]">
      <header className="sticky top-0 z-40 border-b border-[#DCE7DD]/80 bg-white/85 backdrop-blur-md dark:border-emerald-950/90 dark:bg-[#0f1913]/85">
        <div className="mx-auto flex h-16 max-w-7xl items-center justify-between px-4 sm:px-6 lg:px-8">
          <Link to="/" className="focus:outline-none">
            <Logo />
          </Link>

          <nav className="hidden items-center gap-7 md:flex">
            {NAV_LINKS.map((item) => (
              <a
                key={item.href}
                href={item.href}
                className="text-sm font-medium text-charcoal-700 transition hover:text-forest-800 dark:text-emerald-100/80 dark:hover:text-mint-300"
              >
                {item.label}
              </a>
            ))}
          </nav>

          <div className="hidden items-center gap-3 md:flex">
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
            {user ? (
              <Link to="/dashboard">
                <Button size="sm">{t.nav.dashboard}</Button>
              </Link>
            ) : (
              <>
                <Link to="/login">
                  <Button variant="ghost" size="sm">
                    {t.nav.signIn}
                  </Button>
                </Link>
                <Link to="/register">
                  <Button size="sm">{t.nav.signUp}</Button>
                </Link>
              </>
            )}
          </div>

          <button
            type="button"
            className="inline-flex h-10 w-10 items-center justify-center rounded-xl text-charcoal-700 transition hover:bg-mint-100 md:hidden dark:text-emerald-100 dark:hover:bg-forest-900/50"
            onClick={() => setMenuOpen((prev) => !prev)}
            aria-label={menuOpen ? 'Close navigation menu' : 'Open navigation menu'}
          >
            {menuOpen ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
          </button>
        </div>

        {menuOpen && (
          <div className="border-t border-[#DCE7DD] bg-white px-4 py-4 md:hidden dark:border-emerald-950 dark:bg-[#0f1913]">
            <div className="flex flex-col gap-2">
              {NAV_LINKS.map((item) => (
                <a
                  key={item.href}
                  href={item.href}
                  onClick={() => setMenuOpen(false)}
                  className="rounded-lg px-3 py-2 text-sm font-medium text-charcoal-700 hover:bg-mint-50 hover:text-forest-800 dark:text-emerald-100 dark:hover:bg-forest-900/40"
                >
                  {item.label}
                </a>
              ))}
              {user && (
                <NavLink
                  to="/diagnose"
                  onClick={() => setMenuOpen(false)}
                  className="rounded-lg px-3 py-2 text-sm font-medium text-charcoal-700 hover:bg-mint-50 hover:text-forest-800 dark:text-emerald-100 dark:hover:bg-forest-900/40"
                >
                  {t.nav.diagnose}
                </NavLink>
              )}
              <div className="mt-2 flex flex-col gap-2 border-t border-[#DCE7DD] pt-3 dark:border-emerald-950">
                {user ? (
                  <Link to="/dashboard" onClick={() => setMenuOpen(false)}>
                    <Button className="w-full">{t.nav.dashboard}</Button>
                  </Link>
                ) : (
                  <>
                    <Link to="/login" onClick={() => setMenuOpen(false)}>
                      <Button variant="outline" className="w-full">
                        {t.nav.signIn}
                      </Button>
                    </Link>
                    <Link to="/register" onClick={() => setMenuOpen(false)}>
                      <Button className="w-full">{t.nav.signUp}</Button>
                    </Link>
                  </>
                )}
              </div>
            </div>
          </div>
        )}
      </header>

      <main className="flex-1">{children}</main>

      <footer className="border-t border-[#DCE7DD] bg-white dark:border-emerald-950 dark:bg-[#0f1913]">
        <div className="mx-auto max-w-7xl px-4 py-12 sm:px-6 lg:px-8">
          <div className="grid gap-8 sm:grid-cols-2 lg:grid-cols-4">
            <div className="space-y-3 sm:col-span-2 lg:col-span-1">
              <Logo showTagline />
              <p className="max-w-xs text-sm leading-relaxed text-charcoal-500 dark:text-emerald-200/70">
                Evidence-grounded plant identification, crop-conditioned disease detection, and
                multilingual agricultural guidance built for Indian farmers.
              </p>
            </div>
            <div>
              <h4 className="mb-3 text-sm font-semibold text-charcoal-900 dark:text-white">
                Platform
              </h4>
              <ul className="space-y-2 text-sm text-charcoal-500 dark:text-emerald-200/70">
                <li>
                  <Link to="/dashboard" className="hover:text-forest-800 dark:hover:text-mint-300">
                    Farmer Dashboard
                  </Link>
                </li>
                <li>
                  <Link to="/diagnose" className="hover:text-forest-800 dark:hover:text-mint-300">
                    Plant Diagnosis
                  </Link>
                </li>
                <li>
                  <Link to="/chat" className="hover:text-forest-800 dark:hover:text-mint-300">
                    AI Agricultural Chat
                  </Link>
                </li>
                <li>
                  <Link to="/knowledge" className="hover:text-forest-800 dark:hover:text-mint-300">
                    Knowledge Base (RAG)
                  </Link>
                </li>
              </ul>
            </div>
            <div>
              <h4 className="mb-3 text-sm font-semibold text-charcoal-900 dark:text-white">
                Farm Tools
              </h4>
              <ul className="space-y-2 text-sm text-charcoal-500 dark:text-emerald-200/70">
                <li>
                  <Link to="/farms" className="hover:text-forest-800 dark:hover:text-mint-300">
                    Farm Profile
                  </Link>
                </li>
                <li>
                  <Link to="/settings" className="hover:text-forest-800 dark:hover:text-mint-300">
                    Preferences
                  </Link>
                </li>
                <li>
                  <Link to="/login" className="hover:text-forest-800 dark:hover:text-mint-300">
                    Sign In
                  </Link>
                </li>
                <li>
                  <Link to="/register" className="hover:text-forest-800 dark:hover:text-mint-300">
                    Create Account
                  </Link>
                </li>
              </ul>
            </div>
            <div>
              <h4 className="mb-3 text-sm font-semibold text-charcoal-900 dark:text-white">
                Safety Notice
              </h4>
              <p className="text-xs leading-relaxed text-charcoal-500 dark:text-emerald-200/65">
                AI results assist decision-making and prioritize preventive, biological, and
                cultural management. Always verify pesticide use or dosages with a local Krishi
                Vigyan Kendra (KVK) or agricultural extension officer.
              </p>
            </div>
          </div>
          <div className="mt-10 flex flex-col items-center justify-between gap-3 border-t border-[#E6EFE7] pt-6 text-xs text-charcoal-500 sm:flex-row dark:border-emerald-950 dark:text-emerald-200/60">
            <p>© {new Date().getFullYear()} KrishiMitra AI. All rights reserved.</p>
            <p>Supports English, हिन्दी & తెలుగు · Powered by FastAPI, BioCLIP & RAG</p>
          </div>
        </div>
      </footer>
    </div>
  )
}
