import { useState, type FormEvent } from 'react'
import { Link } from 'react-router-dom'
import { Bell, Globe2, Lock, LogOut, Monitor, Moon, Shield, Sun, User } from 'lucide-react'
import { Button } from '../components/ui/Button'
import { Card } from '../components/ui/Card'
import { Input, Select } from '../components/ui/Input'
import { useApp } from '../context/AppContext'
import { useToast } from '../context/ToastContext'
import { API_BASE_URL, ApiClientError, changeAccountPassword } from '../services'
import type { PlantPartHint, SupportedLanguage } from '../types/api'
import type { ThemeMode } from '../types/app'
import { PLANT_PART_OPTIONS } from '../utils/chatI18n'
import { getFriendlyErrorMessage } from '../utils/uiI18n'

export function SettingsPage() {
  const {
    user,
    updateUserProfile,
    signOut,
    settings,
    updateSettings,
    updateNotificationPrefs,
    clearChatMessages,
  } = useApp()
  const { showToast } = useToast()

  const [profileForm, setProfileForm] = useState({
    name: user?.name ?? '',
    email: user?.email ?? '',
    phone: user?.phone ?? '',
    district: user?.district ?? '',
    state: user?.state ?? '',
  })
  const [savingProfile, setSavingProfile] = useState(false)
  const [pwForm, setPwForm] = useState({ currentPassword: '', newPassword: '' })
  const [savingPw, setSavingPw] = useState(false)

  const handleSaveProfile = async (event: FormEvent) => {
    event.preventDefault()
    setSavingProfile(true)
    try {
      await updateUserProfile({
        full_name: profileForm.name.trim() || undefined,
        phone_number: profileForm.phone.trim(),
        district: profileForm.district.trim(),
        state: profileForm.state.trim(),
        farm_location: [profileForm.district.trim(), profileForm.state.trim()].filter(Boolean).join(', '),
      })
      showToast('Profile saved to your account.', 'success')
    } catch (err) {
      const apiErr = err instanceof ApiClientError ? err : null
      showToast(getFriendlyErrorMessage(apiErr, settings.language), 'error')
    } finally {
      setSavingProfile(false)
    }
  }

  const handleChangePassword = async (event: FormEvent) => {
    event.preventDefault()
    if (pwForm.newPassword.length < 8) {
      showToast('New password must be at least 8 characters.', 'error')
      return
    }
    setSavingPw(true)
    try {
      const res = await changeAccountPassword({
        current_password: pwForm.currentPassword,
        new_password: pwForm.newPassword,
      })
      setPwForm({ currentPassword: '', newPassword: '' })
      showToast(res.message, 'success')
    } catch (err) {
      const apiErr = err instanceof ApiClientError ? err : null
      showToast(getFriendlyErrorMessage(apiErr, settings.language), 'error')
    } finally {
      setSavingPw(false)
    }
  }

  return (
    <div className="mx-auto max-w-4xl space-y-6 animate-fade-up">
      <div>
        <h2 className="font-display text-2xl font-extrabold tracking-tight text-charcoal-900 dark:text-white">
          Settings
        </h2>
        <p className="mt-1 text-sm text-charcoal-500 dark:text-emerald-200/75">
          Manage your account profile, preferred language, password, and display preferences.
        </p>
      </div>

      {/* Profile Settings */}
      <Card className="space-y-4">
        <div className="flex items-center gap-2.5">
          <User className="h-5 w-5 text-forest-700 dark:text-mint-300" />
          <h3 className="font-display text-base font-bold text-charcoal-900 dark:text-white">
            Profile Settings
          </h3>
        </div>

        <form onSubmit={(e) => void handleSaveProfile(e)} className="space-y-4">
          <div className="grid gap-4 sm:grid-cols-2">
            <Input
              id="set-name"
              label="Full name"
              placeholder="Your name"
              value={profileForm.name}
              onChange={(e) => setProfileForm({ ...profileForm, name: e.target.value })}
            />
            <Input
              id="set-email"
              type="email"
              label="Email address"
              value={profileForm.email}
              disabled
              hint="Registered account email"
            />
            <Input
              id="set-phone"
              label="Phone number"
              placeholder="+91 98765 43210"
              value={profileForm.phone}
              onChange={(e) => setProfileForm({ ...profileForm, phone: e.target.value })}
            />
            <Input
              id="set-location"
              label="District"
              placeholder="Guntur"
              value={profileForm.district}
              onChange={(e) => setProfileForm({ ...profileForm, district: e.target.value })}
            />
            <Input
              id="set-state"
              label="State"
              placeholder="Andhra Pradesh"
              value={profileForm.state}
              onChange={(e) => setProfileForm({ ...profileForm, state: e.target.value })}
            />
          </div>
          <div className="flex justify-end">
            <Button type="submit" size="sm" loading={savingProfile}>
              Save Profile
            </Button>
          </div>
        </form>
      </Card>

      {/* Language & AI Defaults */}
      <Card className="space-y-4">
        <div className="flex items-center gap-2.5">
          <Globe2 className="h-5 w-5 text-forest-700 dark:text-mint-300" />
          <h3 className="font-display text-base font-bold text-charcoal-900 dark:text-white">
            Language & Assistant Defaults
          </h3>
        </div>

        <div className="grid gap-4 sm:grid-cols-2">
          <Select
            id="set-lang"
            label="Preferred interface & guidance language"
            value={settings.language}
            onChange={(e) => {
              updateSettings({ language: e.target.value as SupportedLanguage })
              showToast('Language preference updated.', 'success')
            }}
          >
            <option value="en">English</option>
            <option value="hi">हिन्दी (Hindi)</option>
            <option value="te">తెలుగు (Telugu)</option>
          </Select>

          <Select
            id="set-part"
            label="Default plant part hint"
            value={settings.defaultPlantPart}
            onChange={(e) =>
              updateSettings({ defaultPlantPart: e.target.value as PlantPartHint })
            }
          >
            {PLANT_PART_OPTIONS.map((opt) => (
              <option key={opt.value} value={opt.value}>
                {opt.label}
              </option>
            ))}
          </Select>
        </div>
      </Card>

      {/* Theme Selection */}
      <Card className="space-y-4">
        <div className="flex items-center gap-2.5">
          <Sun className="h-5 w-5 text-forest-700 dark:text-mint-300" />
          <h3 className="font-display text-base font-bold text-charcoal-900 dark:text-white">
            Appearance / Theme
          </h3>
        </div>

        <div className="grid gap-3 sm:grid-cols-3">
          {(
            [
              { value: 'light', label: 'Light', desc: 'Soft off-white & forest green', icon: Sun },
              { value: 'dark', label: 'Dark', desc: 'Low-glare field night mode', icon: Moon },
              { value: 'system', label: 'System', desc: 'Match device setting', icon: Monitor },
            ] as { value: ThemeMode; label: string; desc: string; icon: typeof Sun }[]
          ).map((option) => {
            const Icon = option.icon
            const active = settings.theme === option.value
            return (
              <button
                key={option.value}
                type="button"
                onClick={() => updateSettings({ theme: option.value })}
                className={`cursor-pointer rounded-2xl border p-4 text-left transition ${
                  active
                    ? 'border-forest-700 bg-mint-50 ring-1 ring-forest-700/30 dark:border-leaf-400 dark:bg-forest-900/40'
                    : 'border-[#DCE7DD] bg-white hover:bg-mint-50/40 dark:border-emerald-950 dark:bg-[#0e1712]'
                }`}
              >
                <Icon className="h-5 w-5 text-forest-800 dark:text-mint-300" />
                <p className="mt-2 font-display text-sm font-bold text-charcoal-900 dark:text-white">
                  {option.label}
                </p>
                <p className="mt-0.5 text-xs text-charcoal-500 dark:text-emerald-200/65">
                  {option.desc}
                </p>
              </button>
            )
          })}
        </div>
      </Card>

      {/* Notifications */}
      <Card className="space-y-4">
        <div className="flex items-center gap-2.5">
          <Bell className="h-5 w-5 text-forest-700 dark:text-mint-300" />
          <h3 className="font-display text-base font-bold text-charcoal-900 dark:text-white">
            Notification Preferences
          </h3>
        </div>

        <div className="divide-y divide-[#E7EFE8] dark:divide-emerald-950">
          {[
            {
              key: 'diagnosisAlerts' as const,
              title: 'Diagnosis completion alerts',
              desc: 'Show toast alerts when plant identification or disease analysis completes.',
            },
            {
              key: 'weatherAdvisories' as const,
              title: 'Weather & crop reminders (UI preview)',
              desc: 'Reserved for future backend weather integration.',
            },
            {
              key: 'knowledgeUpdates' as const,
              title: 'Knowledge base updates (UI preview)',
              desc: 'Reserved for notifications when new ICAR/KVK PDFs are indexed.',
            },
          ].map((item) => (
            <label
              key={item.key}
              className="flex cursor-pointer items-center justify-between gap-4 py-3.5"
            >
              <div>
                <p className="text-sm font-medium text-charcoal-900 dark:text-white">
                  {item.title}
                </p>
                <p className="text-xs text-charcoal-500 dark:text-emerald-200/65">{item.desc}</p>
              </div>
              <input
                type="checkbox"
                checked={settings.notifications[item.key]}
                onChange={(e) => updateNotificationPrefs({ [item.key]: e.target.checked })}
                className="h-4 w-4 rounded border-[#CBD8CD] text-forest-800 accent-forest-800"
              />
            </label>
          ))}
        </div>
      </Card>

      {/* Account & Security */}
      <Card className="space-y-4">
        <div className="flex items-center gap-2.5">
          <Lock className="h-5 w-5 text-forest-700 dark:text-mint-300" />
          <h3 className="font-display text-base font-bold text-charcoal-900 dark:text-white">
            Change Password
          </h3>
        </div>

        <form onSubmit={(e) => void handleChangePassword(e)} className="grid gap-4 sm:grid-cols-2">
          <Input
            id="set-cur-pw"
            type="password"
            label="Current password"
            value={pwForm.currentPassword}
            onChange={(e) => setPwForm({ ...pwForm, currentPassword: e.target.value })}
          />
          <Input
            id="set-new-pw"
            type="password"
            label="New password (8+ chars)"
            value={pwForm.newPassword}
            onChange={(e) => setPwForm({ ...pwForm, newPassword: e.target.value })}
          />
          <div className="sm:col-span-2 flex justify-end">
            <Button type="submit" size="sm" variant="outline" loading={savingPw}>
              Update Password
            </Button>
          </div>
        </form>
      </Card>

      {/* Account & Session Info */}
      <Card className="space-y-4">
        <div className="flex items-center gap-2.5">
          <Shield className="h-5 w-5 text-forest-700 dark:text-mint-300" />
          <h3 className="font-display text-base font-bold text-charcoal-900 dark:text-white">
            Account & Session
          </h3>
        </div>

        <div className="rounded-xl bg-canvas p-3.5 text-xs text-charcoal-600 dark:bg-[#0e1712] dark:text-emerald-200/80">
          <p>
            <strong>Backend Endpoint:</strong>{' '}
            <code className="rounded bg-mint-100 px-1.5 py-0.5 text-forest-900 dark:bg-forest-900/60 dark:text-mint-200">
              {API_BASE_URL || 'Vite dev proxy (/api → http://127.0.0.1:8000)'}
            </code>
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <Button
            variant="outline"
            size="sm"
            onClick={() => {
              clearChatMessages()
              showToast('Chat transcript cleared from view.', 'info')
            }}
          >
            Clear Chat Transcript
          </Button>
          {user ? (
            <Button
              variant="danger"
              size="sm"
              leftIcon={<LogOut className="h-4 w-4" />}
              onClick={() => {
                void signOut()
                showToast('Signed out cleanly.', 'info')
              }}
            >
              Sign Out
            </Button>
          ) : (
            <Link to="/login">
              <Button size="sm">Sign In</Button>
            </Link>
          )}
        </div>
      </Card>
    </div>
  )
}
