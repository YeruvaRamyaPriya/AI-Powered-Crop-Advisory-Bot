import { useEffect, useState, type FormEvent, type ReactNode } from 'react'
import { Link, useLocation, useNavigate } from 'react-router-dom'
import {
  AlertCircle,
  ArrowLeft,
  CheckCircle2,
  Eye,
  EyeOff,
  Globe2,
  Lock,
  Mail,
  MapPin,
  Phone,
  User,
} from 'lucide-react'
import heroFarmImg from '../assets/hero-farm.jpg'
import { Logo } from '../components/Logo'
import { Button } from '../components/ui/Button'
import { Input, Select } from '../components/ui/Input'
import { useApp } from '../context/AppContext'
import { useToast } from '../context/ToastContext'
import { ApiClientError, requestForgotPassword } from '../services'
import type { SupportedLanguage } from '../types/api'
import { getFriendlyErrorMessage } from '../utils/uiI18n'

function AuthShell({
  title,
  subtitle,
  children,
}: {
  title: string
  subtitle: string
  children: ReactNode
}) {
  return (
    <div className="grid min-h-screen lg:grid-cols-12">
      <div className="relative hidden overflow-hidden bg-forest-950 lg:col-span-6 lg:flex lg:flex-col lg:justify-between lg:p-10">
        <img
          src={heroFarmImg}
          alt="Lush green agricultural fields"
          className="absolute inset-0 h-full w-full object-cover opacity-55"
        />
        <div className="absolute inset-0 bg-gradient-to-t from-forest-950 via-forest-950/60 to-forest-950/35" />

        <div className="relative z-10 flex items-center justify-between">
          <Link to="/" className="inline-block rounded-2xl bg-white/95 px-4 py-2.5 shadow-md">
            <Logo size="sm" />
          </Link>
          <Link
            to="/"
            className="inline-flex items-center gap-1.5 rounded-xl bg-white/15 px-3 py-1.5 text-xs font-medium text-white backdrop-blur-xs hover:bg-white/25"
          >
            <ArrowLeft className="h-3.5 w-3.5" />
            Home
          </Link>
        </div>

        <div className="relative z-10 max-w-md space-y-4 text-white">
          <h2 className="font-display text-3xl font-extrabold leading-tight">
            Smarter Farming Starts with Trusted AI Guidance.
          </h2>
          <p className="text-sm leading-relaxed text-mint-100/90">
            Save your farm profiles, track crop disease screenings over time, receive local weather
            observations, and consult NIPHM crop manuals in English, తెలుగు, or हिन्दी.
          </p>
        </div>
      </div>

      <div className="flex flex-col justify-center bg-canvas px-4 py-10 sm:px-8 lg:col-span-6 lg:px-14 dark:bg-[#0c1410]">
        <div className="mx-auto w-full max-w-md space-y-6">
          <div className="flex items-center justify-between lg:hidden">
            <Link to="/">
              <Logo size="sm" />
            </Link>
            <Link
              to="/"
              className="inline-flex items-center gap-1 text-xs font-medium text-charcoal-500 hover:text-forest-800 dark:text-emerald-200/70"
            >
              <ArrowLeft className="h-3.5 w-3.5" />
              Home
            </Link>
          </div>

          <div>
            <h1 className="font-display text-2xl font-extrabold tracking-tight text-charcoal-900 sm:text-3xl dark:text-white">
              {title}
            </h1>
            <p className="mt-1.5 text-sm text-charcoal-500 dark:text-emerald-200/70">{subtitle}</p>
          </div>

          {children}
        </div>
      </div>
    </div>
  )
}

export function LoginPage() {
  const navigate = useNavigate()
  const location = useLocation()
  const { signIn, isAuthenticated, settings } = useApp()
  const { showToast } = useToast()

  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [showPassword, setShowPassword] = useState(false)
  const [submitting, setSubmitting] = useState(false)
  const [serverError, setServerError] = useState<string | null>(null)
  const [errors, setErrors] = useState<{ email?: string; password?: string }>({})

  const redirectTo =
    (location.state as { from?: string } | null)?.from && (location.state as { from?: string }).from !== '/login'
      ? (location.state as { from: string }).from
      : '/dashboard'

  useEffect(() => {
    if (isAuthenticated) {
      navigate(redirectTo, { replace: true })
    }
  }, [isAuthenticated, navigate, redirectTo])

  const handleSubmit = async (event: FormEvent) => {
    event.preventDefault()
    setServerError(null)
    const nextErrors: { email?: string; password?: string } = {}
    if (!email.trim() || !/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email.trim())) {
      nextErrors.email = 'Please enter a valid email address.'
    }
    if (!password) {
      nextErrors.password = 'Please enter your password.'
    }
    setErrors(nextErrors)
    if (Object.keys(nextErrors).length > 0) return

    setSubmitting(true)
    try {
      await signIn({ email: email.trim(), password })
      showToast('Signed in successfully.', 'success')
      navigate(redirectTo, { replace: true })
    } catch (err) {
      const apiErr = err instanceof ApiClientError ? err : null
      setServerError(getFriendlyErrorMessage(apiErr, settings.language))
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <AuthShell
      title="Welcome back"
      subtitle="Sign in to open your saved farms, live weather, and crop diagnosis history."
    >
      {serverError && (
        <div className="flex items-start gap-2 rounded-xl border border-red-200 bg-red-50 px-3.5 py-2.5 text-xs text-red-800 dark:border-red-900/70 dark:bg-red-950/40 dark:text-red-200">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
          <p>{serverError}</p>
        </div>
      )}

      <form onSubmit={(e) => void handleSubmit(e)} className="space-y-4" noValidate>
        <Input
          id="login-email"
          type="email"
          label="Email address"
          placeholder="farmer@example.com"
          value={email}
          onChange={(e) => setEmail(e.target.value)}
          error={errors.email}
          leftIcon={<Mail className="h-4 w-4" />}
          autoComplete="email"
        />

        <Input
          id="login-password"
          type={showPassword ? 'text' : 'password'}
          label="Password"
          placeholder="Enter your password"
          value={password}
          onChange={(e) => setPassword(e.target.value)}
          error={errors.password}
          leftIcon={<Lock className="h-4 w-4" />}
          autoComplete="current-password"
          rightSlot={
            <button
              type="button"
              onClick={() => setShowPassword((prev) => !prev)}
              className="rounded-lg p-1.5 text-charcoal-400 hover:text-charcoal-700 dark:text-emerald-200/60 dark:hover:text-white"
              aria-label={showPassword ? 'Hide password' : 'Show password'}
            >
              {showPassword ? <EyeOff className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
            </button>
          }
        />

        <div className="flex items-center justify-end text-xs">
          <Link
            to="/forgot-password"
            className="font-semibold text-forest-800 hover:underline dark:text-mint-300"
          >
            Forgot password?
          </Link>
        </div>

        <Button type="submit" size="lg" className="w-full" loading={submitting}>
          Sign In
        </Button>
      </form>

      <p className="text-center text-sm text-charcoal-500 dark:text-emerald-200/70">
        New to KrishiMitra AI?{' '}
        <Link
          to="/register"
          className="font-semibold text-forest-800 hover:underline dark:text-mint-300"
        >
          Create a farmer account
        </Link>
      </p>
    </AuthShell>
  )
}

export function RegisterPage() {
  const navigate = useNavigate()
  const { signUp, isAuthenticated, settings } = useApp()
  const { showToast } = useToast()

  const [form, setForm] = useState({
    fullName: '',
    email: '',
    phone: '',
    preferredLanguage: settings.language as SupportedLanguage,
    farmLocation: '',
    password: '',
    confirmPassword: '',
  })
  const [showPassword, setShowPassword] = useState(false)
  const [submitting, setSubmitting] = useState(false)
  const [serverError, setServerError] = useState<string | null>(null)
  const [errors, setErrors] = useState<Record<string, string>>({})

  useEffect(() => {
    if (isAuthenticated) {
      navigate('/dashboard', { replace: true })
    }
  }, [isAuthenticated, navigate])

  const handleSubmit = async (event: FormEvent) => {
    event.preventDefault()
    setServerError(null)
    const next: Record<string, string> = {}
    if (!form.fullName.trim() || form.fullName.trim().length < 2) {
      next.fullName = 'Please enter your full name.'
    }
    if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(form.email.trim())) {
      next.email = 'Please enter a valid email address.'
    }
    if (form.phone && !/^[0-9+\-\s()]{7,18}$/.test(form.phone.trim())) {
      next.phone = 'Enter a valid phone number.'
    }
    if (form.password.length < 8) {
      next.password = 'Use at least 8 characters.'
    }
    if (form.password !== form.confirmPassword) {
      next.confirmPassword = 'Passwords do not match.'
    }
    setErrors(next)
    if (Object.keys(next).length > 0) return

    setSubmitting(true)
    try {
      await signUp({
        full_name: form.fullName.trim(),
        email: form.email.trim(),
        password: form.password,
        phone_number: form.phone.trim() || '',
        preferred_language: form.preferredLanguage,
        farm_location: form.farmLocation.trim() || '',
      })
      showToast('Farmer account created and signed in.', 'success')
      navigate('/dashboard', { replace: true })
    } catch (err) {
      const apiErr = err instanceof ApiClientError ? err : null
      setServerError(getFriendlyErrorMessage(apiErr, settings.language))
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <AuthShell
      title="Create your farmer account"
      subtitle="Save your preferred language, farm profiles, and plant diagnosis history securely."
    >
      {serverError && (
        <div className="flex items-start gap-2 rounded-xl border border-red-200 bg-red-50 px-3.5 py-2.5 text-xs text-red-800 dark:border-red-900/70 dark:bg-red-950/40 dark:text-red-200">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
          <p>{serverError}</p>
        </div>
      )}

      <form onSubmit={(e) => void handleSubmit(e)} className="space-y-3.5" noValidate>
        <Input
          id="reg-name"
          label="Full name"
          placeholder="Ramesh Kumar"
          value={form.fullName}
          onChange={(e) => setForm({ ...form, fullName: e.target.value })}
          error={errors.fullName}
          leftIcon={<User className="h-4 w-4" />}
        />
        <Input
          id="reg-email"
          type="email"
          label="Email address"
          placeholder="ramesh@example.com"
          value={form.email}
          onChange={(e) => setForm({ ...form, email: e.target.value })}
          error={errors.email}
          leftIcon={<Mail className="h-4 w-4" />}
        />
        <div className="grid gap-3.5 sm:grid-cols-2">
          <Input
            id="reg-phone"
            label="Phone number (optional)"
            placeholder="+91 98765 43210"
            value={form.phone}
            onChange={(e) => setForm({ ...form, phone: e.target.value })}
            error={errors.phone}
            leftIcon={<Phone className="h-4 w-4" />}
          />
          <Select
            id="reg-language"
            label="Preferred language"
            value={form.preferredLanguage}
            onChange={(e) =>
              setForm({ ...form, preferredLanguage: e.target.value as SupportedLanguage })
            }
          >
            <option value="en">English</option>
            <option value="te">తెలుగు (Telugu)</option>
            <option value="hi">हिन्दी (Hindi)</option>
          </Select>
        </div>

        <Input
          id="reg-location"
          label="Farm location (optional)"
          placeholder="e.g., Guntur, Andhra Pradesh"
          value={form.farmLocation}
          onChange={(e) => setForm({ ...form, farmLocation: e.target.value })}
          leftIcon={<MapPin className="h-4 w-4" />}
          hint="Used automatically for local weather & disease advisories."
        />

        <Input
          id="reg-password"
          type={showPassword ? 'text' : 'password'}
          label="Password"
          placeholder="At least 8 characters"
          value={form.password}
          onChange={(e) => setForm({ ...form, password: e.target.value })}
          error={errors.password}
          leftIcon={<Lock className="h-4 w-4" />}
          rightSlot={
            <button
              type="button"
              onClick={() => setShowPassword((prev) => !prev)}
              className="rounded-lg p-1.5 text-charcoal-400 hover:text-charcoal-700"
              aria-label={showPassword ? 'Hide password' : 'Show password'}
            >
              {showPassword ? <EyeOff className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
            </button>
          }
        />
        <Input
          id="reg-confirm"
          type={showPassword ? 'text' : 'password'}
          label="Confirm password"
          placeholder="Repeat your password"
          value={form.confirmPassword}
          onChange={(e) => setForm({ ...form, confirmPassword: e.target.value })}
          error={errors.confirmPassword}
          leftIcon={<Lock className="h-4 w-4" />}
        />

        <div className="flex items-center gap-2 rounded-xl bg-mint-50/80 px-3 py-2 text-[11px] text-charcoal-600 dark:bg-[#111e16] dark:text-emerald-200/75">
          <Globe2 className="h-3.5 w-3.5 shrink-0 text-forest-700 dark:text-mint-300" />
          <span>Your password is securely hashed with scrypt on the backend.</span>
        </div>

        <Button type="submit" size="lg" className="w-full" loading={submitting}>
          Create Account
        </Button>
      </form>

      <p className="text-center text-sm text-charcoal-500 dark:text-emerald-200/70">
        Already have an account?{' '}
        <Link
          to="/login"
          className="font-semibold text-forest-800 hover:underline dark:text-mint-300"
        >
          Sign in
        </Link>
      </p>
    </AuthShell>
  )
}

export function ForgotPasswordPage() {
  const { settings } = useApp()
  const [email, setEmail] = useState('')
  const [error, setError] = useState('')
  const [submitting, setSubmitting] = useState(false)
  const [resultMessage, setResultMessage] = useState<string | null>(null)

  const handleSubmit = async (event: FormEvent) => {
    event.preventDefault()
    if (!email.trim() || !/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email.trim())) {
      setError('Please enter a valid email address.')
      return
    }
    setError('')
    setSubmitting(true)
    try {
      const res = await requestForgotPassword(email.trim())
      setResultMessage(res.message)
    } catch (err) {
      const apiErr = err instanceof ApiClientError ? err : null
      setError(getFriendlyErrorMessage(apiErr, settings.language))
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <AuthShell
      title="Reset your password"
      subtitle="Submit a password reset request for your registered email address."
    >
      {resultMessage ? (
        <div className="space-y-4 rounded-2xl border border-emerald-200 bg-mint-50 p-5 text-sm text-emerald-950 dark:border-emerald-800/70 dark:bg-emerald-950/40 dark:text-emerald-100">
          <div className="flex items-center gap-2 font-bold">
            <CheckCircle2 className="h-5 w-5 text-leaf-600 dark:text-emerald-400" />
            <span>Reset Request Recorded</span>
          </div>
          <p className="leading-relaxed">{resultMessage}</p>
          <Link to="/login" className="block">
            <Button variant="outline" className="w-full">
              Back to Sign In
            </Button>
          </Link>
        </div>
      ) : (
        <form onSubmit={(e) => void handleSubmit(e)} className="space-y-4" noValidate>
          <Input
            id="forgot-email"
            type="email"
            label="Email address"
            placeholder="farmer@example.com"
            value={email}
            onChange={(e) => setEmail(e.target.value)}
            error={error}
            leftIcon={<Mail className="h-4 w-4" />}
          />
          <Button type="submit" size="lg" className="w-full" loading={submitting}>
            Request Password Reset
          </Button>
          <Link
            to="/login"
            className="flex items-center justify-center gap-1.5 text-sm font-medium text-charcoal-500 hover:text-forest-800 dark:text-emerald-200/70"
          >
            <ArrowLeft className="h-4 w-4" />
            Back to Sign In
          </Link>
        </form>
      )}
    </AuthShell>
  )
}
