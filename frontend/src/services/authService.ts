import { apiClient, normalizeApiError } from './apiClient'
import type { SupportedLanguage } from '../types/api'

export interface UserProfile {
  id: string
  full_name: string
  email: string
  phone_number: string
  preferred_language: SupportedLanguage
  farm_location: string
  district: string
  state: string
  created_at: string
  updated_at: string
}

export interface AuthTokenResponse {
  success: boolean
  access_token: string
  token_type: 'bearer'
  expires_at: string
  user: UserProfile
}

export interface SignUpPayload {
  full_name: string
  email: string
  password: string
  phone_number?: string
  preferred_language: SupportedLanguage
  farm_location?: string
}

export interface LoginPayload {
  email: string
  password: string
}

export interface UpdateProfilePayload {
  full_name?: string
  phone_number?: string
  preferred_language?: SupportedLanguage
  farm_location?: string
  district?: string
  state?: string
}

export interface ChangePasswordPayload {
  current_password: string
  new_password: string
}

export interface ForgotPasswordResponse {
  success: boolean
  email_delivery_configured: boolean
  message: string
}

const TOKEN_STORAGE_KEY = 'krishimitra_auth_token_v1'
const TOKEN_EXPIRES_KEY = 'krishimitra_auth_expires_v1'

let initialized = false
let onUnauthorizedCallback: (() => void) | null = null

export function getStoredToken(): string | null {
  try {
    const token = localStorage.getItem(TOKEN_STORAGE_KEY)
    const exp = localStorage.getItem(TOKEN_EXPIRES_KEY)
    if (!token) return null
    if (exp) {
      const expTime = new Date(exp).getTime()
      if (!Number.isNaN(expTime) && Date.now() >= expTime) {
        clearStoredToken()
        return null
      }
    }
    return token
  } catch {
    return null
  }
}

export function setStoredToken(token: string, expiresAt: string): void {
  try {
    localStorage.setItem(TOKEN_STORAGE_KEY, token)
    localStorage.setItem(TOKEN_EXPIRES_KEY, expiresAt)
  } catch {
    // ignore storage errors
  }
}

export function clearStoredToken(): void {
  try {
    localStorage.removeItem(TOKEN_STORAGE_KEY)
    localStorage.removeItem(TOKEN_EXPIRES_KEY)
  } catch {
    // ignore storage errors
  }
}

export function registerAuthInterceptors(onUnauthorized: () => void): void {
  onUnauthorizedCallback = onUnauthorized
  if (initialized) return
  initialized = true

  apiClient.interceptors.request.use((config) => {
    const token = getStoredToken()
    if (token) {
      config.headers = config.headers ?? {}
      config.headers.Authorization = `Bearer ${token}`
    }
    return config
  })

  apiClient.interceptors.response.use(
    (response) => response,
    (error) => {
      const status = error?.response?.status
      const reqUrl = String(error?.config?.url ?? '')
      if (status === 401 && !reqUrl.includes('/api/auth/login') && !reqUrl.includes('/api/auth/signup')) {
        const hadToken = Boolean(getStoredToken())
        clearStoredToken()
        if (hadToken && onUnauthorizedCallback) {
          onUnauthorizedCallback()
        }
      }
      return Promise.reject(error)
    },
  )
}

export async function signUpAccount(payload: SignUpPayload): Promise<AuthTokenResponse> {
  try {
    const res = await apiClient.post<AuthTokenResponse>('/api/auth/signup', payload)
    setStoredToken(res.data.access_token, res.data.expires_at)
    return res.data
  } catch (err) {
    throw normalizeApiError(err)
  }
}

export async function loginAccount(payload: LoginPayload): Promise<AuthTokenResponse> {
  try {
    const res = await apiClient.post<AuthTokenResponse>('/api/auth/login', payload)
    setStoredToken(res.data.access_token, res.data.expires_at)
    return res.data
  } catch (err) {
    throw normalizeApiError(err)
  }
}

export async function logoutAccount(): Promise<void> {
  try {
    if (getStoredToken()) {
      await apiClient.post('/api/auth/logout')
    }
  } catch {
    // Even if backend call fails (expired/offline), clear local session cleanly
  } finally {
    clearStoredToken()
  }
}

export async function fetchCurrentUser(): Promise<UserProfile> {
  try {
    const res = await apiClient.get<UserProfile>('/api/auth/me')
    return res.data
  } catch (err) {
    throw normalizeApiError(err)
  }
}

export async function updateCurrentUser(payload: UpdateProfilePayload): Promise<UserProfile> {
  try {
    const res = await apiClient.patch<UserProfile>('/api/auth/me', payload)
    return res.data
  } catch (err) {
    throw normalizeApiError(err)
  }
}

export async function changeAccountPassword(payload: ChangePasswordPayload): Promise<{ success: boolean; message: string }> {
  try {
    const res = await apiClient.post<{ success: boolean; message: string }>('/api/auth/change-password', payload)
    return res.data
  } catch (err) {
    throw normalizeApiError(err)
  }
}

export async function requestForgotPassword(email: string): Promise<ForgotPasswordResponse> {
  try {
    const res = await apiClient.post<ForgotPasswordResponse>('/api/auth/forgot-password', { email })
    return res.data
  } catch (err) {
    throw normalizeApiError(err)
  }
}
