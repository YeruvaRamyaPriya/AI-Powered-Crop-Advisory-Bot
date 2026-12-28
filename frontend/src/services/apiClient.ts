import axios, { AxiosError } from 'axios'
import type { ApiErrorResponse } from '../types/api'

// In development, defaults to http://127.0.0.1:8000 (or VITE_API_BASE_URL when set).
// In production, defaults to same-origin ('') so HTTPS reverse-proxy deployments work
// without hardcoded localhost/127.0.0.1 dependencies.
const rawEnvBaseUrl = (import.meta.env.VITE_API_BASE_URL ?? '').trim()
export const API_BASE_URL = (
  rawEnvBaseUrl || (import.meta.env.DEV ? 'http://127.0.0.1:8000' : '')
).replace(/\/+$/, '')

if (
  typeof window !== 'undefined' &&
  window.location.protocol === 'https:' &&
  API_BASE_URL.startsWith('http://')
) {
  console.warn(
    'KrishiMitra AI: HTTPS frontend is configured with an insecure HTTP API base URL.',
  )
}

export class ApiClientError extends Error {
  status?: number
  errorCode?: string
  detail?: string | null
  payload?: unknown
  isNetworkError: boolean
  isTimeout: boolean

  constructor(params: {
    message: string
    status?: number
    errorCode?: string
    detail?: string | null
    payload?: unknown
    isNetworkError?: boolean
    isTimeout?: boolean
  }) {
    super(params.message)
    this.name = 'ApiClientError'
    this.status = params.status
    this.errorCode = params.errorCode
    this.detail = params.detail
    this.payload = params.payload
    this.isNetworkError = params.isNetworkError ?? false
    this.isTimeout = params.isTimeout ?? false
  }
}

export const apiClient = axios.create({
  baseURL: API_BASE_URL,
  timeout: 90000, // CPU BioCLIP & disease models can take several seconds on first call
  headers: {
    Accept: 'application/json',
  },
})

export function normalizeApiError(error: unknown): ApiClientError {
  if (error instanceof ApiClientError) {
    return error
  }

  if (axios.isAxiosError(error)) {
    const axiosErr = error as AxiosError<
      | ApiErrorResponse
      | {
          detail?:
            | string
            | Array<{ msg?: string }>
            | { success?: boolean; error?: string; error_code?: string; message?: string }
        }
    >
    const status = axiosErr.response?.status
    const data = axiosErr.response?.data

    if (axiosErr.code === 'ECONNABORTED') {
      return new ApiClientError({
        message: 'The request timed out while waiting for the backend AI model. Please try again.',
        status,
        errorCode: 'REQUEST_TIMEOUT',
        isTimeout: true,
      })
    }

    if (!axiosErr.response) {
      return new ApiClientError({
        message:
          'Unable to reach the KrishiMitra AI backend server. Please verify the service is online and check your connection.',
        errorCode: 'NETWORK_ERROR',
        isNetworkError: true,
      })
    }

    let message = axiosErr.message || 'An unexpected error occurred.'
    let errorCode: string | undefined
    let detail: string | null | undefined

    if (data && typeof data === 'object') {
      if ('error_code' in data && typeof data.error_code === 'string') {
        errorCode = data.error_code
      }
      if ('message' in data && typeof data.message === 'string' && data.message.trim()) {
        message = data.message
      } else if ('detail' in data) {
        if (typeof data.detail === 'string' && data.detail.trim()) {
          message = data.detail
          detail = data.detail
        } else if (Array.isArray(data.detail) && data.detail.length > 0) {
          message = data.detail
            .map((item) => item?.msg || JSON.stringify(item))
            .join('; ')
        } else if (data.detail && typeof data.detail === 'object') {
          const nested = data.detail as {
            error?: unknown
            error_code?: unknown
            message?: unknown
          }
          if (!errorCode) {
            if (typeof nested.error === 'string' && nested.error.trim()) {
              errorCode = nested.error
            } else if (typeof nested.error_code === 'string' && nested.error_code.trim()) {
              errorCode = nested.error_code
            }
          }
          if (typeof nested.message === 'string' && nested.message.trim()) {
            message = nested.message
            detail = nested.message
          }
        }
      }
      if ('detail' in data && typeof data.detail === 'string') {
        detail = data.detail
      }
    }

    return new ApiClientError({
      message,
      status,
      errorCode,
      detail,
      payload: data,
    })
  }

  if (error instanceof Error) {
    return new ApiClientError({ message: error.message })
  }

  return new ApiClientError({ message: 'An unknown error occurred.' })
}
