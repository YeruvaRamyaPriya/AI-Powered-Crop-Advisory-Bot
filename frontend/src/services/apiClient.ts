import axios, { AxiosError } from 'axios'
import type { ApiErrorResponse } from '../types/api'

// Uses VITE_API_BASE_URL (defaulting to http://127.0.0.1:8000 per FRONTEND_API_INTEGRATION.md).
export const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000').replace(
  /\/+$/,
  '',
)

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
  timeout: 90000, // CPU BioCLIP & RAG embeddings can take several seconds on first call
  headers: {
    Accept: 'application/json',
  },
})

export function normalizeApiError(error: unknown): ApiClientError {
  if (error instanceof ApiClientError) {
    return error
  }

  if (axios.isAxiosError(error)) {
    const axiosErr = error as AxiosError<ApiErrorResponse | { detail?: string | Array<{ msg?: string }> }>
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
          'Unable to reach the KrishiMitra AI backend server. Ensure FastAPI is running at http://127.0.0.1:8000.',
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
