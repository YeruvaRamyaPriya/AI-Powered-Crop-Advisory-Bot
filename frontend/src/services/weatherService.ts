import { apiClient, normalizeApiError } from './apiClient'
import type { WeatherSnapshot } from '../types/api'

export interface WeatherHistoryRecord {
  id: string
  farm_id: string
  temperature: number | null
  humidity: number | null
  rainfall: number | null
  wind_speed: number | null
  weather_condition: string | null
  recorded_at: string
  forecast_date: string | null
  source: string | null
}

export async function fetchCurrentWeather(params: {
  location_name?: string
  latitude?: number
  longitude?: number
  farm_id?: string
  save_history?: boolean
}): Promise<WeatherSnapshot> {
  try {
    const res = await apiClient.get<WeatherSnapshot>('/api/weather/current', {
      params,
      timeout: 12000,
    })
    return res.data
  } catch (err) {
    throw normalizeApiError(err)
  }
}

export async function listWeatherHistory(params?: {
  farm_id?: string
  limit?: number
}): Promise<WeatherHistoryRecord[]> {
  try {
    const res = await apiClient.get<{
      success: boolean
      total: number
      items: WeatherHistoryRecord[]
    }>('/api/weather/history', { params })
    return res.data.items ?? []
  } catch (err) {
    throw normalizeApiError(err)
  }
}

export async function deleteWeatherHistory(weatherId: string): Promise<void> {
  try {
    await apiClient.delete(`/api/weather/history/${encodeURIComponent(weatherId)}`)
  } catch (err) {
    throw normalizeApiError(err)
  }
}
