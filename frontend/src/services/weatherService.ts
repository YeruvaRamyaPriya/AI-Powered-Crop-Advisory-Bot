import { apiClient, normalizeApiError } from './apiClient'
import type { WeatherSnapshot } from '../types/api'

export async function fetchCurrentWeather(params: {
  location_name?: string
  latitude?: number
  longitude?: number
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
