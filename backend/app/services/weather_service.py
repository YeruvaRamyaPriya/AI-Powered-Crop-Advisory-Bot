import logging
import os
from typing import Awaitable, Callable, Optional

import httpx

from app.schemas.disease_schema import WeatherForecastDay, WeatherSnapshot

logger = logging.getLogger(__name__)

OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
OPEN_METEO_GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
DEFAULT_WEATHER_TIMEOUT_SECONDS = float(os.getenv("WEATHER_TIMEOUT_SECONDS", "4.5"))

WMO_WEATHER_DESCRIPTIONS: dict[int, str] = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    71: "Slight snow",
    80: "Slight rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    95: "Thunderstorm",
    96: "Thunderstorm with slight hail",
    99: "Thunderstorm with heavy hail",
}


class WeatherService:
    """
    Lightweight async weather service backed by Open-Meteo (no API key required).
    Weather is strictly advisory context for Section 5 and NEVER gates or fabricates
    plant or disease predictions when offline or when location is omitted.
    """

    def __init__(
        self,
        timeout_seconds: float | None = None,
        json_fetcher: Callable[[str, dict], Awaitable[dict]] | None = None,
    ) -> None:
        self.timeout_seconds = (
            timeout_seconds if timeout_seconds is not None else DEFAULT_WEATHER_TIMEOUT_SECONDS
        )
        self._json_fetcher = json_fetcher

    async def _fetch_json(self, url: str, params: dict) -> dict:
        if self._json_fetcher is not None:
            return await self._json_fetcher(url, params)
        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            resp = await client.get(url, params=params)
            resp.raise_for_status()
            return resp.json()

    async def _geocode_location(self, location_name: str) -> Optional[tuple[float, float, str]]:
        raw = (location_name or "").strip()
        if not raw:
            return None
        candidates = [raw]
        if "," in raw:
            city_only = raw.split(",")[0].strip()
            if city_only and city_only not in candidates:
                candidates.append(city_only)

        for query in candidates:
            data = await self._fetch_json(
                OPEN_METEO_GEOCODE_URL,
                {"name": query, "count": 1, "language": "en", "format": "json"},
            )
            results = data.get("results") or []
            if results:
                top = results[0]
                lat = float(top["latitude"])
                lon = float(top["longitude"])
                parts = [p for p in (top.get("name"), top.get("admin1"), top.get("country")) if p]
                resolved = ", ".join(parts) if parts else raw
                return lat, lon, resolved
        return None

    async def get_current_weather(
        self,
        latitude: Optional[float] = None,
        longitude: Optional[float] = None,
        location_name: Optional[str] = None,
    ) -> WeatherSnapshot:
        cleaned_loc = (location_name or "").strip() or None
        if (latitude is None or longitude is None) and cleaned_loc is None:
            return WeatherSnapshot(
                available=False,
                status="unavailable",
                message="Weather information unavailable (no farm or GPS location provided).",
            )

        try:
            lat = latitude
            lon = longitude
            resolved_name = cleaned_loc
            if lat is None or lon is None:
                geo = await self._geocode_location(cleaned_loc or "")
                if geo is None:
                    return WeatherSnapshot(
                        available=False,
                        status="unavailable",
                        location_name=cleaned_loc,
                        message="Weather information unavailable (location could not be resolved).",
                    )
                lat, lon, resolved_name = geo
            elif resolved_name is None:
                resolved_name = f"GPS ({lat:.2f}, {lon:.2f})"

            forecast = await self._fetch_json(
                OPEN_METEO_FORECAST_URL,
                {
                    "latitude": round(float(lat), 4),
                    "longitude": round(float(lon), 4),
                    "current": (
                        "temperature_2m,relative_humidity_2m,precipitation,rain,"
                        "weather_code,wind_speed_10m"
                    ),
                    "daily": (
                        "weather_code,temperature_2m_max,temperature_2m_min,"
                        "precipitation_sum,precipitation_probability_max"
                    ),
                    "timezone": "auto",
                    "forecast_days": 3,
                },
            )
            cur = forecast.get("current") or {}
            temp = cur.get("temperature_2m")
            hum = cur.get("relative_humidity_2m")
            precip = cur.get("precipitation")
            rain = cur.get("rain")
            wind = cur.get("wind_speed_10m")
            wcode = cur.get("weather_code")
            obs_time = cur.get("time")

            if temp is None and hum is None:
                return WeatherSnapshot(
                    available=False,
                    status="unavailable",
                    location_name=resolved_name,
                    latitude=round(float(lat), 4),
                    longitude=round(float(lon), 4),
                    message="Weather information unavailable (incomplete reading from provider).",
                )

            cond_text = (
                WMO_WEATHER_DESCRIPTIONS.get(int(wcode), f"Weather code {wcode}")
                if wcode is not None
                else None
            )

            daily = forecast.get("daily") or {}
            dates = daily.get("time") or []
            max_t = daily.get("temperature_2m_max") or []
            min_t = daily.get("temperature_2m_min") or []
            precip_sum = daily.get("precipitation_sum") or []
            precip_prob = daily.get("precipitation_probability_max") or []
            daily_codes = daily.get("weather_code") or []

            forecast_days: list[WeatherForecastDay] = []
            for idx, day_str in enumerate(dates[:3]):
                dc = daily_codes[idx] if idx < len(daily_codes) else None
                d_cond = (
                    WMO_WEATHER_DESCRIPTIONS.get(int(dc), f"Weather code {dc}")
                    if dc is not None
                    else None
                )
                forecast_days.append(
                    WeatherForecastDay(
                        date=str(day_str),
                        temp_max_c=float(max_t[idx]) if idx < len(max_t) and max_t[idx] is not None else None,
                        temp_min_c=float(min_t[idx]) if idx < len(min_t) and min_t[idx] is not None else None,
                        precipitation_mm=float(precip_sum[idx]) if idx < len(precip_sum) and precip_sum[idx] is not None else None,
                        precipitation_probability_pct=(
                            float(precip_prob[idx])
                            if idx < len(precip_prob) and precip_prob[idx] is not None
                            else None
                        ),
                        weather_condition=d_cond,
                    )
                )

            forecast_summary: Optional[str] = None
            if forecast_days:
                rain_probs = [
                    d.precipitation_probability_pct
                    for d in forecast_days
                    if d.precipitation_probability_pct is not None
                ]
                rain_totals = [
                    d.precipitation_mm for d in forecast_days if d.precipitation_mm is not None
                ]
                parts = [f"Next {len(forecast_days)}-day outlook available"]
                if rain_probs:
                    parts.append(f"peak rain chance {max(rain_probs):.0f}%")
                if rain_totals:
                    parts.append(f"total forecast rain {sum(rain_totals):.1f} mm")
                forecast_summary = "; ".join(parts) + "."

            return WeatherSnapshot(
                available=True,
                status="available",
                location_name=resolved_name,
                latitude=round(float(lat), 4),
                longitude=round(float(lon), 4),
                temperature_c=float(temp) if temp is not None else None,
                relative_humidity_pct=float(hum) if hum is not None else None,
                precipitation_mm=float(precip) if precip is not None else None,
                rain_mm=float(rain) if rain is not None else None,
                wind_speed_kmh=float(wind) if wind is not None else None,
                weather_condition=cond_text,
                observed_at=str(obs_time) if obs_time is not None else None,
                source_provider="Open-Meteo",
                forecast_days=forecast_days,
                forecast_summary=forecast_summary,
                message="Live local weather observations retrieved.",
            )
        except Exception as exc:
            logger.info("Weather lookup unavailable (%s).", type(exc).__name__)
            return WeatherSnapshot(
                available=False,
                status="unavailable",
                location_name=cleaned_loc,
                latitude=round(float(latitude), 4) if latitude is not None else None,
                longitude=round(float(longitude), 4) if longitude is not None else None,
                message="Weather information unavailable.",
            )


weather_service = WeatherService()
