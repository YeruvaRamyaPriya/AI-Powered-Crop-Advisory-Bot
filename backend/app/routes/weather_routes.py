from typing import Optional
from fastapi import APIRouter, Query

from app.schemas.disease_schema import WeatherSnapshot
from app.services.weather_service import weather_service

router = APIRouter(prefix="/api/weather", tags=["Weather Context"])


@router.get("/current", response_model=WeatherSnapshot)
async def get_current_weather(
    location_name: Optional[str] = Query(default=None),
    latitude: Optional[float] = Query(default=None, ge=-90.0, le=90.0),
    longitude: Optional[float] = Query(default=None, ge=-180.0, le=180.0),
) -> WeatherSnapshot:
    return await weather_service.get_current_weather(
        latitude=latitude,
        longitude=longitude,
        location_name=location_name,
    )
