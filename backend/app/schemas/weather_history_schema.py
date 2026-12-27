from datetime import date
from typing import Optional

from pydantic import BaseModel, Field


class WeatherHistoryCreateRequest(BaseModel):
    farm_id: str = Field(..., min_length=1, max_length=64)
    temperature: Optional[float] = Field(default=None, ge=-100.0, le=100.0)
    humidity: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    rainfall: Optional[float] = Field(default=None, ge=0.0, le=10000.0)
    wind_speed: Optional[float] = Field(default=None, ge=0.0, le=500.0)
    weather_condition: Optional[str] = Field(default=None, max_length=100)
    forecast_date: Optional[date] = None
    source: Optional[str] = Field(default="Open-Meteo", max_length=100)


class WeatherHistoryResponse(BaseModel):
    id: str
    farm_id: str
    temperature: Optional[float] = None
    humidity: Optional[float] = None
    rainfall: Optional[float] = None
    wind_speed: Optional[float] = None
    weather_condition: Optional[str] = None
    recorded_at: str
    forecast_date: Optional[str] = None
    source: Optional[str] = None


class WeatherHistoryListResponse(BaseModel):
    success: bool = True
    total: int
    items: list[WeatherHistoryResponse] = Field(default_factory=list)
