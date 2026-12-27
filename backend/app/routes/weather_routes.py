import logging
from typing import Iterator, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from sqlalchemy.orm import Session

from app.db.mysql import MySQLDatabaseError, get_db
from app.routes.auth_routes import get_current_user, get_optional_user
from app.schemas.auth_schema import UserProfileResponse
from app.schemas.disease_schema import WeatherSnapshot
from app.schemas.weather_history_schema import (
    WeatherHistoryCreateRequest,
    WeatherHistoryListResponse,
    WeatherHistoryResponse,
)
from app.services.weather_history_service import (
    WeatherHistoryError,
    weather_history_service,
)
from app.services.weather_service import weather_service

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/weather", tags=["Weather Context"])


def _weather_http_error(exc: WeatherHistoryError) -> HTTPException:
    return HTTPException(
        status_code=exc.status_code,
        detail={
            "success": False,
            "error": exc.code,
            "message": exc.message,
        },
    )


def _get_weather_db() -> Iterator[Session]:
    try:
        yield from get_db()
    except MySQLDatabaseError:
        raise _weather_http_error(
            WeatherHistoryError(
                "database_unavailable",
                "Weather history database is temporarily unavailable.",
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            )
        ) from None


@router.get("/current", response_model=WeatherSnapshot)
async def get_current_weather(
    request: Request,
    location_name: Optional[str] = Query(default=None),
    latitude: Optional[float] = Query(default=None, ge=-90.0, le=90.0),
    longitude: Optional[float] = Query(default=None, ge=-180.0, le=180.0),
    farm_id: Optional[str] = Query(default=None, max_length=64),
    save_history: bool = Query(default=False),
) -> WeatherSnapshot:
    snapshot = await weather_service.get_current_weather(
        latitude=latitude,
        longitude=longitude,
        location_name=location_name,
    )
    if save_history and farm_id and snapshot.available:
        user = get_optional_user(request)
        if user is not None:
            try:
                weather_history_service.save_snapshot(
                    user_id=user.id,
                    farm_id=farm_id,
                    snapshot=snapshot,
                )
            except WeatherHistoryError as exc:
                logger.info("Optional weather history save skipped (%s).", exc.code)
    return snapshot


@router.get("/history", response_model=WeatherHistoryListResponse)
async def list_weather_history(
    farm_id: Optional[str] = Query(default=None, max_length=64),
    limit: int = Query(default=50, ge=1, le=100),
    current_user: UserProfileResponse = Depends(get_current_user),
    db: Session = Depends(_get_weather_db),
) -> WeatherHistoryListResponse:
    try:
        items = weather_history_service.list_records(
            current_user.id,
            farm_id=farm_id,
            limit=limit,
            db=db,
        )
    except WeatherHistoryError as exc:
        raise _weather_http_error(exc) from None
    return WeatherHistoryListResponse(success=True, total=len(items), items=items)


@router.post(
    "/history",
    response_model=WeatherHistoryResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_weather_history(
    payload: WeatherHistoryCreateRequest,
    current_user: UserProfileResponse = Depends(get_current_user),
    db: Session = Depends(_get_weather_db),
) -> WeatherHistoryResponse:
    try:
        return weather_history_service.create_record(current_user.id, payload, db=db)
    except WeatherHistoryError as exc:
        raise _weather_http_error(exc) from None


@router.delete("/history/{weather_id}")
async def delete_weather_history(
    weather_id: str,
    current_user: UserProfileResponse = Depends(get_current_user),
    db: Session = Depends(_get_weather_db),
) -> dict[str, bool]:
    try:
        deleted = weather_history_service.delete_record(current_user.id, weather_id, db=db)
    except WeatherHistoryError as exc:
        raise _weather_http_error(exc) from None
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={
                "success": False,
                "error": "weather_history_not_found",
                "message": "Weather history record was not found for this account.",
            },
        )
    return {"success": True}
