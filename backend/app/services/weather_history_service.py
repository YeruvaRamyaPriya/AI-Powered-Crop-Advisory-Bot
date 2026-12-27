from contextlib import contextmanager
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation
import logging
from typing import Any, Iterator, Optional

from sqlalchemy import func
from sqlalchemy.exc import DataError, IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from app.db.models import FarmRecord, WeatherHistoryRecord
from app.db.mysql import MySQLDatabaseError, SessionLocal
from app.schemas.disease_schema import WeatherSnapshot
from app.schemas.weather_history_schema import (
    WeatherHistoryCreateRequest,
    WeatherHistoryResponse,
)

logger = logging.getLogger(__name__)


class WeatherHistoryError(Exception):
    """Secret-safe exception raised for weather history persistence errors."""

    def __init__(self, code: str, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


def _parse_positive_int(value: Any) -> Optional[int]:
    cleaned = str(value if value is not None else "").strip()
    if not cleaned or not cleaned.isascii() or not cleaned.isdigit():
        return None
    parsed = int(cleaned)
    return parsed if parsed > 0 else None


def _to_decimal(value: Optional[float], max_abs: float) -> Optional[Decimal]:
    if value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if num != num or abs(num) > max_abs:
        return None
    return Decimal(f"{round(num, 2):.2f}")


def _epoch_to_utc_iso(epoch: Any, fallback_dt: Optional[datetime]) -> str:
    if epoch is not None:
        try:
            return datetime.fromtimestamp(float(epoch), tz=timezone.utc).isoformat()
        except (TypeError, ValueError, OSError):
            pass
    if fallback_dt is None:
        return datetime.now(timezone.utc).isoformat()
    if fallback_dt.tzinfo is None:
        return fallback_dt.replace(tzinfo=timezone.utc).isoformat()
    return fallback_dt.astimezone(timezone.utc).isoformat()


def _truncate(value: Optional[str], max_len: int) -> Optional[str]:
    if value is None:
        return None
    cleaned = value.strip()
    return cleaned[:max_len] if cleaned else None


@contextmanager
def _session_scope(db: Optional[Session] = None) -> Iterator[Session]:
    owns_session = db is None
    try:
        session = db if db is not None else SessionLocal()
    except (MySQLDatabaseError, SQLAlchemyError) as exc:
        logger.warning("MySQL weather history session error (%s).", type(exc).__name__)
        raise WeatherHistoryError(
            "database_unavailable",
            "Weather history database is temporarily unavailable.",
            status_code=503,
        ) from None

    try:
        yield session
    except WeatherHistoryError:
        session.rollback()
        raise
    except (IntegrityError, DataError) as exc:
        session.rollback()
        logger.warning("MySQL weather history constraint error (%s).", type(exc).__name__)
        raise WeatherHistoryError(
            "weather_history_invalid",
            "Weather record could not be saved due to invalid values.",
            status_code=422,
        ) from None
    except (MySQLDatabaseError, SQLAlchemyError) as exc:
        session.rollback()
        logger.warning("MySQL weather history query error (%s).", type(exc).__name__)
        raise WeatherHistoryError(
            "database_unavailable",
            "Weather history database is temporarily unavailable.",
            status_code=503,
        ) from None
    finally:
        if owns_session:
            session.close()


def _row_to_response(
    record: WeatherHistoryRecord,
    recorded_epoch: Any = None,
) -> WeatherHistoryResponse:
    return WeatherHistoryResponse(
        id=str(record.weather_id),
        farm_id=str(record.farm_id),
        temperature=float(record.temperature) if record.temperature is not None else None,
        humidity=float(record.humidity) if record.humidity is not None else None,
        rainfall=float(record.rainfall) if record.rainfall is not None else None,
        wind_speed=float(record.wind_speed) if record.wind_speed is not None else None,
        weather_condition=record.weather_condition,
        recorded_at=_epoch_to_utc_iso(recorded_epoch, record.recorded_at),
        forecast_date=record.forecast_date.isoformat() if record.forecast_date else None,
        source=record.source,
    )


class WeatherHistoryService:
    def create_record(
        self,
        user_id: str,
        req: WeatherHistoryCreateRequest,
        db: Optional[Session] = None,
    ) -> WeatherHistoryResponse:
        mysql_user_id = _parse_positive_int(user_id)
        mysql_farm_id = _parse_positive_int(req.farm_id)
        if mysql_user_id is None:
            raise WeatherHistoryError("user_not_found", "Account not found.", status_code=404)
        if mysql_farm_id is None:
            raise WeatherHistoryError(
                "farm_not_found",
                "Farm record was not found for this account.",
                status_code=404,
            )

        with _session_scope(db) as session:
            owned_farm = (
                session.query(FarmRecord.farm_id)
                .filter(
                    FarmRecord.farm_id == mysql_farm_id,
                    FarmRecord.user_id == mysql_user_id,
                )
                .first()
            )
            if owned_farm is None:
                raise WeatherHistoryError(
                    "farm_not_found",
                    "Farm record was not found for this account.",
                    status_code=404,
                )

            record = WeatherHistoryRecord(
                farm_id=mysql_farm_id,
                temperature=_to_decimal(req.temperature, 9999.99),
                humidity=_to_decimal(req.humidity, 9999.99),
                rainfall=_to_decimal(req.rainfall, 999999.99),
                wind_speed=_to_decimal(req.wind_speed, 99999.99),
                weather_condition=_truncate(req.weather_condition, 100),
                forecast_date=req.forecast_date,
                source=_truncate(req.source, 100) or "Open-Meteo",
            )
            session.add(record)
            session.flush()
            weather_id = record.weather_id
            session.commit()

            row = (
                session.query(
                    WeatherHistoryRecord,
                    func.unix_timestamp(WeatherHistoryRecord.recorded_at),
                )
                .filter(WeatherHistoryRecord.weather_id == weather_id)
                .first()
            )
            assert row is not None
            return _row_to_response(row[0], recorded_epoch=row[1])

    def save_snapshot(
        self,
        *,
        user_id: str,
        farm_id: str,
        snapshot: WeatherSnapshot,
        db: Optional[Session] = None,
    ) -> Optional[WeatherHistoryResponse]:
        if not snapshot.available:
            return None
        parsed_forecast_date: Optional[date] = None
        if snapshot.forecast_days:
            try:
                parsed_forecast_date = date.fromisoformat(snapshot.forecast_days[0].date)
            except (TypeError, ValueError):
                parsed_forecast_date = None
        rainfall_val = (
            snapshot.precipitation_mm
            if snapshot.precipitation_mm is not None
            else snapshot.rain_mm
        )
        req = WeatherHistoryCreateRequest(
            farm_id=farm_id,
            temperature=snapshot.temperature_c,
            humidity=snapshot.relative_humidity_pct,
            rainfall=rainfall_val,
            wind_speed=snapshot.wind_speed_kmh,
            weather_condition=snapshot.weather_condition,
            forecast_date=parsed_forecast_date,
            source=snapshot.source_provider or "Open-Meteo",
        )
        return self.create_record(user_id=user_id, req=req, db=db)

    def list_records(
        self,
        user_id: str,
        *,
        farm_id: Optional[str] = None,
        limit: int = 50,
        db: Optional[Session] = None,
    ) -> list[WeatherHistoryResponse]:
        mysql_user_id = _parse_positive_int(user_id)
        if mysql_user_id is None:
            return []
        safe_limit = max(1, min(limit, 100))

        mysql_farm_id: Optional[int] = None
        if farm_id is not None and str(farm_id).strip():
            mysql_farm_id = _parse_positive_int(farm_id)
            if mysql_farm_id is None:
                return []

        with _session_scope(db) as session:
            query = (
                session.query(
                    WeatherHistoryRecord,
                    func.unix_timestamp(WeatherHistoryRecord.recorded_at),
                )
                .join(FarmRecord, WeatherHistoryRecord.farm_id == FarmRecord.farm_id)
                .filter(FarmRecord.user_id == mysql_user_id)
            )
            if mysql_farm_id is not None:
                query = query.filter(WeatherHistoryRecord.farm_id == mysql_farm_id)

            rows = (
                query.order_by(
                    WeatherHistoryRecord.recorded_at.desc(),
                    WeatherHistoryRecord.weather_id.desc(),
                )
                .limit(safe_limit)
                .all()
            )
            return [_row_to_response(row[0], recorded_epoch=row[1]) for row in rows]

    def delete_record(
        self,
        user_id: str,
        weather_id: str,
        db: Optional[Session] = None,
    ) -> bool:
        mysql_user_id = _parse_positive_int(user_id)
        mysql_weather_id = _parse_positive_int(weather_id)
        if mysql_user_id is None or mysql_weather_id is None:
            return False

        with _session_scope(db) as session:
            record = (
                session.query(WeatherHistoryRecord)
                .join(FarmRecord, WeatherHistoryRecord.farm_id == FarmRecord.farm_id)
                .filter(
                    WeatherHistoryRecord.weather_id == mysql_weather_id,
                    FarmRecord.user_id == mysql_user_id,
                )
                .first()
            )
            if record is None:
                return False
            session.delete(record)
            session.commit()
            return True


weather_history_service = WeatherHistoryService()
