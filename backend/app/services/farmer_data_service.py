import base64
from contextlib import contextmanager
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import io
import json
import logging
from pathlib import Path
import re
from typing import Any, Iterator, Optional
import uuid

from PIL import Image, ImageOps
from sqlalchemy import func
from sqlalchemy.exc import DataError, IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session, selectinload

from app.db.database import get_uploads_dir
from app.db.models import CropRecord, DiagnosisRecord, FarmRecord
from app.db.mysql import MySQLDatabaseError, SessionLocal
from app.schemas.auth_schema import (
    DiagnosisHistoryDetailResponse,
    DiagnosisHistorySaveRequest,
    DiagnosisHistorySummaryItem,
    FarmCreateRequest,
    FarmResponse,
    FarmUpdateRequest,
)

logger = logging.getLogger(__name__)

_MAX_CROP_NAME_LEN = 150


class FarmerDataError(Exception):
    """Secret-safe exception raised for farm persistence and validation errors."""

    def __init__(self, code: str, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _timestamp_to_iso(dt: Optional[datetime]) -> str:
    if dt is None:
        return _utc_iso()
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc).isoformat()
    return dt.astimezone(timezone.utc).isoformat()


def _parse_positive_int(value: Any) -> Optional[int]:
    cleaned = str(value if value is not None else "").strip()
    if not cleaned or not cleaned.isascii() or not cleaned.isdigit():
        return None
    parsed = int(cleaned)
    return parsed if parsed > 0 else None


def _to_area_decimal(size_acres: float) -> Decimal:
    try:
        return Decimal(str(round(float(size_acres), 2)))
    except (InvalidOperation, ValueError, TypeError):
        raise FarmerDataError(
            "invalid_farm_area",
            "Farm size must be a valid positive number.",
            status_code=422,
        ) from None


def _normalize_crop_names(crops: list[str]) -> list[str]:
    normalized: list[str] = []
    seen: set[str] = set()
    for raw in crops:
        cleaned = str(raw).strip()
        if not cleaned:
            continue
        if len(cleaned) > _MAX_CROP_NAME_LEN:
            raise FarmerDataError(
                "invalid_crop_name",
                f"Each crop name must be {_MAX_CROP_NAME_LEN} characters or fewer.",
                status_code=422,
            )
        key = cleaned.lower()
        if key not in seen:
            seen.add(key)
            normalized.append(cleaned)
    return normalized


def _sync_farm_crops(session: Session, farm_id: int, crop_names: list[str]) -> None:
    """
    Synchronize normalized `crops` rows for a farm inside the caller's transaction:
    - Existing crops whose case-insensitive name remains are preserved in place
      (retaining crop_id, scientific_name, variety, planting_date, season, status, etc.).
    - Removed crops are deleted.
    - New crops are inserted with default status='growing'.
    """
    desired_names = _normalize_crop_names(crop_names)
    desired_by_key = {name.lower(): name for name in desired_names}

    existing_rows = (
        session.query(CropRecord)
        .filter(CropRecord.farm_id == farm_id)
        .order_by(CropRecord.crop_id.asc())
        .all()
    )
    existing_by_key: dict[str, CropRecord] = {}
    for row in existing_rows:
        key = (row.crop_name or "").strip().lower()
        if key not in desired_by_key or key in existing_by_key:
            session.delete(row)
        else:
            existing_by_key[key] = row
            if row.crop_name != desired_by_key[key]:
                row.crop_name = desired_by_key[key]

    for name in desired_names:
        if name.lower() not in existing_by_key:
            session.add(
                CropRecord(
                    farm_id=farm_id,
                    crop_name=name,
                    status="growing",
                )
            )


@contextmanager
def _mysql_farm_session_scope(db: Optional[Session] = None) -> Iterator[Session]:
    owns_session = db is None
    try:
        session = db if db is not None else SessionLocal()
    except MySQLDatabaseError as exc:
        logger.warning("MySQL farm session creation failed (%s).", exc.error_code)
        raise FarmerDataError(
            "database_unavailable",
            "Farm database is temporarily unavailable.",
            status_code=503,
        ) from None
    except SQLAlchemyError as exc:
        logger.warning("SQLAlchemy farm session error (%s).", type(exc).__name__)
        raise FarmerDataError(
            "database_unavailable",
            "Farm database is temporarily unavailable.",
            status_code=503,
        ) from None

    try:
        yield session
    except FarmerDataError:
        session.rollback()
        raise
    except (IntegrityError, DataError) as exc:
        session.rollback()
        logger.warning("MySQL farm data constraint error (%s).", type(exc).__name__)
        raise FarmerDataError(
            "farm_data_invalid",
            "Farm details could not be saved due to invalid or conflicting values.",
            status_code=422,
        ) from None
    except MySQLDatabaseError as exc:
        session.rollback()
        logger.warning("MySQL farm operation failed (%s).", exc.error_code)
        raise FarmerDataError(
            "database_unavailable",
            "Farm database is temporarily unavailable.",
            status_code=503,
        ) from None
    except SQLAlchemyError as exc:
        session.rollback()
        logger.warning("SQLAlchemy farm query failed (%s).", type(exc).__name__)
        raise FarmerDataError(
            "database_unavailable",
            "Farm database is temporarily unavailable.",
            status_code=503,
        ) from None
    finally:
        if owns_session:
            session.close()


def _safe_id_part(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]", "", value)


def _save_user_image_bytes(
    *,
    user_id: str,
    record_id: str,
    image_bytes: Optional[bytes] = None,
    image_data_base64: Optional[str] = None,
) -> Optional[str]:
    raw_bytes = image_bytes
    if raw_bytes is None and image_data_base64:
        payload = image_data_base64.strip()
        if "," in payload and payload.startswith("data:"):
            payload = payload.split(",", 1)[1]
        try:
            raw_bytes = base64.b64decode(payload, validate=True)
        except Exception:
            raw_bytes = None

    if not raw_bytes:
        return None

    try:
        with Image.open(io.BytesIO(raw_bytes)) as opened:
            normalized = ImageOps.exif_transpose(opened).convert("RGB")
            normalized.thumbnail((960, 960), Image.Resampling.LANCZOS)
            safe_user = _safe_id_part(user_id)
            safe_rec = _safe_id_part(record_id)
            rel_path = Path(safe_user) / f"{safe_rec}.jpg"
            dest = (get_uploads_dir() / rel_path).resolve()
            uploads_root = get_uploads_dir().resolve()
            if not str(dest).startswith(str(uploads_root)):
                return None
            dest.parent.mkdir(parents=True, exist_ok=True)
            normalized.save(dest, format="JPEG", quality=85, optimize=True)
            return rel_path.as_posix()
    except Exception:
        return None


def _farm_record_to_response(
    farm: FarmRecord,
    created_at_epoch: Any = None,
    updated_at_epoch: Any = None,
) -> FarmResponse:
    created_at_iso = _epoch_to_utc_iso(created_at_epoch, farm.created_at)
    updated_at_iso = _epoch_to_utc_iso(
        updated_at_epoch if updated_at_epoch is not None else created_at_epoch,
        farm.updated_at or farm.created_at,
    )
    return FarmResponse(
        id=str(farm.farm_id),
        user_id=str(farm.user_id),
        name=farm.farm_name,
        location=farm.location or "",
        size_acres=float(farm.area) if farm.area is not None else 0.0,
        soil_type=farm.soil_type or "Loam",
        irrigation_type=farm.irrigation_type if farm.irrigation_type is not None else "Drip",
        crops=[crop.crop_name for crop in farm.crops_rel],
        notes=farm.notes or "",
        created_at=created_at_iso,
        updated_at=updated_at_iso,
    )


def _to_confidence_decimal(value: Any) -> Optional[Decimal]:
    if value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if num != num or num < -99.99999 or num > 99.99999:
        return None
    return Decimal(f"{round(num, 5):.5f}")


def _epoch_to_utc_iso(epoch: Any, fallback_dt: Optional[datetime]) -> str:
    if epoch is not None:
        try:
            return datetime.fromtimestamp(float(epoch), tz=timezone.utc).isoformat()
        except (TypeError, ValueError, OSError):
            pass
    return _timestamp_to_iso(fallback_dt)


def _safe_truncate(value: Any, max_len: int) -> Optional[str]:
    if value is None:
        return None
    cleaned = str(value).strip()
    if not cleaned:
        return None
    return cleaned[:max_len]


def _normalize_json_dict(value: Any) -> Optional[dict[str, Any]]:
    if not isinstance(value, dict):
        return None
    return json.loads(json.dumps(value))


def _unlink_upload_if_safe(image_rel_path: Optional[str]) -> None:
    if not image_rel_path:
        return
    uploads_root = get_uploads_dir().resolve()
    candidate = (uploads_root / image_rel_path).resolve()
    if str(candidate).startswith(str(uploads_root)) and candidate.is_file():
        try:
            candidate.unlink()
        except OSError:
            pass


def _derive_diagnosis_metadata(
    report: dict[str, Any],
    extracted: dict[str, Any],
) -> dict[str, Any]:
    plant_info = report.get("plant_identification") if isinstance(report.get("plant_identification"), dict) else {}
    disease_info = (
        report.get("predicted_disease")
        or report.get("disease_prediction")
        or {}
    )
    if not isinstance(disease_info, dict):
        disease_info = {}
    guidance = (
        report.get("agricultural_guidance")
        or report.get("guidance")
        or {}
    )
    if not isinstance(guidance, dict):
        guidance = {}

    raw_plant = plant_info.get("predicted_plant")
    scientific_name = None
    if isinstance(raw_plant, dict):
        scientific_name = _safe_truncate(raw_plant.get("scientific_name"), 200)

    model_info = report.get("model_info") if isinstance(report.get("model_info"), dict) else {}
    plant_model_info = plant_info.get("model_info") if isinstance(plant_info.get("model_info"), dict) else {}
    model_name = _safe_truncate(
        model_info.get("model_version")
        or model_info.get("architecture")
        or plant_model_info.get("model_name"),
        100,
    )

    severity = _safe_truncate(
        disease_info.get("severity") or report.get("severity"),
        50,
    )

    disease_status = str(extracted.get("disease_status") or "unknown")
    tier = extracted.get("crop_support_tier")
    is_ood = bool(report.get("is_out_of_distribution"))
    expert_required = (
        disease_status in {"uncertain_disease", "plant_identification_uncertain", "unsupported_crop"}
        or is_ood
        or tier == "experimental"
    )
    if disease_status == "model_not_ready":
        diagnosis_status = "failed"
    elif expert_required:
        diagnosis_status = "review_required"
    else:
        diagnosis_status = "completed"

    weather = report.get("weather")
    sections = (
        json.loads(extracted["structured_sections_json"])
        if extracted.get("structured_sections_json")
        else None
    )
    sources = json.loads(extracted["sources_json"]) if extracted.get("sources_json") else []
    treatment_recommendation: dict[str, Any] = {
        "language": extracted["language"],
        "summary": extracted["summary"],
        "weather": weather if isinstance(weather, dict) else None,
        "structured_sections": sections if isinstance(sections, dict) else None,
        "sources": sources if isinstance(sources, list) else [],
    }
    if guidance.get("nonchemical_priority_notice"):
        treatment_recommendation["nonchemical_priority_notice"] = str(
            guidance["nonchemical_priority_notice"]
        )

    return {
        "scientific_name": scientific_name,
        "plant_identification": _normalize_json_dict(plant_info) if plant_info else None,
        "disease_prediction": _normalize_json_dict(disease_info) if disease_info else None,
        "severity": severity,
        "treatment_recommendation": _normalize_json_dict(treatment_recommendation),
        "model_name": model_name,
        "expert_consultation_required": expert_required,
        "diagnosis_status": diagnosis_status,
        "report_json": _normalize_json_dict(report),
    }


def _resolve_stored_image_path(image_rel_path: Optional[str]) -> Optional[Path]:
    """Safely resolve a stored relative upload path inside uploads_root if the file exists."""
    cleaned = str(image_rel_path or "").strip()
    if not cleaned:
        return None
    uploads_root = get_uploads_dir().resolve()
    try:
        candidate = (uploads_root / cleaned).resolve()
        if not candidate.is_relative_to(uploads_root):
            return None
    except (OSError, ValueError):
        return None
    return candidate if candidate.is_file() else None


def _diagnosis_record_to_summary(
    record: DiagnosisRecord,
    created_at_epoch: Any = None,
) -> DiagnosisHistorySummaryItem:
    has_image = _resolve_stored_image_path(record.image_url) is not None
    lang = record.language if record.language in {"en", "hi", "te"} else "en"
    return DiagnosisHistorySummaryItem(
        id=str(record.diagnosis_id),
        user_id=str(record.user_id),
        farm_id=str(record.farm_id) if record.farm_id is not None else None,
        filename=record.filename or "crop_photo.jpg",
        has_image=has_image,
        image_url=f"/api/history/{record.diagnosis_id}/image" if has_image else None,
        plant_name=record.plant_name,
        crop_identification_source=record.crop_identification_source or "bioclip",
        bioclip_verified=True if record.bioclip_verified is None else bool(record.bioclip_verified),
        plant_status=record.plant_status or "unknown",
        plant_confidence=(
            float(record.plant_confidence) if record.plant_confidence is not None else None
        ),
        disease_name=record.disease_name,
        disease_status=record.disease_status,
        disease_confidence=(
            float(record.disease_confidence) if record.disease_confidence is not None else None
        ),
        is_healthy=None if record.is_healthy is None else bool(record.is_healthy),
        crop_support_tier=record.crop_support_tier,
        language=lang,  # type: ignore[arg-type]
        summary=record.summary or "",
        created_at=_epoch_to_utc_iso(created_at_epoch, record.created_at),
    )


def _diagnosis_record_to_detail(
    record: DiagnosisRecord,
    created_at_epoch: Any = None,
) -> DiagnosisHistoryDetailResponse:
    summary_item = _diagnosis_record_to_summary(record, created_at_epoch=created_at_epoch)
    rec = record.treatment_recommendation if isinstance(record.treatment_recommendation, dict) else {}
    report = record.report_json if isinstance(record.report_json, dict) else None
    guidance = (
        report.get("agricultural_guidance")
        if isinstance(report, dict) and isinstance(report.get("agricultural_guidance"), dict)
        else {}
    )

    weather = rec.get("weather")
    if weather is None and isinstance(report, dict) and isinstance(report.get("weather"), dict):
        weather = report.get("weather")

    sections = rec.get("structured_sections")
    if sections is None and isinstance(guidance.get("structured_sections"), dict):
        sections = guidance.get("structured_sections")

    sources = rec.get("sources")
    if not isinstance(sources, list):
        raw_sources = guidance.get("sources")
        sources = raw_sources if isinstance(raw_sources, list) else []

    return DiagnosisHistoryDetailResponse(
        **summary_item.model_dump(),
        weather=weather,
        structured_sections=sections,
        sources=sources,
        report=report,
    )


def _extract_history_fields(report: dict[str, Any]) -> dict[str, Any]:
    plant_info = report.get("plant_identification") or {}
    # Support both live DiseaseDetectResponse (predicted_disease / agricultural_guidance)
    # and compact dict shapes (disease_prediction / guidance).
    disease_info = report.get("predicted_disease") or report.get("disease_prediction") or {}
    guidance = report.get("agricultural_guidance") or report.get("guidance") or {}

    raw_plant = plant_info.get("predicted_plant")
    if isinstance(raw_plant, dict):
        predicted_plant_name = raw_plant.get("plant_name")
        predicted_plant_conf = raw_plant.get("confidence")
    else:
        predicted_plant_name = raw_plant
        predicted_plant_conf = plant_info.get("confidence_score")

    plant_name = report.get("identified_crop") or predicted_plant_name or None
    crop_source = str(
        report.get("crop_identification_source")
        or ("farmer_confirmed" if report.get("farmer_confirmed") else "bioclip")
    )
    bioclip_verified = bool(
        report.get("bioclip_verified")
        if "bioclip_verified" in report
        else (crop_source == "bioclip" and plant_info.get("ready_for_disease_detection"))
    )
    plant_status = str(plant_info.get("status") or report.get("status") or "unknown")
    plant_confidence = (
        predicted_plant_conf
        if predicted_plant_conf is not None
        else plant_info.get("confidence_score")
    )
    disease_name = disease_info.get("disease_name") or disease_info.get("predicted_disease")
    disease_status = str(report.get("status") or disease_info.get("status") or "unknown")
    disease_confidence = disease_info.get("confidence")
    is_healthy = disease_info.get("is_healthy")
    tier = report.get("crop_support_tier")
    language = guidance.get("language") or report.get("language") or "en"
    if language not in {"en", "hi", "te"}:
        language = "en"

    weather = report.get("weather")
    sections = (
        guidance.get("structured_sections")
        or guidance.get("sections")
        or report.get("structured_sections")
        or report.get("sections")
    )
    sources = guidance.get("sources") or []
    summary = str(
        guidance.get("summary")
        or (sections or {}).get("possible_disease")
        or report.get("message")
        or ""
    )

    return {
        "plant_name": plant_name,
        "crop_identification_source": crop_source,
        "bioclip_verified": 1 if bioclip_verified else 0,
        "plant_status": plant_status,
        "plant_confidence": float(plant_confidence) if plant_confidence is not None else None,
        "disease_name": disease_name,
        "disease_status": disease_status,
        "disease_confidence": float(disease_confidence) if disease_confidence is not None else None,
        "is_healthy": None if is_healthy is None else (1 if is_healthy else 0),
        "crop_support_tier": tier,
        "language": language,
        "weather_json": json.dumps(weather) if weather is not None else None,
        "structured_sections_json": json.dumps(sections) if sections is not None else None,
        "sources_json": json.dumps(sources),
        "summary": summary[:600],
        "report_json": json.dumps(report),
    }


class FarmerDataService:
    # Farms (MySQL `farms` + normalized `crops`)
    def list_farms(self, user_id: str, db: Optional[Session] = None) -> list[FarmResponse]:
        mysql_user_id = _parse_positive_int(user_id)
        if mysql_user_id is None:
            return []
        with _mysql_farm_session_scope(db) as session:
            rows = (
                session.query(
                    FarmRecord,
                    func.unix_timestamp(FarmRecord.created_at).label("created_at_epoch"),
                    func.unix_timestamp(FarmRecord.updated_at).label("updated_at_epoch"),
                )
                .options(selectinload(FarmRecord.crops_rel))
                .filter(FarmRecord.user_id == mysql_user_id)
                .order_by(FarmRecord.updated_at.desc(), FarmRecord.farm_id.desc())
                .all()
            )
            return [
                _farm_record_to_response(
                    row[0],
                    created_at_epoch=row[1],
                    updated_at_epoch=row[2],
                )
                for row in rows
            ]

    def create_farm(
        self,
        user_id: str,
        req: FarmCreateRequest,
        db: Optional[Session] = None,
    ) -> FarmResponse:
        mysql_user_id = _parse_positive_int(user_id)
        if mysql_user_id is None:
            raise FarmerDataError("user_not_found", "Account not found.", status_code=404)

        crop_names = _normalize_crop_names(req.crops)
        area_decimal = _to_area_decimal(req.size_acres)
        with _mysql_farm_session_scope(db) as session:
            farm = FarmRecord(
                user_id=mysql_user_id,
                farm_name=req.name.strip(),
                location=req.location.strip(),
                area=area_decimal,
                area_unit="acres",
                soil_type=req.soil_type.strip() or "Loam",
                irrigation_type=req.irrigation_type.strip() or "Drip",
                notes=req.notes.strip(),
            )
            session.add(farm)
            session.flush()
            if crop_names:
                _sync_farm_crops(session, farm.farm_id, crop_names)
                session.flush()
            farm_id = farm.farm_id
            session.commit()

            reloaded = (
                session.query(
                    FarmRecord,
                    func.unix_timestamp(FarmRecord.created_at).label("created_at_epoch"),
                    func.unix_timestamp(FarmRecord.updated_at).label("updated_at_epoch"),
                )
                .options(selectinload(FarmRecord.crops_rel))
                .filter(FarmRecord.farm_id == farm_id, FarmRecord.user_id == mysql_user_id)
                .first()
            )
            assert reloaded is not None
            return _farm_record_to_response(
                reloaded[0],
                created_at_epoch=reloaded[1],
                updated_at_epoch=reloaded[2],
            )

    def update_farm(
        self,
        user_id: str,
        farm_id: str,
        req: FarmUpdateRequest,
        db: Optional[Session] = None,
    ) -> Optional[FarmResponse]:
        mysql_user_id = _parse_positive_int(user_id)
        mysql_farm_id = _parse_positive_int(farm_id)
        if mysql_user_id is None or mysql_farm_id is None:
            return None

        with _mysql_farm_session_scope(db) as session:
            farm = (
                session.query(FarmRecord)
                .filter(FarmRecord.farm_id == mysql_farm_id, FarmRecord.user_id == mysql_user_id)
                .first()
            )
            if farm is None:
                return None

            if req.name is not None:
                farm.farm_name = req.name.strip()
            if req.location is not None:
                farm.location = req.location.strip()
            if req.size_acres is not None:
                farm.area = _to_area_decimal(req.size_acres)
                farm.area_unit = "acres"
            if req.soil_type is not None:
                farm.soil_type = req.soil_type.strip() or "Loam"
            if req.irrigation_type is not None:
                farm.irrigation_type = req.irrigation_type.strip() or "Drip"
            if req.notes is not None:
                farm.notes = req.notes.strip()
            if req.crops is not None:
                _sync_farm_crops(session, farm.farm_id, req.crops)

            # Force updated_at refresh even when only normalized child `crops` changed.
            farm.updated_at = func.current_timestamp()
            session.flush()
            session.commit()

            reloaded = (
                session.query(
                    FarmRecord,
                    func.unix_timestamp(FarmRecord.created_at).label("created_at_epoch"),
                    func.unix_timestamp(FarmRecord.updated_at).label("updated_at_epoch"),
                )
                .options(selectinload(FarmRecord.crops_rel))
                .filter(FarmRecord.farm_id == mysql_farm_id, FarmRecord.user_id == mysql_user_id)
                .first()
            )
            assert reloaded is not None
            return _farm_record_to_response(
                reloaded[0],
                created_at_epoch=reloaded[1],
                updated_at_epoch=reloaded[2],
            )

    def delete_farm(
        self,
        user_id: str,
        farm_id: str,
        db: Optional[Session] = None,
    ) -> bool:
        mysql_user_id = _parse_positive_int(user_id)
        mysql_farm_id = _parse_positive_int(farm_id)
        if mysql_user_id is None or mysql_farm_id is None:
            return False

        with _mysql_farm_session_scope(db) as session:
            farm = (
                session.query(FarmRecord)
                .filter(FarmRecord.farm_id == mysql_farm_id, FarmRecord.user_id == mysql_user_id)
                .first()
            )
            if farm is None:
                return False
            session.delete(farm)
            session.commit()
            return True

    # Diagnosis history (MySQL `diagnoses`; images remain on filesystem)
    def save_history_record(
        self,
        *,
        user_id: str,
        req: DiagnosisHistorySaveRequest,
        raw_image_bytes: Optional[bytes] = None,
        db: Optional[Session] = None,
    ) -> DiagnosisHistoryDetailResponse:
        mysql_user_id = _parse_positive_int(user_id)
        if mysql_user_id is None:
            raise FarmerDataError("user_not_found", "Account not found.", status_code=404)

        extracted = _extract_history_fields(req.report)
        meta = _derive_diagnosis_metadata(req.report, extracted)
        image_token = f"diag_{uuid.uuid4().hex[:16]}"
        image_rel_path = _save_user_image_bytes(
            user_id=str(mysql_user_id),
            record_id=image_token,
            image_bytes=raw_image_bytes,
            image_data_base64=req.image_data_base64,
        )

        try:
            with _mysql_farm_session_scope(db) as session:
                resolved_farm_id: Optional[int] = None
                if req.farm_id is not None and str(req.farm_id).strip():
                    parsed_farm_id = _parse_positive_int(req.farm_id)
                    if parsed_farm_id is None:
                        raise FarmerDataError(
                            "farm_not_found",
                            "Farm record was not found for this account.",
                            status_code=404,
                        )
                    owned_farm = (
                        session.query(FarmRecord.farm_id)
                        .filter(
                            FarmRecord.farm_id == parsed_farm_id,
                            FarmRecord.user_id == mysql_user_id,
                        )
                        .first()
                    )
                    if owned_farm is None:
                        raise FarmerDataError(
                            "farm_not_found",
                            "Farm record was not found for this account.",
                            status_code=404,
                        )
                    resolved_farm_id = int(owned_farm[0])

                resolved_crop_id: Optional[int] = None
                if resolved_farm_id is not None and extracted.get("plant_name"):
                    crop_name_lower = str(extracted["plant_name"]).strip().lower()
                    matched_crop = (
                        session.query(CropRecord.crop_id)
                        .filter(
                            CropRecord.farm_id == resolved_farm_id,
                            func.lower(CropRecord.crop_name) == crop_name_lower,
                        )
                        .order_by(CropRecord.crop_id.asc())
                        .first()
                    )
                    if matched_crop is not None:
                        resolved_crop_id = int(matched_crop[0])

                record = DiagnosisRecord(
                    user_id=mysql_user_id,
                    farm_id=resolved_farm_id,
                    crop_id=resolved_crop_id,
                    image_url=image_rel_path,
                    plant_name=_safe_truncate(extracted["plant_name"], 150),
                    scientific_name=meta["scientific_name"],
                    plant_confidence=_to_confidence_decimal(extracted["plant_confidence"]),
                    plant_identification=meta["plant_identification"],
                    disease_name=_safe_truncate(extracted["disease_name"], 200),
                    disease_confidence=_to_confidence_decimal(extracted["disease_confidence"]),
                    disease_prediction=meta["disease_prediction"],
                    severity=meta["severity"],
                    treatment_recommendation=meta["treatment_recommendation"],
                    model_name=meta["model_name"],
                    expert_consultation_required=meta["expert_consultation_required"],
                    diagnosis_status=meta["diagnosis_status"],
                    filename=(req.filename.strip()[:255] or "crop_photo.jpg"),
                    crop_identification_source=_safe_truncate(
                        extracted["crop_identification_source"], 100
                    )
                    or "bioclip",
                    bioclip_verified=bool(extracted["bioclip_verified"]),
                    plant_status=_safe_truncate(extracted["plant_status"], 50) or "unknown",
                    disease_status=_safe_truncate(extracted["disease_status"], 50) or "unknown",
                    is_healthy=(
                        None if extracted["is_healthy"] is None else bool(extracted["is_healthy"])
                    ),
                    crop_support_tier=_safe_truncate(extracted["crop_support_tier"], 50),
                    language=_safe_truncate(extracted["language"], 30) or "en",
                    summary=extracted["summary"],
                    report_json=meta["report_json"],
                )
                session.add(record)
                session.flush()
                diagnosis_id = record.diagnosis_id
                session.commit()

                row = (
                    session.query(
                        DiagnosisRecord,
                        func.unix_timestamp(DiagnosisRecord.created_at).label("created_at_epoch"),
                    )
                    .filter(
                        DiagnosisRecord.diagnosis_id == diagnosis_id,
                        DiagnosisRecord.user_id == mysql_user_id,
                    )
                    .first()
                )
                assert row is not None
                return _diagnosis_record_to_detail(row[0], created_at_epoch=row[1])
        except Exception:
            _unlink_upload_if_safe(image_rel_path)
            raise

    def list_history(
        self,
        user_id: str,
        limit: int = 30,
        db: Optional[Session] = None,
    ) -> list[DiagnosisHistorySummaryItem]:
        mysql_user_id = _parse_positive_int(user_id)
        if mysql_user_id is None:
            return []
        safe_limit = max(1, min(limit, 100))
        with _mysql_farm_session_scope(db) as session:
            rows = (
                session.query(
                    DiagnosisRecord,
                    func.unix_timestamp(DiagnosisRecord.created_at).label("created_at_epoch"),
                )
                .filter(DiagnosisRecord.user_id == mysql_user_id)
                .order_by(DiagnosisRecord.created_at.desc(), DiagnosisRecord.diagnosis_id.desc())
                .limit(safe_limit)
                .all()
            )
            return [
                _diagnosis_record_to_summary(row[0], created_at_epoch=row[1]) for row in rows
            ]

    def get_history_detail(
        self,
        user_id: str,
        record_id: str,
        db: Optional[Session] = None,
    ) -> Optional[DiagnosisHistoryDetailResponse]:
        mysql_user_id = _parse_positive_int(user_id)
        mysql_record_id = _parse_positive_int(record_id)
        if mysql_user_id is None or mysql_record_id is None:
            return None
        with _mysql_farm_session_scope(db) as session:
            row = (
                session.query(
                    DiagnosisRecord,
                    func.unix_timestamp(DiagnosisRecord.created_at).label("created_at_epoch"),
                )
                .filter(
                    DiagnosisRecord.diagnosis_id == mysql_record_id,
                    DiagnosisRecord.user_id == mysql_user_id,
                )
                .first()
            )
            if row is None:
                return None
            return _diagnosis_record_to_detail(row[0], created_at_epoch=row[1])

    def delete_history(
        self,
        user_id: str,
        record_id: str,
        db: Optional[Session] = None,
    ) -> bool:
        mysql_user_id = _parse_positive_int(user_id)
        mysql_record_id = _parse_positive_int(record_id)
        if mysql_user_id is None or mysql_record_id is None:
            return False

        image_rel_path: Optional[str] = None
        with _mysql_farm_session_scope(db) as session:
            record = (
                session.query(DiagnosisRecord)
                .filter(
                    DiagnosisRecord.diagnosis_id == mysql_record_id,
                    DiagnosisRecord.user_id == mysql_user_id,
                )
                .first()
            )
            if record is None:
                return False
            image_rel_path = record.image_url
            session.delete(record)
            session.commit()

        _unlink_upload_if_safe(image_rel_path)
        return True

    def get_history_image_path(
        self,
        user_id: str,
        record_id: str,
        db: Optional[Session] = None,
    ) -> Optional[Path]:
        mysql_user_id = _parse_positive_int(user_id)
        mysql_record_id = _parse_positive_int(record_id)
        if mysql_user_id is None or mysql_record_id is None:
            return None
        with _mysql_farm_session_scope(db) as session:
            row = (
                session.query(DiagnosisRecord.image_url)
                .filter(
                    DiagnosisRecord.diagnosis_id == mysql_record_id,
                    DiagnosisRecord.user_id == mysql_user_id,
                )
                .first()
            )
        if row is None or not row[0]:
            return None
        return _resolve_stored_image_path(str(row[0]))


farmer_data_service = FarmerDataService()
