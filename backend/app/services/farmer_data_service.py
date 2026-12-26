import base64
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import re
from typing import Any, Optional
import uuid

from PIL import Image, ImageOps

from app.db.database import get_db_connection, get_uploads_dir
from app.schemas.auth_schema import (
    DiagnosisHistoryDetailResponse,
    DiagnosisHistorySaveRequest,
    DiagnosisHistorySummaryItem,
    FarmCreateRequest,
    FarmResponse,
    FarmUpdateRequest,
)


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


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


def _row_to_farm(row: Any) -> FarmResponse:
    try:
        crops = json.loads(row["crops_json"] or "[]")
        if not isinstance(crops, list):
            crops = []
    except Exception:
        crops = []
    return FarmResponse(
        id=row["id"],
        user_id=row["user_id"],
        name=row["name"],
        location=row["location"],
        size_acres=float(row["size_acres"]),
        soil_type=row["soil_type"],
        irrigation_type=row["irrigation_type"],
        crops=[str(c) for c in crops],
        notes=row["notes"] or "",
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def _row_to_history_summary(row: Any) -> DiagnosisHistorySummaryItem:
    has_image = bool(row["image_rel_path"])
    return DiagnosisHistorySummaryItem(
        id=row["id"],
        user_id=row["user_id"],
        farm_id=row["farm_id"],
        filename=row["filename"],
        has_image=has_image,
        image_url=f"/api/history/{row['id']}/image" if has_image else None,
        plant_name=row["plant_name"],
        crop_identification_source=row["crop_identification_source"] or "bioclip",
        bioclip_verified=bool(row["bioclip_verified"]),
        plant_status=row["plant_status"],
        plant_confidence=row["plant_confidence"],
        disease_name=row["disease_name"],
        disease_status=row["disease_status"],
        disease_confidence=row["disease_confidence"],
        is_healthy=None if row["is_healthy"] is None else bool(row["is_healthy"]),
        crop_support_tier=row["crop_support_tier"],
        language=row["language"] or "en",
        summary=row["summary"] or "",
        created_at=row["created_at"],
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
    # Farms
    def list_farms(self, user_id: str) -> list[FarmResponse]:
        with get_db_connection() as conn:
            rows = conn.execute(
                "SELECT * FROM farms WHERE user_id = ? ORDER BY updated_at DESC",
                (user_id,),
            ).fetchall()
        return [_row_to_farm(r) for r in rows]

    def create_farm(self, user_id: str, req: FarmCreateRequest) -> FarmResponse:
        now = _utc_iso()
        farm_id = f"farm_{uuid.uuid4().hex[:14]}"
        with get_db_connection() as conn:
            conn.execute(
                """
                INSERT INTO farms (
                    id, user_id, name, location, size_acres, soil_type,
                    irrigation_type, crops_json, notes, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    farm_id,
                    user_id,
                    req.name.strip(),
                    req.location.strip(),
                    float(req.size_acres),
                    req.soil_type.strip(),
                    req.irrigation_type.strip(),
                    json.dumps([c.strip() for c in req.crops if c.strip()]),
                    req.notes.strip(),
                    now,
                    now,
                ),
            )
            row = conn.execute(
                "SELECT * FROM farms WHERE id = ? AND user_id = ?",
                (farm_id, user_id),
            ).fetchone()
        return _row_to_farm(row)

    def update_farm(
        self,
        user_id: str,
        farm_id: str,
        req: FarmUpdateRequest,
    ) -> Optional[FarmResponse]:
        now = _utc_iso()
        with get_db_connection() as conn:
            existing = conn.execute(
                "SELECT * FROM farms WHERE id = ? AND user_id = ?",
                (farm_id, user_id),
            ).fetchone()
            if existing is None:
                return None

            crops = (
                json.dumps([c.strip() for c in req.crops if c.strip()])
                if req.crops is not None
                else existing["crops_json"]
            )
            conn.execute(
                """
                UPDATE farms
                SET name = ?, location = ?, size_acres = ?, soil_type = ?,
                    irrigation_type = ?, crops_json = ?, notes = ?, updated_at = ?
                WHERE id = ? AND user_id = ?
                """,
                (
                    req.name.strip() if req.name is not None else existing["name"],
                    req.location.strip() if req.location is not None else existing["location"],
                    float(req.size_acres) if req.size_acres is not None else float(existing["size_acres"]),
                    req.soil_type.strip() if req.soil_type is not None else existing["soil_type"],
                    req.irrigation_type.strip()
                    if req.irrigation_type is not None
                    else existing["irrigation_type"],
                    crops,
                    req.notes.strip() if req.notes is not None else existing["notes"],
                    now,
                    farm_id,
                    user_id,
                ),
            )
            row = conn.execute(
                "SELECT * FROM farms WHERE id = ? AND user_id = ?",
                (farm_id, user_id),
            ).fetchone()
        return _row_to_farm(row)

    def delete_farm(self, user_id: str, farm_id: str) -> bool:
        with get_db_connection() as conn:
            cur = conn.execute(
                "DELETE FROM farms WHERE id = ? AND user_id = ?",
                (farm_id, user_id),
            )
            return cur.rowcount > 0

    # Diagnosis history
    def save_history_record(
        self,
        *,
        user_id: str,
        req: DiagnosisHistorySaveRequest,
        raw_image_bytes: Optional[bytes] = None,
    ) -> DiagnosisHistoryDetailResponse:
        now = _utc_iso()
        record_id = f"diag_{uuid.uuid4().hex[:16]}"
        extracted = _extract_history_fields(req.report)
        image_rel_path = _save_user_image_bytes(
            user_id=user_id,
            record_id=record_id,
            image_bytes=raw_image_bytes,
            image_data_base64=req.image_data_base64,
        )

        with get_db_connection() as conn:
            conn.execute(
                """
                INSERT INTO diagnosis_history (
                    id, user_id, farm_id, filename, image_rel_path, plant_name,
                    crop_identification_source, bioclip_verified, plant_status,
                    plant_confidence, disease_name, disease_status, disease_confidence,
                    is_healthy, crop_support_tier, language, weather_json,
                    structured_sections_json, sources_json, summary, report_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record_id,
                    user_id,
                    req.farm_id,
                    req.filename[:255],
                    image_rel_path,
                    extracted["plant_name"],
                    extracted["crop_identification_source"],
                    extracted["bioclip_verified"],
                    extracted["plant_status"],
                    extracted["plant_confidence"],
                    extracted["disease_name"],
                    extracted["disease_status"],
                    extracted["disease_confidence"],
                    extracted["is_healthy"],
                    extracted["crop_support_tier"],
                    extracted["language"],
                    extracted["weather_json"],
                    extracted["structured_sections_json"],
                    extracted["sources_json"],
                    extracted["summary"],
                    extracted["report_json"],
                    now,
                ),
            )
            row = conn.execute(
                "SELECT * FROM diagnosis_history WHERE id = ? AND user_id = ?",
                (record_id, user_id),
            ).fetchone()
        return self._row_to_history_detail(row)

    def _row_to_history_detail(self, row: Any) -> DiagnosisHistoryDetailResponse:
        summary_item = _row_to_history_summary(row)
        weather = json.loads(row["weather_json"]) if row["weather_json"] else None
        sections = (
            json.loads(row["structured_sections_json"])
            if row["structured_sections_json"]
            else None
        )
        sources = json.loads(row["sources_json"]) if row["sources_json"] else []
        report = json.loads(row["report_json"]) if row["report_json"] else None
        return DiagnosisHistoryDetailResponse(
            **summary_item.model_dump(),
            weather=weather,
            structured_sections=sections,
            sources=sources,
            report=report,
        )

    def list_history(self, user_id: str, limit: int = 30) -> list[DiagnosisHistorySummaryItem]:
        safe_limit = max(1, min(limit, 100))
        with get_db_connection() as conn:
            rows = conn.execute(
                """
                SELECT * FROM diagnosis_history
                WHERE user_id = ?
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (user_id, safe_limit),
            ).fetchall()
        return [_row_to_history_summary(r) for r in rows]

    def get_history_detail(
        self,
        user_id: str,
        record_id: str,
    ) -> Optional[DiagnosisHistoryDetailResponse]:
        with get_db_connection() as conn:
            row = conn.execute(
                "SELECT * FROM diagnosis_history WHERE id = ? AND user_id = ?",
                (record_id, user_id),
            ).fetchone()
        if row is None:
            return None
        return self._row_to_history_detail(row)

    def delete_history(self, user_id: str, record_id: str) -> bool:
        with get_db_connection() as conn:
            row = conn.execute(
                "SELECT image_rel_path FROM diagnosis_history WHERE id = ? AND user_id = ?",
                (record_id, user_id),
            ).fetchone()
            if row is None:
                return False
            conn.execute(
                "DELETE FROM diagnosis_history WHERE id = ? AND user_id = ?",
                (record_id, user_id),
            )

        if row["image_rel_path"]:
            uploads_root = get_uploads_dir().resolve()
            candidate = (uploads_root / row["image_rel_path"]).resolve()
            if str(candidate).startswith(str(uploads_root)) and candidate.is_file():
                try:
                    candidate.unlink()
                except OSError:
                    pass
        return True

    def get_history_image_path(self, user_id: str, record_id: str) -> Optional[Path]:
        with get_db_connection() as conn:
            row = conn.execute(
                "SELECT image_rel_path FROM diagnosis_history WHERE id = ? AND user_id = ?",
                (record_id, user_id),
            ).fetchone()
        if row is None or not row["image_rel_path"]:
            return None
        uploads_root = get_uploads_dir().resolve()
        candidate = (uploads_root / row["image_rel_path"]).resolve()
        if not str(candidate).startswith(str(uploads_root)) or not candidate.is_file():
            return None
        return candidate


farmer_data_service = FarmerDataService()
