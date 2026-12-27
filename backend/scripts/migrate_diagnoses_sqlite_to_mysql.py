"""
Idempotent, non-destructive migration script with --dry-run support to copy eligible
SQLite `diagnosis_history` records into MySQL `krishimitra.diagnoses`.

Safety guarantees:
- Opens SQLite strictly in read-only mode (`mode=ro`) — never modifies or deletes SQLite rows.
- Never moves, modifies, or deletes image files on disk.
- Never executes DDL against MySQL.
- Skips legacy SQLite-only users whose IDs are not valid integers present in MySQL `users`.
- Validates farm and crop ownership in MySQL (falls back to NULL if unlinked/missing).
- Converts SQLite UTC ISO timestamps via `FROM_UNIXTIME` to preserve the true UTC instant.
- Avoids duplicates by checking `(user_id, filename, created_at_epoch, plant_name)`.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import sys
from typing import Any, Optional

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from sqlalchemy import func
from sqlalchemy.orm import Session

from app.db.database import get_database_path
from app.db.models import CropRecord, DiagnosisRecord, FarmRecord, UserRecord
from app.db.mysql import SessionLocal
from app.services.farmer_data_service import (
    _derive_diagnosis_metadata,
    _extract_history_fields,
    _parse_positive_int,
    _safe_truncate,
    _to_confidence_decimal,
)


def _parse_iso_to_utc_epoch(raw: Any) -> Optional[int]:
    if not raw:
        return None
    text = str(raw).strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.astimezone(timezone.utc).timestamp())


def _safe_json_obj(raw: Any) -> Optional[dict[str, Any]]:
    if not raw:
        return None
    try:
        parsed = json.loads(str(raw))
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def _safe_json_list(raw: Any) -> list[Any]:
    if not raw:
        return []
    try:
        parsed = json.loads(str(raw))
        return parsed if isinstance(parsed, list) else []
    except Exception:
        return []


def migrate_eligible_sqlite_diagnoses(
    *,
    sqlite_path: Optional[Path] = None,
    db: Optional[Session] = None,
    only_user_ids: Optional[set[int]] = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    target_sqlite = (sqlite_path or get_database_path()).resolve()
    if not target_sqlite.exists():
        raise FileNotFoundError(f"SQLite database not found: {target_sqlite}")

    # Open strictly read-only so SQLite data can never be modified or deleted.
    conn = sqlite3.connect(f"file:{target_sqlite.as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        sqlite_rows = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM diagnosis_history ORDER BY created_at ASC, id ASC"
            ).fetchall()
        ]
    finally:
        conn.close()

    owns_session = db is None
    session = db if db is not None else SessionLocal()

    summary: dict[str, Any] = {
        "dry_run": dry_run,
        "sqlite_path": str(target_sqlite),
        "sqlite_diagnoses_scanned": len(sqlite_rows),
        "would_migrate" if dry_run else "migrated": [],
        "skipped_existing": [],
        "skipped_legacy_user": [],
        "skipped_filtered_user": [],
    }
    target_list_key = "would_migrate" if dry_run else "migrated"

    try:
        existing_mysql_user_ids = {
            int(row[0]) for row in session.query(UserRecord.user_id).all()
        }

        for row in sqlite_rows:
            sqlite_diag_id = str(row.get("id") or "")
            raw_user_id = row.get("user_id")
            mysql_user_id = _parse_positive_int(raw_user_id)

            if mysql_user_id is None or mysql_user_id not in existing_mysql_user_ids:
                summary["skipped_legacy_user"].append(
                    {"sqlite_diagnosis_id": sqlite_diag_id, "user_id": str(raw_user_id)}
                )
                continue

            if only_user_ids is not None and mysql_user_id not in only_user_ids:
                summary["skipped_filtered_user"].append(
                    {"sqlite_diagnosis_id": sqlite_diag_id, "user_id": mysql_user_id}
                )
                continue

            filename = (str(row.get("filename") or "").strip()[:255] or "crop_photo.jpg")
            plant_name = _safe_truncate(row.get("plant_name"), 150)
            created_epoch = _parse_iso_to_utc_epoch(row.get("created_at"))
            image_rel_path = str(row.get("image_rel_path") or "").strip() or None

            # Idempotency check using user_id + filename + plant_name + UTC timestamp (when present)
            dup_query = session.query(DiagnosisRecord.diagnosis_id).filter(
                DiagnosisRecord.user_id == mysql_user_id,
                DiagnosisRecord.filename == filename,
                DiagnosisRecord.plant_name == plant_name,
            )
            if created_epoch is not None:
                dup_query = dup_query.filter(
                    func.unix_timestamp(DiagnosisRecord.created_at) == created_epoch
                )
            elif image_rel_path is not None:
                dup_query = dup_query.filter(DiagnosisRecord.image_url == image_rel_path)

            existing = dup_query.first()
            if existing is not None:
                summary["skipped_existing"].append(
                    {
                        "sqlite_diagnosis_id": sqlite_diag_id,
                        "mysql_diagnosis_id": int(existing[0]),
                        "user_id": mysql_user_id,
                        "filename": filename,
                    }
                )
                continue

            # Validate optional farm_id ownership in MySQL (else NULL)
            resolved_farm_id: Optional[int] = None
            raw_farm_id = row.get("farm_id")
            parsed_farm_id = _parse_positive_int(raw_farm_id)
            if parsed_farm_id is not None:
                farm_row = (
                    session.query(FarmRecord.farm_id)
                    .filter(
                        FarmRecord.farm_id == parsed_farm_id,
                        FarmRecord.user_id == mysql_user_id,
                    )
                    .first()
                )
                if farm_row is not None:
                    resolved_farm_id = int(farm_row[0])

            # Validate optional crop_id link on the validated farm (else NULL)
            resolved_crop_id: Optional[int] = None
            if resolved_farm_id is not None and plant_name:
                crop_row = (
                    session.query(CropRecord.crop_id)
                    .filter(
                        CropRecord.farm_id == resolved_farm_id,
                        func.lower(CropRecord.crop_name) == plant_name.lower(),
                    )
                    .order_by(CropRecord.crop_id.asc())
                    .first()
                )
                if crop_row is not None:
                    resolved_crop_id = int(crop_row[0])

            report = _safe_json_obj(row.get("report_json")) or {}
            extracted = _extract_history_fields(report) if report else {
                "plant_name": plant_name,
                "crop_identification_source": str(row.get("crop_identification_source") or "bioclip"),
                "bioclip_verified": int(bool(row.get("bioclip_verified", 1))),
                "plant_status": str(row.get("plant_status") or "unknown"),
                "plant_confidence": row.get("plant_confidence"),
                "disease_name": row.get("disease_name"),
                "disease_status": row.get("disease_status") or "unknown",
                "disease_confidence": row.get("disease_confidence"),
                "is_healthy": row.get("is_healthy"),
                "crop_support_tier": row.get("crop_support_tier"),
                "language": str(row.get("language") or "en"),
                "structured_sections_json": row.get("structured_sections_json"),
                "sources_json": row.get("sources_json") or "[]",
                "summary": str(row.get("summary") or "")[:600],
            }
            meta = _derive_diagnosis_metadata(report, extracted)

            # Ensure SQLite row values take precedence for direct columns when present
            treatment = meta["treatment_recommendation"] or {}
            if not treatment.get("weather"):
                treatment["weather"] = _safe_json_obj(row.get("weather_json"))
            if not treatment.get("structured_sections"):
                treatment["structured_sections"] = _safe_json_obj(row.get("structured_sections_json"))
            if not treatment.get("sources"):
                treatment["sources"] = _safe_json_list(row.get("sources_json"))

            if dry_run:
                summary[target_list_key].append(
                    {
                        "sqlite_diagnosis_id": sqlite_diag_id,
                        "user_id": mysql_user_id,
                        "farm_id": resolved_farm_id,
                        "crop_id": resolved_crop_id,
                        "filename": filename,
                        "plant_name": plant_name,
                        "image_url": image_rel_path,
                    }
                )
                continue

            new_record = DiagnosisRecord(
                user_id=mysql_user_id,
                farm_id=resolved_farm_id,
                crop_id=resolved_crop_id,
                image_url=image_rel_path,
                plant_name=plant_name,
                scientific_name=meta["scientific_name"],
                plant_confidence=_to_confidence_decimal(row.get("plant_confidence")),
                plant_identification=meta["plant_identification"],
                disease_name=_safe_truncate(row.get("disease_name"), 200),
                disease_confidence=_to_confidence_decimal(row.get("disease_confidence")),
                disease_prediction=meta["disease_prediction"],
                severity=meta["severity"],
                treatment_recommendation=treatment,
                model_name=meta["model_name"],
                expert_consultation_required=meta["expert_consultation_required"],
                diagnosis_status=meta["diagnosis_status"],
                created_at=(
                    func.from_unixtime(created_epoch) if created_epoch is not None else None
                ),
                filename=filename,
                crop_identification_source=_safe_truncate(
                    row.get("crop_identification_source"), 100
                )
                or "bioclip",
                bioclip_verified=bool(row.get("bioclip_verified", 1)),
                plant_status=_safe_truncate(row.get("plant_status"), 50) or "unknown",
                disease_status=_safe_truncate(row.get("disease_status"), 50) or "unknown",
                is_healthy=None if row.get("is_healthy") is None else bool(row.get("is_healthy")),
                crop_support_tier=_safe_truncate(row.get("crop_support_tier"), 50),
                language=_safe_truncate(row.get("language"), 30) or "en",
                summary=str(row.get("summary") or "")[:600],
                report_json=report or None,
            )
            session.add(new_record)
            session.flush()
            summary[target_list_key].append(
                {
                    "sqlite_diagnosis_id": sqlite_diag_id,
                    "mysql_diagnosis_id": int(new_record.diagnosis_id),
                    "user_id": mysql_user_id,
                    "farm_id": resolved_farm_id,
                    "crop_id": resolved_crop_id,
                    "filename": filename,
                    "plant_name": plant_name,
                    "image_url": image_rel_path,
                }
            )

        if dry_run:
            session.rollback()
        else:
            session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        if owns_session:
            session.close()

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Idempotently migrate eligible SQLite diagnosis_history records to MySQL "
            "without modifying SQLite or moving image files."
        )
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview eligible/skipped records without writing to MySQL.",
    )
    parser.add_argument(
        "--user-id",
        type=int,
        action="append",
        dest="user_ids",
        help="Restrict migration to specific MySQL user_id value(s). Repeatable.",
    )
    args = parser.parse_args()
    only_ids = set(args.user_ids) if args.user_ids else None
    result = migrate_eligible_sqlite_diagnoses(
        only_user_ids=only_ids,
        dry_run=bool(args.dry_run),
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
