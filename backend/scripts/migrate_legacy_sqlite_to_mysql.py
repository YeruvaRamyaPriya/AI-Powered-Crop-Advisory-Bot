"""
Unified, idempotent, non-destructive migration script for eligible legacy SQLite data
(`users`, `farms`, `crops`, `diagnosis_history`) into existing MySQL `krishimitra`.

Safety guarantees:
- DRY-RUN BY DEFAULT: pass `--apply` explicitly to write to MySQL.
- Opens SQLite strictly read-only (`mode=ro`) — never modifies or deletes SQLite rows.
- Never moves, modifies, or deletes image files on disk.
- Never executes DDL or `Base.metadata.create_all()`.
- Never overwrites existing MySQL users, farms, crops, or diagnoses.
- Never force-migrates SQLite `revoked_tokens` or `password_reset_tokens`
  (no compatible MySQL tables exist; they remain in SQLite per architecture).
- Never logs or prints passwords, password hashes, or unmasked emails/phones.
- Runs in a single MySQL transaction with full rollback on error.
"""

import argparse
from datetime import datetime, timezone
from decimal import Decimal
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

from app.db.database import get_database_path, get_uploads_dir
from app.db.models import CropRecord, DiagnosisRecord, FarmRecord, UserRecord
from app.db.mysql import SessionLocal
from app.services.auth_service import lang_code_to_db
from app.services.farmer_data_service import (
    _derive_diagnosis_metadata,
    _extract_history_fields,
    _parse_positive_int,
    _safe_truncate,
    _to_confidence_decimal,
)


def _mask_email(raw: Any) -> Optional[str]:
    text = str(raw or "").strip()
    if not text or "@" not in text:
        return None
    local, dom = text.split("@", 1)
    return (local[:2] + "***@" + dom) if len(local) > 2 else ("***@" + dom)


def _mask_phone(raw: Any) -> Optional[str]:
    text = str(raw or "").strip()
    if not text:
        return None
    if len(text) <= 4:
        return "****"
    return "*" * (len(text) - 4) + text[-4:]


def _parse_iso_to_utc_datetime(raw: Any) -> Optional[datetime]:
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
    return dt.astimezone(timezone.utc)


def _parse_iso_to_utc_epoch(raw: Any) -> Optional[int]:
    dt = _parse_iso_to_utc_datetime(raw)
    return int(dt.timestamp()) if dt is not None else None


def _parse_crops_json(raw: Any) -> list[str]:
    if not raw:
        return []
    try:
        parsed = json.loads(str(raw))
    except Exception:
        return []
    if not isinstance(parsed, list):
        return []
    seen: set[str] = set()
    result: list[str] = []
    for item in parsed:
        name = str(item).strip()
        if not name or len(name) > 150:
            continue
        key = name.lower()
        if key not in seen:
            seen.add(key)
            result.append(name)
    return result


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


def migrate_legacy_sqlite_to_mysql(
    *,
    sqlite_path: Optional[Path] = None,
    uploads_dir: Optional[Path] = None,
    db: Optional[Session] = None,
    dry_run: bool = True,
) -> dict[str, Any]:
    target_sqlite = (sqlite_path or get_database_path()).resolve()
    target_uploads = (uploads_dir or get_uploads_dir()).resolve()
    if not target_sqlite.exists():
        raise FileNotFoundError(f"SQLite database not found: {target_sqlite}")

    sconn = sqlite3.connect(f"file:{target_sqlite.as_posix()}?mode=ro", uri=True)
    sconn.row_factory = sqlite3.Row
    try:
        sqlite_users = [
            dict(r) for r in sconn.execute("SELECT * FROM users ORDER BY created_at ASC, id ASC").fetchall()
        ]
        sqlite_farms = [
            dict(r) for r in sconn.execute("SELECT * FROM farms ORDER BY created_at ASC, id ASC").fetchall()
        ]
        sqlite_diags = [
            dict(r)
            for r in sconn.execute("SELECT * FROM diagnosis_history ORDER BY created_at ASC, id ASC").fetchall()
        ]
        revoked_count = sconn.execute("SELECT COUNT(*) FROM revoked_tokens").fetchone()[0]
        reset_count = sconn.execute("SELECT COUNT(*) FROM password_reset_tokens").fetchone()[0]
    finally:
        sconn.close()

    report: dict[str, Any] = {
        "dry_run": dry_run,
        "sqlite_path": str(target_sqlite),
        "scanned": {
            "users": len(sqlite_users),
            "farms": len(sqlite_farms),
            "diagnosis_history": len(sqlite_diags),
            "revoked_tokens": int(revoked_count),
            "password_reset_tokens": int(reset_count),
        },
        "users": {"migrated": [], "skipped_existing": [], "skipped_shadow": [], "failed": []},
        "farms": {"migrated": [], "skipped_existing": [], "skipped_orphan_user": [], "failed": []},
        "crops": {"migrated": [], "skipped_existing": []},
        "diagnoses": {
            "migrated": [],
            "skipped_existing": [],
            "skipped_orphan_user": [],
            "failed": [],
        },
        "incompatible_sqlite_only_tables": {
            "revoked_tokens": {
                "count": int(revoked_count),
                "action": "retained_in_sqlite",
                "reason": "No compatible revoked_tokens table exists in MySQL krishimitra.",
            },
            "password_reset_tokens": {
                "count": int(reset_count),
                "action": "retained_in_sqlite",
                "reason": "No compatible password_reset_tokens table exists in MySQL krishimitra.",
            },
        },
    }

    owns_session = db is None
    session = db if db is not None else SessionLocal()

    # In-memory ID maps (used for FK resolution during dry-run and apply).
    # For dry-run newly planned users/farms, negative synthetic keys represent planned inserts.
    user_id_map: dict[str, int] = {}
    farm_id_map: dict[str, int] = {}
    planned_crop_keys: dict[tuple[int, str], int] = {}
    next_synth_user_id = -1
    next_synth_farm_id = -1
    next_synth_crop_id = -1

    try:
        # Snapshot existing MySQL users (never overwrite them).
        existing_mysql_users = session.query(UserRecord).all()
        by_id = {int(u.user_id): int(u.user_id) for u in existing_mysql_users}
        by_email = {
            str(u.email).strip().lower(): int(u.user_id)
            for u in existing_mysql_users
            if u.email
        }
        by_phone = {
            str(u.phone).strip(): int(u.user_id)
            for u in existing_mysql_users
            if u.phone and str(u.phone).strip()
        }

        # --- 1. USERS ---
        for row in sqlite_users:
            sq_id = str(row.get("id") or "")
            pw_hash = str(row.get("password_hash") or "")
            email_norm = str(row.get("email") or "").strip().lower()
            phone_raw = str(row.get("phone_number") or "").strip()
            phone_norm = phone_raw if phone_raw and len(phone_raw) <= 20 else None
            parsed_sq_id = _parse_positive_int(sq_id)

            if pw_hash == "!mysql-managed!":
                matched_id = (
                    parsed_sq_id if (parsed_sq_id is not None and parsed_sq_id in by_id) else by_email.get(email_norm)
                )
                if matched_id is not None:
                    user_id_map[sq_id] = matched_id
                report["users"]["skipped_shadow"].append(
                    {
                        "sqlite_user_id": sq_id,
                        "mysql_user_id": matched_id,
                        "reason": "already_mysql_shadow_row",
                    }
                )
                continue

            # Check conflict by numeric ID, email, or phone (never overwrite existing MySQL user).
            conflict_id = (
                (parsed_sq_id if (parsed_sq_id is not None and parsed_sq_id in by_id) else None)
                or by_email.get(email_norm)
                or (by_phone.get(phone_norm) if phone_norm else None)
            )
            if conflict_id is not None:
                user_id_map[sq_id] = conflict_id
                report["users"]["skipped_existing"].append(
                    {
                        "sqlite_user_id": sq_id,
                        "mysql_user_id": conflict_id,
                        "email_masked": _mask_email(email_norm),
                        "reason": "matches_existing_mysql_user",
                    }
                )
                continue

            if not email_norm or not pw_hash.startswith("scrypt$"):
                report["users"]["failed"].append(
                    {
                        "sqlite_user_id": sq_id,
                        "email_masked": _mask_email(email_norm),
                        "reason": "missing_email_or_incompatible_password_hash",
                    }
                )
                continue

            if phone_raw and len(phone_raw) > 20:
                phone_norm = None

            full_name = str(row.get("full_name") or "Farmer").strip()[:150] or "Farmer"
            preferred_lang = lang_code_to_db(str(row.get("preferred_language") or "en"))
            created_utc = _parse_iso_to_utc_datetime(row.get("created_at"))
            updated_utc = _parse_iso_to_utc_datetime(row.get("updated_at")) or created_utc

            if dry_run:
                synth_id = next_synth_user_id
                next_synth_user_id -= 1
                user_id_map[sq_id] = synth_id
                by_email[email_norm] = synth_id
                if phone_norm:
                    by_phone[phone_norm] = synth_id
                report["users"]["migrated"].append(
                    {
                        "sqlite_user_id": sq_id,
                        "mysql_user_id": "planned_auto_increment",
                        "email_masked": _mask_email(email_norm),
                        "phone_masked": _mask_phone(phone_norm),
                        "preferred_language": preferred_lang,
                        "role": "farmer",
                        "id_preserved": False,
                    }
                )
                continue

            new_user = UserRecord(
                full_name=full_name,
                email=email_norm,
                phone=phone_norm,
                password_hash=pw_hash,
                preferred_language=preferred_lang,
                role="farmer",
                is_active=True,
                created_at=created_utc.replace(tzinfo=None) if created_utc else None,
                updated_at=updated_utc.replace(tzinfo=None) if updated_utc else None,
            )
            session.add(new_user)
            session.flush()
            assigned_uid = int(new_user.user_id)
            user_id_map[sq_id] = assigned_uid
            by_id[assigned_uid] = assigned_uid
            by_email[email_norm] = assigned_uid
            if phone_norm:
                by_phone[phone_norm] = assigned_uid
            report["users"]["migrated"].append(
                {
                    "sqlite_user_id": sq_id,
                    "mysql_user_id": assigned_uid,
                    "email_masked": _mask_email(email_norm),
                    "phone_masked": _mask_phone(phone_norm),
                    "preferred_language": preferred_lang,
                    "role": "farmer",
                    "id_preserved": parsed_sq_id == assigned_uid,
                }
            )

        # --- 2. FARMS & CROPS ---
        for row in sqlite_farms:
            sq_farm_id = str(row.get("id") or "")
            sq_user_id = str(row.get("user_id") or "")
            mysql_user_id = user_id_map.get(sq_user_id)
            if mysql_user_id is None:
                report["farms"]["skipped_orphan_user"].append(
                    {"sqlite_farm_id": sq_farm_id, "sqlite_user_id": sq_user_id}
                )
                continue

            farm_name = str(row.get("name") or "Primary Farm").strip()[:150] or "Primary Farm"
            location = str(row.get("location") or "").strip()[:255]
            size_acres = row.get("size_acres")
            area_decimal = Decimal(str(round(float(size_acres if size_acres is not None else 1.0), 2)))
            soil_type = str(row.get("soil_type") or "Loam").strip()[:100] or "Loam"
            irrigation_type = str(row.get("irrigation_type") or "Drip").strip()[:80] or "Drip"
            notes = str(row.get("notes") or "").strip()
            crops = _parse_crops_json(row.get("crops_json"))
            created_epoch = _parse_iso_to_utc_epoch(row.get("created_at"))

            existing_farm_id: Optional[int] = None
            if mysql_user_id > 0:
                existing_farm = (
                    session.query(FarmRecord.farm_id)
                    .filter(
                        FarmRecord.user_id == mysql_user_id,
                        FarmRecord.farm_name == farm_name,
                        FarmRecord.location == location,
                    )
                    .first()
                )
                if existing_farm is not None:
                    existing_farm_id = int(existing_farm[0])

            if existing_farm_id is not None:
                farm_id_map[sq_farm_id] = existing_farm_id
                report["farms"]["skipped_existing"].append(
                    {
                        "sqlite_farm_id": sq_farm_id,
                        "mysql_farm_id": existing_farm_id,
                        "mysql_user_id": mysql_user_id,
                        "farm_name": farm_name,
                        "location": location,
                    }
                )
                target_farm_id = existing_farm_id
            elif dry_run:
                synth_fid = next_synth_farm_id
                next_synth_farm_id -= 1
                farm_id_map[sq_farm_id] = synth_fid
                target_farm_id = synth_fid
                report["farms"]["migrated"].append(
                    {
                        "sqlite_farm_id": sq_farm_id,
                        "mysql_farm_id": "planned_auto_increment",
                        "sqlite_user_id": sq_user_id,
                        "mysql_user_id": mysql_user_id if mysql_user_id > 0 else "planned_user",
                        "farm_name": farm_name,
                        "location": location,
                        "area": str(area_decimal),
                        "crops_count": len(crops),
                    }
                )
            else:
                new_farm = FarmRecord(
                    user_id=mysql_user_id,
                    farm_name=farm_name,
                    location=location,
                    area=area_decimal,
                    area_unit="acres",
                    soil_type=soil_type,
                    irrigation_type=irrigation_type,
                    notes=notes,
                    created_at=(
                        func.from_unixtime(created_epoch) if created_epoch is not None else None
                    ),
                )
                session.add(new_farm)
                session.flush()
                target_farm_id = int(new_farm.farm_id)
                farm_id_map[sq_farm_id] = target_farm_id
                report["farms"]["migrated"].append(
                    {
                        "sqlite_farm_id": sq_farm_id,
                        "mysql_farm_id": target_farm_id,
                        "sqlite_user_id": sq_user_id,
                        "mysql_user_id": mysql_user_id,
                        "farm_name": farm_name,
                        "location": location,
                        "area": str(area_decimal),
                        "crops_count": len(crops),
                    }
                )

            # Sync crops for this farm
            for crop_name in crops:
                key = (target_farm_id, crop_name.lower())
                if target_farm_id > 0:
                    existing_crop = (
                        session.query(CropRecord.crop_id)
                        .filter(
                            CropRecord.farm_id == target_farm_id,
                            func.lower(CropRecord.crop_name) == crop_name.lower(),
                        )
                        .first()
                    )
                    if existing_crop is not None:
                        planned_crop_keys[key] = int(existing_crop[0])
                        report["crops"]["skipped_existing"].append(
                            {
                                "mysql_farm_id": target_farm_id,
                                "mysql_crop_id": int(existing_crop[0]),
                                "crop_name": crop_name,
                            }
                        )
                        continue
                if dry_run:
                    synth_cid = next_synth_crop_id
                    next_synth_crop_id -= 1
                    planned_crop_keys[key] = synth_cid
                    report["crops"]["migrated"].append(
                        {
                            "mysql_farm_id": target_farm_id if target_farm_id > 0 else "planned_farm",
                            "crop_name": crop_name,
                        }
                    )
                else:
                    new_crop = CropRecord(
                        farm_id=target_farm_id,
                        crop_name=crop_name,
                        status="growing",
                    )
                    session.add(new_crop)
                    session.flush()
                    planned_crop_keys[key] = int(new_crop.crop_id)
                    report["crops"]["migrated"].append(
                        {
                            "mysql_farm_id": target_farm_id,
                            "mysql_crop_id": int(new_crop.crop_id),
                            "crop_name": crop_name,
                        }
                    )

        # --- 3. DIAGNOSES ---
        for row in sqlite_diags:
            sq_diag_id = str(row.get("id") or "")
            sq_user_id = str(row.get("user_id") or "")
            sq_farm_id = str(row.get("farm_id") or "").strip() or None
            mysql_user_id = user_id_map.get(sq_user_id)
            if mysql_user_id is None:
                report["diagnoses"]["skipped_orphan_user"].append(
                    {"sqlite_diagnosis_id": sq_diag_id, "sqlite_user_id": sq_user_id}
                )
                continue

            filename = (str(row.get("filename") or "").strip()[:255] or "crop_photo.jpg")
            plant_name = _safe_truncate(row.get("plant_name"), 150)
            created_epoch = _parse_iso_to_utc_epoch(row.get("created_at"))
            image_rel_path = str(row.get("image_rel_path") or "").strip() or None
            image_exists = (
                (target_uploads / image_rel_path).resolve().is_file()
                if image_rel_path
                else False
            )

            # Duplicate check (only meaningful for already-existing positive MySQL user IDs)
            if mysql_user_id > 0:
                dup_q = session.query(DiagnosisRecord.diagnosis_id).filter(
                    DiagnosisRecord.user_id == mysql_user_id,
                    DiagnosisRecord.filename == filename,
                    DiagnosisRecord.plant_name == plant_name,
                )
                if created_epoch is not None:
                    dup_q = dup_q.filter(
                        func.unix_timestamp(DiagnosisRecord.created_at) == created_epoch
                    )
                elif image_rel_path is not None:
                    dup_q = dup_q.filter(DiagnosisRecord.image_url == image_rel_path)
                existing_diag = dup_q.first()
                if existing_diag is not None:
                    report["diagnoses"]["skipped_existing"].append(
                        {
                            "sqlite_diagnosis_id": sq_diag_id,
                            "mysql_diagnosis_id": int(existing_diag[0]),
                            "mysql_user_id": mysql_user_id,
                            "filename": filename,
                        }
                    )
                    continue

            resolved_farm_id = farm_id_map.get(sq_farm_id) if sq_farm_id else None
            resolved_crop_id: Optional[int] = None
            if resolved_farm_id is not None and plant_name:
                resolved_crop_id = planned_crop_keys.get((resolved_farm_id, plant_name.lower()))
                if resolved_crop_id is None and resolved_farm_id > 0:
                    crop_row = (
                        session.query(CropRecord.crop_id)
                        .filter(
                            CropRecord.farm_id == resolved_farm_id,
                            func.lower(CropRecord.crop_name) == plant_name.lower(),
                        )
                        .first()
                    )
                    if crop_row is not None:
                        resolved_crop_id = int(crop_row[0])

            parsed_report = _safe_json_obj(row.get("report_json")) or {}
            extracted = (
                _extract_history_fields(parsed_report)
                if parsed_report
                else {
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
            )
            meta = _derive_diagnosis_metadata(parsed_report, extracted)

            treatment = meta["treatment_recommendation"] or {}
            if not treatment.get("weather"):
                treatment["weather"] = _safe_json_obj(row.get("weather_json"))
            if not treatment.get("structured_sections"):
                treatment["structured_sections"] = _safe_json_obj(row.get("structured_sections_json"))
            if not treatment.get("sources"):
                treatment["sources"] = _safe_json_list(row.get("sources_json"))

            if dry_run:
                report["diagnoses"]["migrated"].append(
                    {
                        "sqlite_diagnosis_id": sq_diag_id,
                        "mysql_diagnosis_id": "planned_auto_increment",
                        "sqlite_user_id": sq_user_id,
                        "mysql_user_id": mysql_user_id if mysql_user_id > 0 else "planned_user",
                        "mysql_farm_id": (
                            resolved_farm_id
                            if (resolved_farm_id is None or resolved_farm_id > 0)
                            else "planned_farm"
                        ),
                        "mysql_crop_id": (
                            resolved_crop_id
                            if (resolved_crop_id is None or resolved_crop_id > 0)
                            else "planned_crop"
                        ),
                        "filename": filename,
                        "plant_name": plant_name,
                        "disease_name": row.get("disease_name"),
                        "image_rel_path": image_rel_path,
                        "image_file_exists": image_exists,
                        "report_json_bytes": len(row.get("report_json") or ""),
                    }
                )
                continue

            new_diag = DiagnosisRecord(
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
                report_json=parsed_report or None,
            )
            session.add(new_diag)
            session.flush()
            report["diagnoses"]["migrated"].append(
                {
                    "sqlite_diagnosis_id": sq_diag_id,
                    "mysql_diagnosis_id": int(new_diag.diagnosis_id),
                    "sqlite_user_id": sq_user_id,
                    "mysql_user_id": mysql_user_id,
                    "mysql_farm_id": resolved_farm_id,
                    "mysql_crop_id": resolved_crop_id,
                    "filename": filename,
                    "plant_name": plant_name,
                    "disease_name": row.get("disease_name"),
                    "image_rel_path": image_rel_path,
                    "image_file_exists": image_exists,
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

    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Unified dry-run-by-default migration for legacy SQLite users, farms, crops, "
            "and diagnoses into MySQL krishimitra (never modifies SQLite or images)."
        )
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Execute the migration (default is dry-run when omitted).",
    )
    args = parser.parse_args()
    result = migrate_legacy_sqlite_to_mysql(dry_run=not args.apply)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
