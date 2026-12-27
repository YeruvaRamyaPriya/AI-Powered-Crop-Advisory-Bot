"""
Idempotent, non-destructive migration script to copy eligible SQLite `farms` records
into MySQL `krishimitra.farms` (+ `crops`).

Safety guarantees:
- Opens SQLite strictly in read-only mode (`mode=ro`) — never modifies or deletes SQLite rows.
- Never executes DDL against MySQL.
- Skips legacy SQLite-only users whose IDs are not valid integers present in MySQL `users`.
- Skips farms that already exist in MySQL for the same `(user_id, farm_name, location)`.
"""

import argparse
from decimal import Decimal
import json
from pathlib import Path
import sqlite3
import sys
from typing import Any, Optional

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from sqlalchemy.orm import Session

from app.db.database import get_database_path
from app.db.models import CropRecord, FarmRecord, UserRecord
from app.db.mysql import SessionLocal


def _parse_positive_int(raw: Any) -> Optional[int]:
    cleaned = str(raw if raw is not None else "").strip()
    if not cleaned or not cleaned.isascii() or not cleaned.isdigit():
        return None
    val = int(cleaned)
    return val if val > 0 else None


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


def migrate_eligible_sqlite_farms(
    *,
    sqlite_path: Optional[Path] = None,
    db: Optional[Session] = None,
    only_user_ids: Optional[set[int]] = None,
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
            for r in conn.execute("SELECT * FROM farms ORDER BY created_at ASC, id ASC").fetchall()
        ]
    finally:
        conn.close()

    owns_session = db is None
    session = db if db is not None else SessionLocal()

    summary: dict[str, Any] = {
        "sqlite_path": str(target_sqlite),
        "sqlite_farms_scanned": len(sqlite_rows),
        "migrated": [],
        "skipped_existing": [],
        "skipped_legacy_user": [],
        "skipped_filtered_user": [],
    }

    try:
        existing_mysql_user_ids = {
            int(row[0]) for row in session.query(UserRecord.user_id).all()
        }

        for row in sqlite_rows:
            sqlite_farm_id = str(row.get("id") or "")
            raw_user_id = row.get("user_id")
            mysql_user_id = _parse_positive_int(raw_user_id)

            if mysql_user_id is None or mysql_user_id not in existing_mysql_user_ids:
                summary["skipped_legacy_user"].append(
                    {"sqlite_farm_id": sqlite_farm_id, "user_id": str(raw_user_id)}
                )
                continue

            if only_user_ids is not None and mysql_user_id not in only_user_ids:
                summary["skipped_filtered_user"].append(
                    {"sqlite_farm_id": sqlite_farm_id, "user_id": mysql_user_id}
                )
                continue

            farm_name = str(row.get("name") or "").strip()[:150] or "Primary Farm"
            location = str(row.get("location") or "").strip()[:255]
            size_acres = row.get("size_acres")
            area_decimal = Decimal(str(round(float(size_acres if size_acres is not None else 1.0), 2)))
            soil_type = str(row.get("soil_type") or "Loam").strip()[:100] or "Loam"
            irrigation_type = str(row.get("irrigation_type") or "Drip").strip()[:80] or "Drip"
            notes = str(row.get("notes") or "").strip()
            crops = _parse_crops_json(row.get("crops_json"))

            already_exists = (
                session.query(FarmRecord.farm_id)
                .filter(
                    FarmRecord.user_id == mysql_user_id,
                    FarmRecord.farm_name == farm_name,
                    FarmRecord.location == location,
                )
                .first()
            )
            if already_exists is not None:
                summary["skipped_existing"].append(
                    {
                        "sqlite_farm_id": sqlite_farm_id,
                        "mysql_farm_id": int(already_exists[0]),
                        "user_id": mysql_user_id,
                        "farm_name": farm_name,
                        "location": location,
                    }
                )
                continue

            new_farm = FarmRecord(
                user_id=mysql_user_id,
                farm_name=farm_name,
                location=location,
                area=area_decimal,
                area_unit="acres",
                soil_type=soil_type,
                irrigation_type=irrigation_type,
                notes=notes,
            )
            session.add(new_farm)
            session.flush()

            for crop_name in crops:
                session.add(
                    CropRecord(
                        farm_id=new_farm.farm_id,
                        crop_name=crop_name,
                        status="growing",
                    )
                )

            summary["migrated"].append(
                {
                    "sqlite_farm_id": sqlite_farm_id,
                    "mysql_farm_id": int(new_farm.farm_id),
                    "user_id": mysql_user_id,
                    "farm_name": farm_name,
                    "location": location,
                    "area": str(area_decimal),
                    "soil_type": soil_type,
                    "irrigation_type": irrigation_type,
                    "crops_count": len(crops),
                }
            )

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
        description="Idempotently migrate eligible SQLite farms to MySQL without modifying SQLite."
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
    result = migrate_eligible_sqlite_farms(only_user_ids=only_ids)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
