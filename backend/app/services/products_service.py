from contextlib import contextmanager
from datetime import datetime, timezone
import logging
from typing import Any, Iterator, Optional

from sqlalchemy import func, or_
from sqlalchemy.exc import DataError, IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session, selectinload

from app.db.models import (
    DiagnosisRecord,
    ProductRecommendationRecord,
    ProductRecord,
    UserRecord,
)
from app.db.mysql import MySQLDatabaseError, SessionLocal
from app.schemas.products_schema import (
    ProductCreateRequest,
    ProductRecommendationCreateRequest,
    ProductRecommendationResponse,
    ProductResponse,
)

logger = logging.getLogger(__name__)


class ProductsServiceError(Exception):
    """Secret-safe exception raised for product and recommendation persistence errors."""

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


def _clean_opt(value: Optional[str], max_len: Optional[int] = None) -> Optional[str]:
    if value is None:
        return None
    cleaned = value.strip()
    if not cleaned:
        return None
    return cleaned[:max_len] if max_len is not None else cleaned


@contextmanager
def _session_scope(db: Optional[Session] = None) -> Iterator[Session]:
    owns_session = db is None
    try:
        session = db if db is not None else SessionLocal()
    except (MySQLDatabaseError, SQLAlchemyError) as exc:
        logger.warning("MySQL products session error (%s).", type(exc).__name__)
        raise ProductsServiceError(
            "database_unavailable",
            "Products database is temporarily unavailable.",
            status_code=503,
        ) from None

    try:
        yield session
    except ProductsServiceError:
        session.rollback()
        raise
    except IntegrityError as exc:
        session.rollback()
        logger.warning("MySQL products integrity error (%s).", type(exc).__name__)
        raise ProductsServiceError(
            "conflict",
            "Record conflicts with an existing entry or reference.",
            status_code=409,
        ) from None
    except DataError as exc:
        session.rollback()
        logger.warning("MySQL products data error (%s).", type(exc).__name__)
        raise ProductsServiceError(
            "product_data_invalid",
            "Record could not be saved due to invalid values.",
            status_code=422,
        ) from None
    except (MySQLDatabaseError, SQLAlchemyError) as exc:
        session.rollback()
        logger.warning("MySQL products query error (%s).", type(exc).__name__)
        raise ProductsServiceError(
            "database_unavailable",
            "Products database is temporarily unavailable.",
            status_code=503,
        ) from None
    finally:
        if owns_session:
            session.close()


def _product_to_response(record: ProductRecord, created_epoch: Any = None) -> ProductResponse:
    return ProductResponse(
        id=str(record.product_id),
        product_name=record.product_name,
        brand=record.brand,
        product_category=record.product_category,
        active_ingredient=record.active_ingredient,
        target_crop=record.target_crop,
        target_disease=record.target_disease,
        description=record.description,
        usage_instructions=record.usage_instructions,
        safety_precautions=record.safety_precautions,
        image_url=record.image_url,
        manufacturer=record.manufacturer,
        source=record.source,
        is_verified=bool(record.is_verified),
        created_at=_epoch_to_utc_iso(created_epoch, record.created_at),
    )


def _rec_to_response(
    record: ProductRecommendationRecord,
    rec_epoch: Any = None,
    prod_epoch: Any = None,
) -> ProductRecommendationResponse:
    return ProductRecommendationResponse(
        id=str(record.recommendation_id),
        diagnosis_id=str(record.diagnosis_id),
        product_id=str(record.product_id),
        recommendation_reason=record.recommendation_reason,
        created_at=_epoch_to_utc_iso(rec_epoch, record.created_at),
        product=_product_to_response(record.product, created_epoch=prod_epoch),
    )


class ProductsService:
    # Products catalog
    def list_products(
        self,
        *,
        search: Optional[str] = None,
        category: Optional[str] = None,
        target_crop: Optional[str] = None,
        target_disease: Optional[str] = None,
        verified_only: bool = False,
        limit: int = 50,
        db: Optional[Session] = None,
    ) -> list[ProductResponse]:
        safe_limit = max(1, min(limit, 100))
        with _session_scope(db) as session:
            query = session.query(
                ProductRecord,
                func.unix_timestamp(ProductRecord.created_at),
            )
            if search and search.strip():
                pattern = f"%{search.strip()}%"
                query = query.filter(
                    or_(
                        ProductRecord.product_name.ilike(pattern),
                        ProductRecord.brand.ilike(pattern),
                        ProductRecord.active_ingredient.ilike(pattern),
                        ProductRecord.target_crop.ilike(pattern),
                        ProductRecord.target_disease.ilike(pattern),
                    )
                )
            if category and category.strip():
                query = query.filter(func.lower(ProductRecord.product_category) == category.strip().lower())
            if target_crop and target_crop.strip():
                query = query.filter(ProductRecord.target_crop.ilike(f"%{target_crop.strip()}%"))
            if target_disease and target_disease.strip():
                query = query.filter(ProductRecord.target_disease.ilike(f"%{target_disease.strip()}%"))
            if verified_only:
                query = query.filter(ProductRecord.is_verified == True)  # noqa: E712

            rows = (
                query.order_by(ProductRecord.is_verified.desc(), ProductRecord.product_id.desc())
                .limit(safe_limit)
                .all()
            )
            return [_product_to_response(row[0], created_epoch=row[1]) for row in rows]

    def get_verified_matching_products(
        self,
        *,
        crop: str,
        disease: Optional[str] = None,
        limit: int = 10,
        db: Optional[Session] = None,
    ) -> list[ProductResponse]:
        """
        Return strictly verified products (`is_verified = True`) matching the crop
        (and disease when provided). Never fabricates products or efficacy claims.
        """
        cleaned_crop = (crop or "").strip()
        if not cleaned_crop:
            return []
        cleaned_disease = (disease or "").strip()
        safe_limit = max(1, min(limit, 50))
        with _session_scope(db) as session:
            query = session.query(
                ProductRecord,
                func.unix_timestamp(ProductRecord.created_at),
            ).filter(
                ProductRecord.is_verified == True,  # noqa: E712
                ProductRecord.target_crop.ilike(f"%{cleaned_crop}%"),
            )
            if cleaned_disease:
                query = query.filter(
                    ProductRecord.target_disease.ilike(f"%{cleaned_disease}%")
                )
            rows = query.order_by(ProductRecord.product_id.desc()).limit(safe_limit).all()
            return [_product_to_response(row[0], created_epoch=row[1]) for row in rows]

    def get_product(
        self,
        product_id: str,
        db: Optional[Session] = None,
    ) -> Optional[ProductResponse]:
        mysql_product_id = _parse_positive_int(product_id)
        if mysql_product_id is None:
            return None
        with _session_scope(db) as session:
            row = (
                session.query(
                    ProductRecord,
                    func.unix_timestamp(ProductRecord.created_at),
                )
                .filter(ProductRecord.product_id == mysql_product_id)
                .first()
            )
            if row is None:
                return None
            return _product_to_response(row[0], created_epoch=row[1])

    def create_product(
        self,
        user_id: str,
        req: ProductCreateRequest,
        db: Optional[Session] = None,
    ) -> ProductResponse:
        mysql_user_id = _parse_positive_int(user_id)
        if mysql_user_id is None:
            raise ProductsServiceError("user_not_found", "Account not found.", status_code=404)

        with _session_scope(db) as session:
            user_role = (
                session.query(UserRecord.role)
                .filter(UserRecord.user_id == mysql_user_id)
                .scalar()
            )
            if user_role is None:
                raise ProductsServiceError("user_not_found", "Account not found.", status_code=404)
            # Only admin/expert accounts may mark catalog products as verified.
            allow_verified = bool(req.is_verified) and str(user_role) in {"admin", "expert"}

            product = ProductRecord(
                product_name=req.product_name.strip()[:200],
                brand=_clean_opt(req.brand, 150),
                product_category=_clean_opt(req.product_category, 100),
                active_ingredient=_clean_opt(req.active_ingredient, 200),
                target_crop=_clean_opt(req.target_crop, 150),
                target_disease=_clean_opt(req.target_disease, 200),
                description=_clean_opt(req.description),
                usage_instructions=_clean_opt(req.usage_instructions),
                safety_precautions=_clean_opt(req.safety_precautions),
                image_url=_clean_opt(req.image_url),
                manufacturer=_clean_opt(req.manufacturer, 200),
                source=_clean_opt(req.source, 255),
                is_verified=allow_verified,
            )
            session.add(product)
            session.flush()
            product_id = product.product_id
            session.commit()

            row = (
                session.query(
                    ProductRecord,
                    func.unix_timestamp(ProductRecord.created_at),
                )
                .filter(ProductRecord.product_id == product_id)
                .first()
            )
            assert row is not None
            return _product_to_response(row[0], created_epoch=row[1])

    # Product recommendations (scoped to diagnosis owner)
    def create_recommendation(
        self,
        user_id: str,
        req: ProductRecommendationCreateRequest,
        db: Optional[Session] = None,
    ) -> ProductRecommendationResponse:
        mysql_user_id = _parse_positive_int(user_id)
        mysql_diag_id = _parse_positive_int(req.diagnosis_id)
        mysql_prod_id = _parse_positive_int(req.product_id)
        if mysql_user_id is None:
            raise ProductsServiceError("user_not_found", "Account not found.", status_code=404)
        if mysql_diag_id is None:
            raise ProductsServiceError(
                "diagnosis_not_found",
                "Diagnosis record was not found for this account.",
                status_code=404,
            )
        if mysql_prod_id is None:
            raise ProductsServiceError(
                "product_not_found",
                "Product was not found.",
                status_code=404,
            )

        with _session_scope(db) as session:
            owned_diag = (
                session.query(DiagnosisRecord.diagnosis_id)
                .filter(
                    DiagnosisRecord.diagnosis_id == mysql_diag_id,
                    DiagnosisRecord.user_id == mysql_user_id,
                )
                .first()
            )
            if owned_diag is None:
                raise ProductsServiceError(
                    "diagnosis_not_found",
                    "Diagnosis record was not found for this account.",
                    status_code=404,
                )

            product_row = (
                session.query(ProductRecord.product_id, ProductRecord.is_verified)
                .filter(ProductRecord.product_id == mysql_prod_id)
                .first()
            )
            if product_row is None:
                raise ProductsServiceError(
                    "product_not_found",
                    "Product was not found.",
                    status_code=404,
                )
            if not bool(product_row[1]):
                raise ProductsServiceError(
                    "product_not_verified",
                    "Only verified products can be attached as diagnosis recommendations.",
                    status_code=422,
                )

            duplicate = (
                session.query(ProductRecommendationRecord.recommendation_id)
                .filter(
                    ProductRecommendationRecord.diagnosis_id == mysql_diag_id,
                    ProductRecommendationRecord.product_id == mysql_prod_id,
                )
                .first()
            )
            if duplicate is not None:
                raise ProductsServiceError(
                    "recommendation_already_exists",
                    "This product is already recommended for the diagnosis.",
                    status_code=409,
                )

            rec = ProductRecommendationRecord(
                diagnosis_id=mysql_diag_id,
                product_id=mysql_prod_id,
                recommendation_reason=_clean_opt(req.recommendation_reason),
            )
            session.add(rec)
            session.flush()
            rec_id = rec.recommendation_id
            session.commit()

            row = (
                session.query(
                    ProductRecommendationRecord,
                    func.unix_timestamp(ProductRecommendationRecord.created_at),
                    func.unix_timestamp(ProductRecord.created_at),
                )
                .join(ProductRecord, ProductRecommendationRecord.product_id == ProductRecord.product_id)
                .options(selectinload(ProductRecommendationRecord.product))
                .filter(ProductRecommendationRecord.recommendation_id == rec_id)
                .first()
            )
            assert row is not None
            return _rec_to_response(row[0], rec_epoch=row[1], prod_epoch=row[2])

    def list_recommendations(
        self,
        user_id: str,
        *,
        diagnosis_id: Optional[str] = None,
        limit: int = 50,
        db: Optional[Session] = None,
    ) -> list[ProductRecommendationResponse]:
        mysql_user_id = _parse_positive_int(user_id)
        if mysql_user_id is None:
            return []
        safe_limit = max(1, min(limit, 100))

        mysql_diag_id: Optional[int] = None
        if diagnosis_id is not None and str(diagnosis_id).strip():
            mysql_diag_id = _parse_positive_int(diagnosis_id)
            if mysql_diag_id is None:
                return []

        with _session_scope(db) as session:
            query = (
                session.query(
                    ProductRecommendationRecord,
                    func.unix_timestamp(ProductRecommendationRecord.created_at),
                    func.unix_timestamp(ProductRecord.created_at),
                )
                .join(
                    DiagnosisRecord,
                    ProductRecommendationRecord.diagnosis_id == DiagnosisRecord.diagnosis_id,
                )
                .join(
                    ProductRecord,
                    ProductRecommendationRecord.product_id == ProductRecord.product_id,
                )
                .options(selectinload(ProductRecommendationRecord.product))
                .filter(DiagnosisRecord.user_id == mysql_user_id)
            )
            if mysql_diag_id is not None:
                query = query.filter(ProductRecommendationRecord.diagnosis_id == mysql_diag_id)

            rows = (
                query.order_by(
                    ProductRecommendationRecord.created_at.desc(),
                    ProductRecommendationRecord.recommendation_id.desc(),
                )
                .limit(safe_limit)
                .all()
            )
            return [_rec_to_response(row[0], rec_epoch=row[1], prod_epoch=row[2]) for row in rows]

    def delete_recommendation(
        self,
        user_id: str,
        recommendation_id: str,
        db: Optional[Session] = None,
    ) -> bool:
        mysql_user_id = _parse_positive_int(user_id)
        mysql_rec_id = _parse_positive_int(recommendation_id)
        if mysql_user_id is None or mysql_rec_id is None:
            return False

        with _session_scope(db) as session:
            rec = (
                session.query(ProductRecommendationRecord)
                .join(
                    DiagnosisRecord,
                    ProductRecommendationRecord.diagnosis_id == DiagnosisRecord.diagnosis_id,
                )
                .filter(
                    ProductRecommendationRecord.recommendation_id == mysql_rec_id,
                    DiagnosisRecord.user_id == mysql_user_id,
                )
                .first()
            )
            if rec is None:
                return False
            session.delete(rec)
            session.commit()
            return True


products_service = ProductsService()
