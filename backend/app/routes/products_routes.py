from typing import Iterator, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.db.mysql import MySQLDatabaseError, get_db
from app.routes.auth_routes import get_current_user
from app.schemas.auth_schema import UserProfileResponse
from app.schemas.products_schema import (
    ProductCreateRequest,
    ProductListResponse,
    ProductRecommendationCreateRequest,
    ProductRecommendationListResponse,
    ProductRecommendationResponse,
    ProductResponse,
)
from app.services.products_service import ProductsServiceError, products_service

router = APIRouter(tags=["Products & Recommendations"])


def _products_http_error(exc: ProductsServiceError) -> HTTPException:
    return HTTPException(
        status_code=exc.status_code,
        detail={
            "success": False,
            "error": exc.code,
            "message": exc.message,
        },
    )


def _get_products_db() -> Iterator[Session]:
    try:
        yield from get_db()
    except MySQLDatabaseError:
        raise _products_http_error(
            ProductsServiceError(
                "database_unavailable",
                "Products database is temporarily unavailable.",
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            )
        ) from None


# Products catalog
@router.get("/api/products", response_model=ProductListResponse)
async def list_products(
    search: Optional[str] = Query(default=None, max_length=150),
    category: Optional[str] = Query(default=None, max_length=100),
    target_crop: Optional[str] = Query(default=None, max_length=150),
    target_disease: Optional[str] = Query(default=None, max_length=200),
    verified_only: bool = Query(default=False),
    limit: int = Query(default=50, ge=1, le=100),
    db: Session = Depends(_get_products_db),
) -> ProductListResponse:
    try:
        products = products_service.list_products(
            search=search,
            category=category,
            target_crop=target_crop,
            target_disease=target_disease,
            verified_only=verified_only,
            limit=limit,
            db=db,
        )
    except ProductsServiceError as exc:
        raise _products_http_error(exc) from None
    return ProductListResponse(success=True, total=len(products), products=products)


@router.get("/api/products/matching", response_model=ProductListResponse)
async def get_matching_verified_products(
    crop: str = Query(..., min_length=1, max_length=150),
    disease: Optional[str] = Query(default=None, max_length=200),
    limit: int = Query(default=10, ge=1, le=50),
    db: Session = Depends(_get_products_db),
) -> ProductListResponse:
    try:
        products = products_service.get_verified_matching_products(
            crop=crop,
            disease=disease,
            limit=limit,
            db=db,
        )
    except ProductsServiceError as exc:
        raise _products_http_error(exc) from None
    return ProductListResponse(success=True, total=len(products), products=products)


@router.get("/api/products/{product_id}", response_model=ProductResponse)
async def get_product(
    product_id: str,
    db: Session = Depends(_get_products_db),
) -> ProductResponse:
    try:
        product = products_service.get_product(product_id, db=db)
    except ProductsServiceError as exc:
        raise _products_http_error(exc) from None
    if product is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={
                "success": False,
                "error": "product_not_found",
                "message": "Product was not found.",
            },
        )
    return product


@router.post("/api/products", response_model=ProductResponse, status_code=status.HTTP_201_CREATED)
async def create_product(
    payload: ProductCreateRequest,
    current_user: UserProfileResponse = Depends(get_current_user),
    db: Session = Depends(_get_products_db),
) -> ProductResponse:
    try:
        return products_service.create_product(current_user.id, payload, db=db)
    except ProductsServiceError as exc:
        raise _products_http_error(exc) from None


# Product recommendations (user-owned via diagnosis ownership)
@router.get("/api/recommendations", response_model=ProductRecommendationListResponse)
async def list_recommendations(
    diagnosis_id: Optional[str] = Query(default=None, max_length=64),
    limit: int = Query(default=50, ge=1, le=100),
    current_user: UserProfileResponse = Depends(get_current_user),
    db: Session = Depends(_get_products_db),
) -> ProductRecommendationListResponse:
    try:
        recs = products_service.list_recommendations(
            current_user.id,
            diagnosis_id=diagnosis_id,
            limit=limit,
            db=db,
        )
    except ProductsServiceError as exc:
        raise _products_http_error(exc) from None
    return ProductRecommendationListResponse(
        success=True,
        total=len(recs),
        recommendations=recs,
    )


@router.post(
    "/api/recommendations",
    response_model=ProductRecommendationResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_recommendation(
    payload: ProductRecommendationCreateRequest,
    current_user: UserProfileResponse = Depends(get_current_user),
    db: Session = Depends(_get_products_db),
) -> ProductRecommendationResponse:
    try:
        return products_service.create_recommendation(current_user.id, payload, db=db)
    except ProductsServiceError as exc:
        raise _products_http_error(exc) from None


@router.delete("/api/recommendations/{recommendation_id}")
async def delete_recommendation(
    recommendation_id: str,
    current_user: UserProfileResponse = Depends(get_current_user),
    db: Session = Depends(_get_products_db),
) -> dict[str, bool]:
    try:
        deleted = products_service.delete_recommendation(
            current_user.id,
            recommendation_id,
            db=db,
        )
    except ProductsServiceError as exc:
        raise _products_http_error(exc) from None
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={
                "success": False,
                "error": "recommendation_not_found",
                "message": "Product recommendation was not found for this account.",
            },
        )
    return {"success": True}
