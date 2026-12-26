from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import FileResponse

from app.routes.auth_routes import get_current_user
from app.schemas.auth_schema import (
    DiagnosisHistoryDetailResponse,
    DiagnosisHistoryListResponse,
    DiagnosisHistorySaveRequest,
    FarmCreateRequest,
    FarmListResponse,
    FarmResponse,
    FarmUpdateRequest,
    UserProfileResponse,
)
from app.services.farmer_data_service import farmer_data_service

router = APIRouter(tags=["Farmer Workspace"])


@router.get("/api/farms", response_model=FarmListResponse)
async def list_farms(
    current_user: UserProfileResponse = Depends(get_current_user),
) -> FarmListResponse:
    farms = farmer_data_service.list_farms(current_user.id)
    return FarmListResponse(success=True, farms=farms)


@router.post("/api/farms", response_model=FarmResponse, status_code=status.HTTP_201_CREATED)
async def create_farm(
    request: FarmCreateRequest,
    current_user: UserProfileResponse = Depends(get_current_user),
) -> FarmResponse:
    return farmer_data_service.create_farm(current_user.id, request)


@router.put("/api/farms/{farm_id}", response_model=FarmResponse)
async def update_farm(
    farm_id: str,
    request: FarmUpdateRequest,
    current_user: UserProfileResponse = Depends(get_current_user),
) -> FarmResponse:
    updated = farmer_data_service.update_farm(current_user.id, farm_id, request)
    if updated is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={
                "success": False,
                "error": "farm_not_found",
                "message": "Farm record was not found for this account.",
            },
        )
    return updated


@router.delete("/api/farms/{farm_id}")
async def delete_farm(
    farm_id: str,
    current_user: UserProfileResponse = Depends(get_current_user),
) -> dict[str, bool]:
    deleted = farmer_data_service.delete_farm(current_user.id, farm_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={
                "success": False,
                "error": "farm_not_found",
                "message": "Farm record was not found for this account.",
            },
        )
    return {"success": True}


@router.get("/api/history", response_model=DiagnosisHistoryListResponse)
async def list_history(
    limit: int = Query(default=30, ge=1, le=100),
    current_user: UserProfileResponse = Depends(get_current_user),
) -> DiagnosisHistoryListResponse:
    items = farmer_data_service.list_history(current_user.id, limit=limit)
    return DiagnosisHistoryListResponse(success=True, total=len(items), items=items)


@router.post(
    "/api/history",
    response_model=DiagnosisHistoryDetailResponse,
    status_code=status.HTTP_201_CREATED,
)
async def save_history(
    request: DiagnosisHistorySaveRequest,
    current_user: UserProfileResponse = Depends(get_current_user),
) -> DiagnosisHistoryDetailResponse:
    return farmer_data_service.save_history_record(user_id=current_user.id, req=request)


@router.get("/api/history/{record_id}", response_model=DiagnosisHistoryDetailResponse)
async def get_history_item(
    record_id: str,
    current_user: UserProfileResponse = Depends(get_current_user),
) -> DiagnosisHistoryDetailResponse:
    item = farmer_data_service.get_history_detail(current_user.id, record_id)
    if item is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={
                "success": False,
                "error": "history_record_not_found",
                "message": "Diagnosis history record was not found for this account.",
            },
        )
    return item


@router.delete("/api/history/{record_id}")
async def delete_history_item(
    record_id: str,
    current_user: UserProfileResponse = Depends(get_current_user),
) -> dict[str, bool]:
    deleted = farmer_data_service.delete_history(current_user.id, record_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={
                "success": False,
                "error": "history_record_not_found",
                "message": "Diagnosis history record was not found for this account.",
            },
        )
    return {"success": True}


@router.get("/api/history/{record_id}/image")
async def get_history_image(
    record_id: str,
    current_user: UserProfileResponse = Depends(get_current_user),
) -> FileResponse:
    img_path = farmer_data_service.get_history_image_path(current_user.id, record_id)
    if img_path is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={
                "success": False,
                "error": "history_image_not_found",
                "message": "Saved photograph was not found for this diagnosis record.",
            },
        )
    return FileResponse(path=img_path, media_type="image/jpeg")
