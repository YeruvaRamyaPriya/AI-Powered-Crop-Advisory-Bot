from typing import Any, Iterator, Optional
from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from app.db.mysql import MySQLDatabaseError, get_db
from app.schemas.auth_schema import (
    AuthTokenResponse,
    ChangePasswordRequest,
    ForgotPasswordRequest,
    ForgotPasswordResponse,
    LoginRequest,
    LogoutResponse,
    ResetPasswordConfirmRequest,
    SignUpRequest,
    UpdateProfileRequest,
    UserProfileResponse,
)
from app.services.auth_service import AuthError, auth_service

router = APIRouter(prefix="/api/auth", tags=["Authentication"])

_bearer_required = HTTPBearer(auto_error=False)


def _auth_http_error(exc: AuthError) -> HTTPException:
    return HTTPException(
        status_code=exc.status_code,
        detail={
            "success": False,
            "error": exc.code,
            "message": exc.message,
        },
    )


def _get_auth_db() -> Iterator[Session]:
    try:
        yield from get_db()
    except MySQLDatabaseError as exc:
        raise _auth_http_error(
            AuthError(
                "database_unavailable",
                "Authentication database is temporarily unavailable.",
                status_code=exc.status_code,
            )
        ) from None


def get_current_user_with_payload(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer_required),
    db: Session = Depends(_get_auth_db),
) -> tuple[UserProfileResponse, dict[str, Any]]:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={
                "success": False,
                "error": "authentication_required",
                "message": "Please sign in to access your farmer account.",
            },
        )
    try:
        return auth_service.get_user_from_token(credentials.credentials, db=db)
    except AuthError as exc:
        raise _auth_http_error(exc) from exc


def get_current_user(
    auth_ctx: tuple[UserProfileResponse, dict[str, Any]] = Depends(get_current_user_with_payload),
) -> UserProfileResponse:
    return auth_ctx[0]


def get_optional_user(request: Request) -> Optional[UserProfileResponse]:
    auth_header = request.headers.get("Authorization", "")
    if not auth_header.lower().startswith("bearer "):
        return None
    token = auth_header.split(" ", 1)[1].strip()
    if not token:
        return None
    try:
        user, _ = auth_service.get_user_from_token(token)
        return user
    except AuthError:
        return None


@router.post("/signup", response_model=AuthTokenResponse, status_code=status.HTTP_201_CREATED)
async def signup(
    request: SignUpRequest,
    db: Session = Depends(_get_auth_db),
) -> AuthTokenResponse:
    try:
        return auth_service.signup(request, db=db)
    except AuthError as exc:
        raise _auth_http_error(exc) from exc


@router.post("/login", response_model=AuthTokenResponse)
async def login(
    request: LoginRequest,
    db: Session = Depends(_get_auth_db),
) -> AuthTokenResponse:
    try:
        return auth_service.login(request, db=db)
    except AuthError as exc:
        raise _auth_http_error(exc) from exc


@router.post("/logout", response_model=LogoutResponse)
async def logout(
    auth_ctx: tuple[UserProfileResponse, dict[str, Any]] = Depends(get_current_user_with_payload),
) -> LogoutResponse:
    _, payload = auth_ctx
    auth_service.logout(payload)
    return LogoutResponse(success=True, message="Signed out cleanly.")


@router.get("/me", response_model=UserProfileResponse)
async def get_me(current_user: UserProfileResponse = Depends(get_current_user)) -> UserProfileResponse:
    return current_user


@router.patch("/me", response_model=UserProfileResponse)
async def update_me(
    request: UpdateProfileRequest,
    current_user: UserProfileResponse = Depends(get_current_user),
    db: Session = Depends(_get_auth_db),
) -> UserProfileResponse:
    try:
        return auth_service.update_profile(current_user.id, request, db=db)
    except AuthError as exc:
        raise _auth_http_error(exc) from exc


@router.post("/change-password")
async def change_password(
    request: ChangePasswordRequest,
    current_user: UserProfileResponse = Depends(get_current_user),
    db: Session = Depends(_get_auth_db),
) -> dict[str, Any]:
    try:
        auth_service.change_password(current_user.id, request, db=db)
        return {"success": True, "message": "Password updated successfully."}
    except AuthError as exc:
        raise _auth_http_error(exc) from exc


@router.post("/forgot-password", response_model=ForgotPasswordResponse)
async def forgot_password(
    request: ForgotPasswordRequest,
    db: Session = Depends(_get_auth_db),
) -> ForgotPasswordResponse:
    return auth_service.request_password_reset(request.email, db=db)


@router.post("/reset-password")
async def reset_password(
    request: ResetPasswordConfirmRequest,
    db: Session = Depends(_get_auth_db),
) -> dict[str, Any]:
    try:
        auth_service.confirm_password_reset(request, db=db)
        return {"success": True, "message": "Password has been reset. Please sign in."}
    except AuthError as exc:
        raise _auth_http_error(exc) from exc
