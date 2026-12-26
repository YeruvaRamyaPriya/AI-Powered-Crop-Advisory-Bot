import base64
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import json
import logging
import os
from pathlib import Path
import secrets
from typing import Any, Optional
import uuid

from app.db.database import get_database_path, get_db_connection
from app.schemas.auth_schema import (
    AuthTokenResponse,
    ChangePasswordRequest,
    ForgotPasswordResponse,
    LoginRequest,
    ResetPasswordConfirmRequest,
    SignUpRequest,
    UpdateProfileRequest,
    UserProfileResponse,
)

logger = logging.getLogger(__name__)

_SCRYPT_N = 16384
_SCRYPT_R = 8
_SCRYPT_P = 1
_SCRYPT_DKLEN = 32
_DEFAULT_TOKEN_MINUTES = 1440  # 24 hours


class AuthError(Exception):
    def __init__(self, code: str, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _iso_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat()


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(encoded: str) -> bytes:
    padding = "=" * (-len(encoded) % 4)
    return base64.urlsafe_b64decode(encoded + padding)


def _get_signing_secret() -> bytes:
    env_secret = os.getenv("AUTH_SECRET_KEY", "").strip()
    if env_secret:
        if len(env_secret) < 16:
            raise AuthError(
                "auth_configuration_invalid",
                "Authentication configuration error.",
                status_code=500,
            )
        return env_secret.encode("utf-8")

    env_mode = os.getenv("ENVIRONMENT", "development").strip().lower()
    if env_mode == "production":
        raise AuthError(
            "auth_secret_missing",
            "Server authentication key is not configured.",
            status_code=500,
        )

    secret_file = get_database_path().parent / ".auth_secret"
    secret_file.parent.mkdir(parents=True, exist_ok=True)
    if secret_file.exists():
        stored = secret_file.read_text(encoding="utf-8").strip()
        if len(stored) >= 32:
            return stored.encode("utf-8")

    generated = secrets.token_urlsafe(48)
    secret_file.write_text(generated, encoding="utf-8")
    logger.info("Generated development auth signing key at %s", secret_file)
    return generated.encode("utf-8")


def _token_expire_minutes() -> int:
    raw = os.getenv("AUTH_TOKEN_EXPIRE_MINUTES", str(_DEFAULT_TOKEN_MINUTES)).strip()
    try:
        minutes = int(raw)
        return max(5, min(minutes, 60 * 24 * 30))
    except ValueError:
        return _DEFAULT_TOKEN_MINUTES


def hash_password(password: str) -> str:
    salt = os.urandom(16)
    derived = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
        dklen=_SCRYPT_DKLEN,
    )
    return f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${_b64url_encode(salt)}${_b64url_encode(derived)}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        parts = stored_hash.split("$")
        if len(parts) != 6 or parts[0] != "scrypt":
            return False
        n = int(parts[1])
        r = int(parts[2])
        p = int(parts[3])
        salt = _b64url_decode(parts[4])
        expected = _b64url_decode(parts[5])
        actual = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=n,
            r=r,
            p=p,
            dklen=len(expected),
        )
        return hmac.compare_digest(actual, expected)
    except Exception:
        return False


def _row_to_user_profile(row: Any) -> UserProfileResponse:
    return UserProfileResponse(
        id=row["id"],
        full_name=row["full_name"],
        email=row["email"],
        phone_number=row["phone_number"] or "",
        preferred_language=row["preferred_language"] or "en",
        farm_location=row["farm_location"] or "",
        district=row["district"] or "",
        state=row["state"] or "",
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def _split_location(farm_location: str) -> tuple[str, str]:
    cleaned = farm_location.strip()
    if not cleaned:
        return "", ""
    parts = [part.strip() for part in cleaned.split(",") if part.strip()]
    if len(parts) >= 2:
        return parts[0], ", ".join(parts[1:])
    return parts[0], ""


def create_access_token(user: UserProfileResponse) -> tuple[str, str]:
    secret = _get_signing_secret()
    now = _utc_now()
    expires = now + timedelta(minutes=_token_expire_minutes())
    header = {"alg": "HS256", "typ": "JWT"}
    payload = {
        "sub": user.id,
        "email": user.email,
        "jti": uuid.uuid4().hex,
        "iat": int(now.timestamp()),
        "exp": int(expires.timestamp()),
    }
    signing_input = ".".join(
        [
            _b64url_encode(json.dumps(header, separators=(",", ":")).encode("utf-8")),
            _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8")),
        ]
    )
    signature = hmac.new(secret, signing_input.encode("ascii"), hashlib.sha256).digest()
    token = f"{signing_input}.{_b64url_encode(signature)}"
    return token, _iso_utc(expires)


def decode_and_verify_token(token: str) -> dict[str, Any]:
    if not token or token.count(".") != 2:
        raise AuthError("invalid_token", "Session token is invalid or malformed.", status_code=401)
    secret = _get_signing_secret()
    header_b64, payload_b64, sig_b64 = token.split(".", 2)
    signing_input = f"{header_b64}.{payload_b64}"
    expected_sig = hmac.new(secret, signing_input.encode("ascii"), hashlib.sha256).digest()
    try:
        actual_sig = _b64url_decode(sig_b64)
    except Exception:
        raise AuthError("invalid_token", "Session token signature is invalid.", status_code=401)
    if not hmac.compare_digest(actual_sig, expected_sig):
        raise AuthError("invalid_token", "Session token signature is invalid.", status_code=401)

    try:
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
    except Exception:
        raise AuthError("invalid_token", "Session payload could not be decoded.", status_code=401)

    exp = payload.get("exp")
    if not isinstance(exp, int) or int(_utc_now().timestamp()) >= exp:
        raise AuthError("token_expired", "Your session has expired. Please sign in again.", status_code=401)

    jti = str(payload.get("jti") or "")
    sub = str(payload.get("sub") or "")
    if not jti or not sub:
        raise AuthError("invalid_token", "Session token is missing required claims.", status_code=401)

    with get_db_connection() as conn:
        revoked = conn.execute("SELECT 1 FROM revoked_tokens WHERE jti = ?", (jti,)).fetchone()
        if revoked is not None:
            raise AuthError(
                "token_revoked",
                "This session has been signed out. Please sign in again.",
                status_code=401,
            )

    return payload


class AuthService:
    def signup(self, request: SignUpRequest) -> AuthTokenResponse:
        now_iso = _iso_utc(_utc_now())
        user_id = f"usr_{uuid.uuid4().hex[:16]}"
        district, state = _split_location(request.farm_location or "")
        password_hash = hash_password(request.password)

        with get_db_connection() as conn:
            existing = conn.execute(
                "SELECT id FROM users WHERE email = ?",
                (request.email,),
            ).fetchone()
            if existing is not None:
                raise AuthError(
                    "email_already_registered",
                    "An account with this email already exists. Please sign in.",
                    status_code=409,
                )

            conn.execute(
                """
                INSERT INTO users (
                    id, full_name, email, password_hash, phone_number,
                    preferred_language, farm_location, state, district,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    request.full_name,
                    request.email,
                    password_hash,
                    (request.phone_number or "").strip(),
                    request.preferred_language,
                    (request.farm_location or "").strip(),
                    state,
                    district,
                    now_iso,
                    now_iso,
                ),
            )

            # Seed an initial primary farm profile when farmer provides a farm location during signup.
            if request.farm_location and request.farm_location.strip():
                conn.execute(
                    """
                    INSERT INTO farms (
                        id, user_id, name, location, size_acres, soil_type,
                        irrigation_type, crops_json, notes, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        f"farm_{uuid.uuid4().hex[:14]}",
                        user_id,
                        "Primary Farm",
                        request.farm_location.strip(),
                        2.0,
                        "Loam",
                        "Drip",
                        json.dumps([]),
                        "Created from farmer registration.",
                        now_iso,
                        now_iso,
                    ),
                )

            row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()

        user_profile = _row_to_user_profile(row)
        token, expires_at = create_access_token(user_profile)
        return AuthTokenResponse(
            success=True,
            access_token=token,
            expires_at=expires_at,
            user=user_profile,
        )

    def login(self, request: LoginRequest) -> AuthTokenResponse:
        with get_db_connection() as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE email = ?",
                (request.email,),
            ).fetchone()

        if row is None or not verify_password(request.password, row["password_hash"]):
            raise AuthError(
                "invalid_credentials",
                "Invalid email or password.",
                status_code=401,
            )

        user_profile = _row_to_user_profile(row)
        token, expires_at = create_access_token(user_profile)
        return AuthTokenResponse(
            success=True,
            access_token=token,
            expires_at=expires_at,
            user=user_profile,
        )

    def get_user_from_token(self, token: str) -> tuple[UserProfileResponse, dict[str, Any]]:
        payload = decode_and_verify_token(token)
        with get_db_connection() as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE id = ?",
                (payload["sub"],),
            ).fetchone()
        if row is None:
            raise AuthError("user_not_found", "Account not found.", status_code=401)
        return _row_to_user_profile(row), payload

    def logout(self, token_payload: dict[str, Any]) -> None:
        jti = str(token_payload.get("jti") or "")
        exp = int(token_payload.get("exp") or 0)
        if not jti:
            return
        expires_at = _iso_utc(datetime.fromtimestamp(exp, tz=timezone.utc))
        now_iso = _iso_utc(_utc_now())
        with get_db_connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO revoked_tokens (jti, expires_at, revoked_at)
                VALUES (?, ?, ?)
                """,
                (jti, expires_at, now_iso),
            )
            # Clean up expired revoked tokens periodically.
            conn.execute("DELETE FROM revoked_tokens WHERE expires_at < ?", (now_iso,))

    def update_profile(
        self,
        user_id: str,
        request: UpdateProfileRequest,
    ) -> UserProfileResponse:
        now_iso = _iso_utc(_utc_now())
        with get_db_connection() as conn:
            row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
            if row is None:
                raise AuthError("user_not_found", "Account not found.", status_code=404)

            full_name = (
                request.full_name.strip()
                if request.full_name is not None
                else row["full_name"]
            )
            phone_number = (
                request.phone_number.strip()
                if request.phone_number is not None
                else row["phone_number"]
            )
            preferred_language = (
                request.preferred_language
                if request.preferred_language is not None
                else row["preferred_language"]
            )
            farm_location = (
                request.farm_location.strip()
                if request.farm_location is not None
                else row["farm_location"]
            )
            district = row["district"]
            state = row["state"]
            if request.farm_location is not None:
                parsed_d, parsed_s = _split_location(farm_location)
                district = parsed_d
                state = parsed_s
            if request.district is not None:
                district = request.district.strip()
            if request.state is not None:
                state = request.state.strip()

            conn.execute(
                """
                UPDATE users
                SET full_name = ?, phone_number = ?, preferred_language = ?,
                    farm_location = ?, district = ?, state = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    full_name,
                    phone_number,
                    preferred_language,
                    farm_location,
                    district,
                    state,
                    now_iso,
                    user_id,
                ),
            )
            updated = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        return _row_to_user_profile(updated)

    def change_password(self, user_id: str, request: ChangePasswordRequest) -> None:
        now_iso = _iso_utc(_utc_now())
        with get_db_connection() as conn:
            row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
            if row is None:
                raise AuthError("user_not_found", "Account not found.", status_code=404)
            if not verify_password(request.current_password, row["password_hash"]):
                raise AuthError(
                    "invalid_current_password",
                    "Current password is incorrect.",
                    status_code=400,
                )
            conn.execute(
                "UPDATE users SET password_hash = ?, updated_at = ? WHERE id = ?",
                (hash_password(request.new_password), now_iso, user_id),
            )

    def request_password_reset(self, email: str) -> ForgotPasswordResponse:
        now = _utc_now()
        now_iso = _iso_utc(now)
        expires_iso = _iso_utc(now + timedelta(minutes=30))
        with get_db_connection() as conn:
            row = conn.execute("SELECT id FROM users WHERE email = ?", (email,)).fetchone()
            if row is not None:
                raw_token = secrets.token_urlsafe(24)
                token_hash = hashlib.sha256(raw_token.encode("utf-8")).hexdigest()
                conn.execute(
                    """
                    INSERT INTO password_reset_tokens (
                        id, user_id, token_hash, expires_at, used, created_at
                    ) VALUES (?, ?, ?, ?, 0, ?)
                    """,
                    (
                        f"rst_{uuid.uuid4().hex[:14]}",
                        row["id"],
                        token_hash,
                        expires_iso,
                        now_iso,
                    ),
                )

        # Do not disclose account existence or expose reset tokens in HTTP responses.
        return ForgotPasswordResponse(
            success=True,
            email_delivery_configured=False,
            message=(
                "If an account exists for that email, a password reset request was recorded. "
                "Outbound email delivery is not configured on this server; contact your "
                "administrator or sign in with your existing password to update it in Settings."
            ),
        )

    def confirm_password_reset(self, request: ResetPasswordConfirmRequest) -> None:
        token_hash = hashlib.sha256(request.reset_token.strip().encode("utf-8")).hexdigest()
        now_iso = _iso_utc(_utc_now())
        with get_db_connection() as conn:
            user_row = conn.execute(
                "SELECT id FROM users WHERE email = ?",
                (request.email,),
            ).fetchone()
            if user_row is None:
                raise AuthError(
                    "invalid_reset_token",
                    "Invalid or expired password reset token.",
                    status_code=400,
                )
            token_row = conn.execute(
                """
                SELECT * FROM password_reset_tokens
                WHERE user_id = ? AND token_hash = ? AND used = 0 AND expires_at > ?
                ORDER BY created_at DESC LIMIT 1
                """,
                (user_row["id"], token_hash, now_iso),
            ).fetchone()
            if token_row is None:
                raise AuthError(
                    "invalid_reset_token",
                    "Invalid or expired password reset token.",
                    status_code=400,
                )
            conn.execute(
                "UPDATE password_reset_tokens SET used = 1 WHERE id = ?",
                (token_row["id"],),
            )
            conn.execute(
                "UPDATE users SET password_hash = ?, updated_at = ? WHERE id = ?",
                (hash_password(request.new_password), now_iso, user_row["id"]),
            )


auth_service = AuthService()
