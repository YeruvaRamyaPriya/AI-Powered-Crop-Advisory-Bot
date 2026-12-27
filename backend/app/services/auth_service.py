import base64
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import hashlib
import hmac
import json
import logging
import os
import secrets
from typing import Any, Iterator, Optional
import uuid

from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from app.db.database import get_database_path, get_db_connection
from app.db.models import FarmRecord, UserRecord
from app.db.mysql import MySQLDatabaseError, SessionLocal
from app.schemas.auth_schema import (
    AuthTokenResponse,
    ChangePasswordRequest,
    ForgotPasswordResponse,
    LoginRequest,
    ResetPasswordConfirmRequest,
    SignUpRequest,
    SupportedLanguage,
    UpdateProfileRequest,
    UserProfileResponse,
)

logger = logging.getLogger(__name__)

_SCRYPT_N = 16384
_SCRYPT_R = 8
_SCRYPT_P = 1
_SCRYPT_DKLEN = 32
_DEFAULT_TOKEN_MINUTES = 1440  # 24 hours
_SQLITE_SHADOW_PASSWORD_MARKER = "!mysql-managed!"

_LANG_CODE_TO_DB: dict[str, str] = {
    "en": "English",
    "english": "English",
    "hi": "Hindi",
    "hindi": "Hindi",
    "te": "Telugu",
    "telugu": "Telugu",
}

_DB_TO_LANG_CODE: dict[str, SupportedLanguage] = {
    "en": "en",
    "english": "en",
    "hi": "hi",
    "hindi": "hi",
    "te": "te",
    "telugu": "te",
}


class AuthError(Exception):
    def __init__(self, code: str, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _utc_naive_now() -> datetime:
    return _utc_now().replace(tzinfo=None)


def _iso_utc(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat()


def lang_code_to_db(language: Optional[str]) -> str:
    if not language:
        return "English"
    return _LANG_CODE_TO_DB.get(language.strip().lower(), "English")


def db_to_lang_code(language: Optional[str]) -> SupportedLanguage:
    if not language:
        return "en"
    return _DB_TO_LANG_CODE.get(language.strip().lower(), "en")


def _normalize_phone(phone_number: Optional[str]) -> Optional[str]:
    if phone_number is None:
        return None
    cleaned = phone_number.strip()
    if not cleaned:
        return None
    if len(cleaned) > 20:
        raise AuthError(
            "invalid_phone_number",
            "Phone number must be 20 characters or fewer.",
            status_code=422,
        )
    return cleaned


def _parse_mysql_user_id(user_id: str) -> Optional[int]:
    cleaned = str(user_id or "").strip()
    if not cleaned or not cleaned.isdigit():
        return None
    parsed = int(cleaned)
    return parsed if parsed > 0 else None


def _is_user_active(user: UserRecord) -> bool:
    return True if user.is_active is None else bool(user.is_active)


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


def _split_location(farm_location: str) -> tuple[str, str]:
    cleaned = farm_location.strip()
    if not cleaned:
        return "", ""
    parts = [part.strip() for part in cleaned.split(",") if part.strip()]
    if len(parts) >= 2:
        return parts[0], ", ".join(parts[1:])
    return parts[0], ""


def _sqlite_shadow_email(conn: Any, user_id_str: str, real_email: str) -> str:
    conflict = conn.execute(
        "SELECT id FROM users WHERE email = ? AND id != ?",
        (real_email, user_id_str),
    ).fetchone()
    if conflict is not None:
        return f"mysql-uid-{user_id_str}@shadow.local"
    return real_email


def _sync_sqlite_user_shadow(
    *,
    user: UserRecord,
    farm_location: Optional[str] = None,
    district: Optional[str] = None,
    state: Optional[str] = None,
) -> tuple[str, str, str]:
    """
    Maintain a non-credential reference row in SQLite `users` so existing SQLite
    tables with `FOREIGN KEY (user_id) REFERENCES users (id)` (`farms`,
    `diagnosis_history`, `password_reset_tokens`) continue working alongside
    `farm_location`/`district`/`state` without altering the MySQL `users` schema.
    """
    user_id_str = str(user.user_id)
    now_iso = _iso_utc(_utc_now())
    created_iso = _iso_utc(user.created_at) if user.created_at else now_iso
    updated_iso = _iso_utc(user.updated_at) if user.updated_at else now_iso
    lang_code = db_to_lang_code(user.preferred_language)
    phone_str = user.phone or ""

    with get_db_connection() as conn:
        existing = conn.execute(
            "SELECT farm_location, district, state FROM users WHERE id = ?",
            (user_id_str,),
        ).fetchone()
        resolved_loc = (
            farm_location
            if farm_location is not None
            else (existing["farm_location"] if existing is not None else "")
        )
        resolved_dist = (
            district
            if district is not None
            else (existing["district"] if existing is not None else "")
        )
        resolved_state = (
            state
            if state is not None
            else (existing["state"] if existing is not None else "")
        )
        shadow_email = _sqlite_shadow_email(conn, user_id_str, user.email)

        if existing is None:
            conn.execute(
                """
                INSERT INTO users (
                    id, full_name, email, password_hash, phone_number,
                    preferred_language, farm_location, state, district,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    user_id_str,
                    user.full_name,
                    shadow_email,
                    _SQLITE_SHADOW_PASSWORD_MARKER,
                    phone_str,
                    lang_code,
                    resolved_loc,
                    resolved_state,
                    resolved_dist,
                    created_iso,
                    updated_iso,
                ),
            )
        else:
            conn.execute(
                """
                UPDATE users
                SET full_name = ?, email = ?, phone_number = ?, preferred_language = ?,
                    farm_location = ?, state = ?, district = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    user.full_name,
                    shadow_email,
                    phone_str,
                    lang_code,
                    resolved_loc,
                    resolved_state,
                    resolved_dist,
                    updated_iso,
                    user_id_str,
                ),
            )

    return resolved_loc, resolved_dist, resolved_state


def _get_or_create_sqlite_location_fields(user: UserRecord) -> tuple[str, str, str]:
    user_id_str = str(user.user_id)
    with get_db_connection() as conn:
        existing = conn.execute(
            "SELECT farm_location, district, state FROM users WHERE id = ?",
            (user_id_str,),
        ).fetchone()
    if existing is not None:
        return (
            existing["farm_location"] or "",
            existing["district"] or "",
            existing["state"] or "",
        )
    return _sync_sqlite_user_shadow(user=user)


def _mysql_user_to_profile(
    user: UserRecord,
    *,
    farm_location: str = "",
    district: str = "",
    state: str = "",
) -> UserProfileResponse:
    now = _utc_now()
    return UserProfileResponse(
        id=str(user.user_id),
        full_name=user.full_name,
        email=user.email,
        phone_number=user.phone or "",
        preferred_language=db_to_lang_code(user.preferred_language),
        farm_location=farm_location,
        district=district,
        state=state,
        created_at=_iso_utc(user.created_at) if user.created_at else _iso_utc(now),
        updated_at=_iso_utc(user.updated_at) if user.updated_at else _iso_utc(now),
    )


@contextmanager
def _mysql_session_scope(db: Optional[Session] = None) -> Iterator[Session]:
    owns_session = db is None
    try:
        session = db if db is not None else SessionLocal()
    except MySQLDatabaseError as exc:
        logger.warning("MySQL session creation failed (%s).", exc.error_code)
        raise AuthError(
            "database_unavailable",
            "Authentication database is temporarily unavailable.",
            status_code=503,
        ) from None
    except SQLAlchemyError as exc:
        logger.warning("SQLAlchemy session error (%s).", type(exc).__name__)
        raise AuthError(
            "database_unavailable",
            "Authentication database is temporarily unavailable.",
            status_code=503,
        ) from None

    try:
        yield session
    except AuthError:
        if owns_session:
            session.rollback()
        raise
    except MySQLDatabaseError as exc:
        if owns_session:
            session.rollback()
        logger.warning("MySQL authentication operation failed (%s).", exc.error_code)
        raise AuthError(
            "database_unavailable",
            "Authentication database is temporarily unavailable.",
            status_code=503,
        ) from None
    except SQLAlchemyError as exc:
        if owns_session:
            session.rollback()
        logger.warning("SQLAlchemy authentication query failed (%s).", type(exc).__name__)
        raise AuthError(
            "database_unavailable",
            "Authentication database is temporarily unavailable.",
            status_code=503,
        ) from None
    finally:
        if owns_session:
            session.close()


def _raise_duplicate_error(session: Session, email: Optional[str], phone: Optional[str]) -> None:
    session.rollback()
    if email:
        existing_email = (
            session.query(UserRecord.user_id)
            .filter(UserRecord.email == email)
            .first()
        )
        if existing_email is not None:
            raise AuthError(
                "email_already_registered",
                "An account with this email already exists. Please sign in.",
                status_code=409,
            )
    if phone is not None:
        existing_phone = (
            session.query(UserRecord.user_id)
            .filter(UserRecord.phone == phone)
            .first()
        )
        if existing_phone is not None:
            raise AuthError(
                "phone_already_registered",
                "An account with this phone number is already registered.",
                status_code=409,
            )
    raise AuthError(
        "account_conflict",
        "An account with this email or phone number already exists.",
        status_code=409,
    )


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
    def signup(
        self,
        request: SignUpRequest,
        db: Optional[Session] = None,
    ) -> AuthTokenResponse:
        cleaned_location = (request.farm_location or "").strip()
        district, state = _split_location(cleaned_location)
        normalized_phone = _normalize_phone(request.phone_number)
        password_hash = hash_password(request.password)
        now_naive = _utc_naive_now()

        with _mysql_session_scope(db) as session:
            existing_email = (
                session.query(UserRecord.user_id)
                .filter(UserRecord.email == request.email)
                .first()
            )
            if existing_email is not None:
                raise AuthError(
                    "email_already_registered",
                    "An account with this email already exists. Please sign in.",
                    status_code=409,
                )

            if normalized_phone is not None:
                existing_phone = (
                    session.query(UserRecord.user_id)
                    .filter(UserRecord.phone == normalized_phone)
                    .first()
                )
                if existing_phone is not None:
                    raise AuthError(
                        "phone_already_registered",
                        "An account with this phone number is already registered.",
                        status_code=409,
                    )

            user_row = UserRecord(
                full_name=request.full_name,
                email=request.email,
                phone=normalized_phone,
                password_hash=password_hash,
                preferred_language=lang_code_to_db(request.preferred_language),
                role="farmer",
                is_active=True,
                created_at=now_naive,
                updated_at=now_naive,
            )
            session.add(user_row)
            try:
                session.flush()
                # Seed an initial Primary Farm in MySQL atomically with registration
                # when a farm location is supplied (never writes duplicate farms to SQLite).
                if cleaned_location:
                    session.add(
                        FarmRecord(
                            user_id=user_row.user_id,
                            farm_name="Primary Farm",
                            location=cleaned_location,
                            area=Decimal("2.00"),
                            area_unit="acres",
                            soil_type="Loam",
                            irrigation_type="Drip",
                            notes="Created from farmer registration.",
                        )
                    )
                session.commit()
            except IntegrityError:
                _raise_duplicate_error(session, request.email, normalized_phone)
            session.refresh(user_row)

        user_id_str = str(user_row.user_id)
        _sync_sqlite_user_shadow(
            user=user_row,
            farm_location=cleaned_location,
            district=district,
            state=state,
        )

        user_profile = _mysql_user_to_profile(
            user_row,
            farm_location=cleaned_location,
            district=district,
            state=state,
        )
        token, expires_at = create_access_token(user_profile)
        return AuthTokenResponse(
            success=True,
            access_token=token,
            expires_at=expires_at,
            user=user_profile,
        )

    def login(
        self,
        request: LoginRequest,
        db: Optional[Session] = None,
    ) -> AuthTokenResponse:
        with _mysql_session_scope(db) as session:
            user_row = (
                session.query(UserRecord)
                .filter(UserRecord.email == request.email)
                .first()
            )

        if user_row is None or not verify_password(request.password, user_row.password_hash):
            raise AuthError(
                "invalid_credentials",
                "Invalid email or password.",
                status_code=401,
            )

        if not _is_user_active(user_row):
            raise AuthError(
                "account_inactive",
                "This account is inactive. Please contact support.",
                status_code=403,
            )

        farm_location, district, state = _get_or_create_sqlite_location_fields(user_row)
        user_profile = _mysql_user_to_profile(
            user_row,
            farm_location=farm_location,
            district=district,
            state=state,
        )
        token, expires_at = create_access_token(user_profile)
        return AuthTokenResponse(
            success=True,
            access_token=token,
            expires_at=expires_at,
            user=user_profile,
        )

    def get_user_from_token(
        self,
        token: str,
        db: Optional[Session] = None,
    ) -> tuple[UserProfileResponse, dict[str, Any]]:
        payload = decode_and_verify_token(token)
        mysql_user_id = _parse_mysql_user_id(str(payload.get("sub") or ""))
        if mysql_user_id is None:
            raise AuthError(
                "invalid_token",
                "Session token subject is invalid.",
                status_code=401,
            )

        with _mysql_session_scope(db) as session:
            user_row = (
                session.query(UserRecord)
                .filter(UserRecord.user_id == mysql_user_id)
                .first()
            )

        if user_row is None:
            raise AuthError("user_not_found", "Account not found.", status_code=401)

        if not _is_user_active(user_row):
            raise AuthError(
                "account_inactive",
                "This account is inactive. Please sign in or contact support.",
                status_code=401,
            )

        farm_location, district, state = _get_or_create_sqlite_location_fields(user_row)
        return (
            _mysql_user_to_profile(
                user_row,
                farm_location=farm_location,
                district=district,
                state=state,
            ),
            payload,
        )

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
        db: Optional[Session] = None,
    ) -> UserProfileResponse:
        mysql_user_id = _parse_mysql_user_id(user_id)
        if mysql_user_id is None:
            raise AuthError("user_not_found", "Account not found.", status_code=404)

        with _mysql_session_scope(db) as session:
            user_row = (
                session.query(UserRecord)
                .filter(UserRecord.user_id == mysql_user_id)
                .first()
            )
            if user_row is None:
                raise AuthError("user_not_found", "Account not found.", status_code=404)
            if not _is_user_active(user_row):
                raise AuthError(
                    "account_inactive",
                    "This account is inactive. Please contact support.",
                    status_code=403,
                )

            if request.full_name is not None:
                cleaned_name = request.full_name.strip()
                if len(cleaned_name) < 2:
                    raise AuthError(
                        "invalid_full_name",
                        "Full name must be at least 2 characters.",
                        status_code=422,
                    )
                user_row.full_name = cleaned_name

            new_phone: Optional[str] = user_row.phone
            if request.phone_number is not None:
                new_phone = _normalize_phone(request.phone_number)
                if new_phone is not None and new_phone != user_row.phone:
                    conflict = (
                        session.query(UserRecord.user_id)
                        .filter(
                            UserRecord.phone == new_phone,
                            UserRecord.user_id != mysql_user_id,
                        )
                        .first()
                    )
                    if conflict is not None:
                        raise AuthError(
                            "phone_already_registered",
                            "An account with this phone number is already registered.",
                            status_code=409,
                        )
                user_row.phone = new_phone

            if request.preferred_language is not None:
                user_row.preferred_language = lang_code_to_db(request.preferred_language)

            user_row.updated_at = _utc_naive_now()

            try:
                session.commit()
            except IntegrityError:
                _raise_duplicate_error(session, None, new_phone)
            session.refresh(user_row)

        current_loc, current_dist, current_state = _get_or_create_sqlite_location_fields(user_row)
        farm_location = (
            request.farm_location.strip()
            if request.farm_location is not None
            else current_loc
        )
        district = current_dist
        state = current_state
        if request.farm_location is not None:
            parsed_d, parsed_s = _split_location(farm_location)
            district = parsed_d
            state = parsed_s
        if request.district is not None:
            district = request.district.strip()
        if request.state is not None:
            state = request.state.strip()

        synced_loc, synced_dist, synced_state = _sync_sqlite_user_shadow(
            user=user_row,
            farm_location=farm_location,
            district=district,
            state=state,
        )
        return _mysql_user_to_profile(
            user_row,
            farm_location=synced_loc,
            district=synced_dist,
            state=synced_state,
        )

    def change_password(
        self,
        user_id: str,
        request: ChangePasswordRequest,
        db: Optional[Session] = None,
    ) -> None:
        mysql_user_id = _parse_mysql_user_id(user_id)
        if mysql_user_id is None:
            raise AuthError("user_not_found", "Account not found.", status_code=404)

        with _mysql_session_scope(db) as session:
            user_row = (
                session.query(UserRecord)
                .filter(UserRecord.user_id == mysql_user_id)
                .first()
            )
            if user_row is None:
                raise AuthError("user_not_found", "Account not found.", status_code=404)
            if not _is_user_active(user_row):
                raise AuthError(
                    "account_inactive",
                    "This account is inactive. Please contact support.",
                    status_code=403,
                )
            if not verify_password(request.current_password, user_row.password_hash):
                raise AuthError(
                    "invalid_current_password",
                    "Current password is incorrect.",
                    status_code=400,
                )
            user_row.password_hash = hash_password(request.new_password)
            user_row.updated_at = _utc_naive_now()
            session.commit()

    def request_password_reset(
        self,
        email: str,
        db: Optional[Session] = None,
    ) -> ForgotPasswordResponse:
        now = _utc_now()
        now_iso = _iso_utc(now)
        expires_iso = _iso_utc(now + timedelta(minutes=30))

        with _mysql_session_scope(db) as session:
            user_row = (
                session.query(UserRecord)
                .filter(UserRecord.email == email)
                .first()
            )

        if user_row is not None and _is_user_active(user_row):
            _sync_sqlite_user_shadow(user=user_row)
            raw_token = secrets.token_urlsafe(24)
            token_hash = hashlib.sha256(raw_token.encode("utf-8")).hexdigest()
            with get_db_connection() as conn:
                conn.execute(
                    """
                    INSERT INTO password_reset_tokens (
                        id, user_id, token_hash, expires_at, used, created_at
                    ) VALUES (?, ?, ?, ?, 0, ?)
                    """,
                    (
                        f"rst_{uuid.uuid4().hex[:14]}",
                        str(user_row.user_id),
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

    def confirm_password_reset(
        self,
        request: ResetPasswordConfirmRequest,
        db: Optional[Session] = None,
    ) -> None:
        token_hash = hashlib.sha256(request.reset_token.strip().encode("utf-8")).hexdigest()
        now_iso = _iso_utc(_utc_now())

        with _mysql_session_scope(db) as session:
            user_row = (
                session.query(UserRecord)
                .filter(UserRecord.email == request.email)
                .first()
            )
            if user_row is None or not _is_user_active(user_row):
                raise AuthError(
                    "invalid_reset_token",
                    "Invalid or expired password reset token.",
                    status_code=400,
                )

            user_id_str = str(user_row.user_id)
            with get_db_connection() as conn:
                token_row = conn.execute(
                    """
                    SELECT * FROM password_reset_tokens
                    WHERE user_id = ? AND token_hash = ? AND used = 0 AND expires_at > ?
                    ORDER BY created_at DESC LIMIT 1
                    """,
                    (user_id_str, token_hash, now_iso),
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

            user_row.password_hash = hash_password(request.new_password)
            user_row.updated_at = _utc_naive_now()
            session.commit()


auth_service = AuthService()
