from typing import Any, Literal, Optional
from pydantic import BaseModel, Field, field_validator

SupportedLanguage = Literal["en", "hi", "te"]


def _clean_email(value: str) -> str:
    cleaned = value.strip().lower()
    if "@" not in cleaned or "." not in cleaned.split("@", 1)[-1] or len(cleaned) < 5:
        raise ValueError("Please enter a valid email address.")
    return cleaned


class SignUpRequest(BaseModel):
    full_name: str = Field(..., min_length=2, max_length=120)
    email: str = Field(..., min_length=5, max_length=254)
    password: str = Field(..., min_length=8, max_length=128)
    phone_number: Optional[str] = Field(default="", max_length=32)
    preferred_language: SupportedLanguage = "en"
    farm_location: Optional[str] = Field(default="", max_length=160)

    @field_validator("email")
    @classmethod
    def validate_email(cls, value: str) -> str:
        return _clean_email(value)

    @field_validator("full_name")
    @classmethod
    def validate_full_name(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 2:
            raise ValueError("Full name must be at least 2 characters.")
        return cleaned


class LoginRequest(BaseModel):
    email: str = Field(..., min_length=5, max_length=254)
    password: str = Field(..., min_length=1, max_length=128)

    @field_validator("email")
    @classmethod
    def validate_email(cls, value: str) -> str:
        return _clean_email(value)


class UpdateProfileRequest(BaseModel):
    full_name: Optional[str] = Field(default=None, min_length=2, max_length=120)
    phone_number: Optional[str] = Field(default=None, max_length=32)
    preferred_language: Optional[SupportedLanguage] = None
    farm_location: Optional[str] = Field(default=None, max_length=160)
    district: Optional[str] = Field(default=None, max_length=100)
    state: Optional[str] = Field(default=None, max_length=100)


class ChangePasswordRequest(BaseModel):
    current_password: str = Field(..., min_length=1, max_length=128)
    new_password: str = Field(..., min_length=8, max_length=128)


class ForgotPasswordRequest(BaseModel):
    email: str = Field(..., min_length=5, max_length=254)

    @field_validator("email")
    @classmethod
    def validate_email(cls, value: str) -> str:
        return _clean_email(value)


class ResetPasswordConfirmRequest(BaseModel):
    email: str = Field(..., min_length=5, max_length=254)
    reset_token: str = Field(..., min_length=10, max_length=256)
    new_password: str = Field(..., min_length=8, max_length=128)

    @field_validator("email")
    @classmethod
    def validate_email(cls, value: str) -> str:
        return _clean_email(value)


class UserProfileResponse(BaseModel):
    id: str
    full_name: str
    email: str
    phone_number: str = ""
    preferred_language: SupportedLanguage = "en"
    farm_location: str = ""
    district: str = ""
    state: str = ""
    created_at: str
    updated_at: str


class AuthTokenResponse(BaseModel):
    success: bool = True
    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_at: str
    user: UserProfileResponse


class LogoutResponse(BaseModel):
    success: bool = True
    message: str


class ForgotPasswordResponse(BaseModel):
    success: bool = True
    email_delivery_configured: bool = False
    message: str


class FarmCreateRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=120)
    location: str = Field(..., min_length=2, max_length=160)
    size_acres: float = Field(default=1.0, ge=0.1, le=100000.0)
    soil_type: str = Field(default="Loam", max_length=80)
    irrigation_type: str = Field(default="Drip", max_length=80)
    crops: list[str] = Field(default_factory=list, max_length=25)
    notes: str = Field(default="", max_length=1000)


class FarmUpdateRequest(BaseModel):
    name: Optional[str] = Field(default=None, min_length=2, max_length=120)
    location: Optional[str] = Field(default=None, min_length=2, max_length=160)
    size_acres: Optional[float] = Field(default=None, ge=0.1, le=100000.0)
    soil_type: Optional[str] = Field(default=None, max_length=80)
    irrigation_type: Optional[str] = Field(default=None, max_length=80)
    crops: Optional[list[str]] = Field(default=None, max_length=25)
    notes: Optional[str] = Field(default=None, max_length=1000)


class FarmResponse(BaseModel):
    id: str
    user_id: str
    name: str
    location: str
    size_acres: float
    soil_type: str
    irrigation_type: str
    crops: list[str] = Field(default_factory=list)
    notes: str = ""
    created_at: str
    updated_at: str


class FarmListResponse(BaseModel):
    success: bool = True
    farms: list[FarmResponse]


class DiagnosisHistorySaveRequest(BaseModel):
    farm_id: Optional[str] = Field(default=None, max_length=80)
    filename: str = Field(default="crop_photo.jpg", min_length=1, max_length=255)
    image_data_base64: Optional[str] = Field(default=None, max_length=6_000_000)
    report: dict[str, Any]


class DiagnosisHistorySummaryItem(BaseModel):
    id: str
    user_id: str
    farm_id: Optional[str] = None
    filename: str
    has_image: bool = False
    image_url: Optional[str] = None
    plant_name: Optional[str] = None
    crop_identification_source: str = "bioclip"
    bioclip_verified: bool = True
    plant_status: str
    plant_confidence: Optional[float] = None
    disease_name: Optional[str] = None
    disease_status: Optional[str] = None
    disease_confidence: Optional[float] = None
    is_healthy: Optional[bool] = None
    crop_support_tier: Optional[str] = None
    language: SupportedLanguage = "en"
    summary: str = ""
    created_at: str


class DiagnosisHistoryDetailResponse(DiagnosisHistorySummaryItem):
    weather: Optional[dict[str, Any]] = None
    structured_sections: Optional[dict[str, Any]] = None
    sources: list[dict[str, Any]] = Field(default_factory=list)
    report: Optional[dict[str, Any]] = None


class DiagnosisHistoryListResponse(BaseModel):
    success: bool = True
    total: int
    items: list[DiagnosisHistorySummaryItem]
