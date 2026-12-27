from typing import Optional

from pydantic import BaseModel, Field, field_validator


class ProductCreateRequest(BaseModel):
    product_name: str = Field(..., min_length=1, max_length=200)
    brand: Optional[str] = Field(default=None, max_length=150)
    product_category: Optional[str] = Field(default=None, max_length=100)
    active_ingredient: Optional[str] = Field(default=None, max_length=200)
    target_crop: Optional[str] = Field(default=None, max_length=150)
    target_disease: Optional[str] = Field(default=None, max_length=200)
    description: Optional[str] = Field(default=None, max_length=5000)
    usage_instructions: Optional[str] = Field(default=None, max_length=5000)
    safety_precautions: Optional[str] = Field(default=None, max_length=5000)
    image_url: Optional[str] = Field(default=None, max_length=2000)
    manufacturer: Optional[str] = Field(default=None, max_length=200)
    source: Optional[str] = Field(default=None, max_length=255)
    is_verified: Optional[bool] = False

    @field_validator("product_name")
    @classmethod
    def validate_product_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Product name cannot be empty.")
        return cleaned


class ProductResponse(BaseModel):
    id: str
    product_name: str
    brand: Optional[str] = None
    product_category: Optional[str] = None
    active_ingredient: Optional[str] = None
    target_crop: Optional[str] = None
    target_disease: Optional[str] = None
    description: Optional[str] = None
    usage_instructions: Optional[str] = None
    safety_precautions: Optional[str] = None
    image_url: Optional[str] = None
    manufacturer: Optional[str] = None
    source: Optional[str] = None
    is_verified: bool = False
    created_at: str


class ProductListResponse(BaseModel):
    success: bool = True
    total: int
    products: list[ProductResponse] = Field(default_factory=list)


class ProductRecommendationCreateRequest(BaseModel):
    diagnosis_id: str = Field(..., min_length=1, max_length=64)
    product_id: str = Field(..., min_length=1, max_length=64)
    recommendation_reason: Optional[str] = Field(default=None, max_length=5000)


class ProductRecommendationResponse(BaseModel):
    id: str
    diagnosis_id: str
    product_id: str
    recommendation_reason: Optional[str] = None
    created_at: str
    product: ProductResponse


class ProductRecommendationListResponse(BaseModel):
    success: bool = True
    total: int
    recommendations: list[ProductRecommendationResponse] = Field(default_factory=list)
