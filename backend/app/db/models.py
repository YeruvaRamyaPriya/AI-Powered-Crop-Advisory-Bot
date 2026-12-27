from datetime import date, datetime, timezone
from decimal import Decimal
from typing import Any, Optional

from sqlalchemy import (
    BigInteger,
    Boolean,
    Date,
    DateTime,
    Enum,
    ForeignKey,
    JSON,
    Numeric,
    String,
    TIMESTAMP,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.mysql import Base


def _utc_naive_now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class UserRecord(Base):
    """
    SQLAlchemy ORM mapping for the existing MySQL `users` table in `krishimitra`.
    This model only maps existing columns and must never execute DDL against MySQL.
    """

    __tablename__ = "users"

    user_id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    full_name: Mapped[str] = mapped_column(String(150), nullable=False)
    email: Mapped[str] = mapped_column(String(255), nullable=False, unique=True)
    phone: Mapped[Optional[str]] = mapped_column(String(20), nullable=True, unique=True)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    preferred_language: Mapped[Optional[str]] = mapped_column(
        String(30),
        nullable=True,
        default="English",
    )
    role: Mapped[Optional[str]] = mapped_column(
        Enum("farmer", "admin", "expert", name="user_role_enum"),
        nullable=True,
        default="farmer",
    )
    profile_image_url: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    is_active: Mapped[Optional[bool]] = mapped_column(Boolean, nullable=True, default=True)
    created_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime,
        nullable=True,
        default=_utc_naive_now,
    )
    updated_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime,
        nullable=True,
        default=_utc_naive_now,
        onupdate=_utc_naive_now,
    )


class FarmRecord(Base):
    """
    SQLAlchemy ORM mapping for the existing MySQL `farms` table in `krishimitra`.
    This model only maps existing columns and must never execute DDL against MySQL.
    """

    __tablename__ = "farms"

    farm_id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("users.user_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    farm_name: Mapped[str] = mapped_column(String(150), nullable=False)
    location: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    village: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    district: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    state: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    pincode: Mapped[Optional[str]] = mapped_column(String(10), nullable=True)
    latitude: Mapped[Optional[Decimal]] = mapped_column(Numeric(10, 7), nullable=True)
    longitude: Mapped[Optional[Decimal]] = mapped_column(Numeric(10, 7), nullable=True)
    area: Mapped[Optional[Decimal]] = mapped_column(Numeric(10, 2), nullable=True)
    area_unit: Mapped[Optional[str]] = mapped_column(
        String(20),
        nullable=True,
        default="acres",
        server_default="acres",
    )
    soil_type: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    irrigation_type: Mapped[Optional[str]] = mapped_column(
        String(80),
        nullable=True,
        default="Drip",
        server_default="Drip",
    )
    notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[Optional[datetime]] = mapped_column(
        TIMESTAMP,
        nullable=True,
        server_default=func.current_timestamp(),
    )
    updated_at: Mapped[Optional[datetime]] = mapped_column(
        TIMESTAMP,
        nullable=True,
        server_default=func.current_timestamp(),
        onupdate=func.current_timestamp(),
    )

    crops_rel: Mapped[list["CropRecord"]] = relationship(
        "CropRecord",
        back_populates="farm",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="CropRecord.crop_id",
    )


class CropRecord(Base):
    """
    SQLAlchemy ORM mapping for the existing MySQL `crops` table in `krishimitra`.
    This model only maps existing columns and must never execute DDL against MySQL.
    """

    __tablename__ = "crops"

    crop_id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    farm_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("farms.farm_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    crop_name: Mapped[str] = mapped_column(String(150), nullable=False)
    scientific_name: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)
    variety: Mapped[Optional[str]] = mapped_column(String(150), nullable=True)
    planting_date: Mapped[Optional[date]] = mapped_column(Date, nullable=True)
    expected_harvest_date: Mapped[Optional[date]] = mapped_column(Date, nullable=True)
    growth_stage: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    season: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    status: Mapped[Optional[str]] = mapped_column(
        Enum("planned", "growing", "harvested", "failed", name="crop_status_enum"),
        nullable=True,
        default="growing",
        server_default="growing",
    )
    created_at: Mapped[Optional[datetime]] = mapped_column(
        TIMESTAMP,
        nullable=True,
        server_default=func.current_timestamp(),
    )

    farm: Mapped["FarmRecord"] = relationship("FarmRecord", back_populates="crops_rel")


class DiagnosisRecord(Base):
    """
    SQLAlchemy ORM mapping for all 28 columns of the existing MySQL `diagnoses`
    table in `krishimitra`. This model only maps existing columns and must never
    execute DDL against MySQL.
    """

    __tablename__ = "diagnoses"

    # 18 original columns
    diagnosis_id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("users.user_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    farm_id: Mapped[Optional[int]] = mapped_column(
        BigInteger,
        ForeignKey("farms.farm_id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    crop_id: Mapped[Optional[int]] = mapped_column(
        BigInteger,
        ForeignKey("crops.crop_id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    image_url: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    plant_name: Mapped[Optional[str]] = mapped_column(String(150), nullable=True)
    scientific_name: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)
    plant_confidence: Mapped[Optional[Decimal]] = mapped_column(Numeric(7, 5), nullable=True)
    plant_identification: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)
    disease_name: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)
    disease_confidence: Mapped[Optional[Decimal]] = mapped_column(Numeric(7, 5), nullable=True)
    disease_prediction: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)
    severity: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    treatment_recommendation: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)
    model_name: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    expert_consultation_required: Mapped[Optional[bool]] = mapped_column(
        Boolean,
        nullable=True,
        default=False,
        server_default="0",
    )
    diagnosis_status: Mapped[Optional[str]] = mapped_column(
        Enum(
            "completed",
            "pending",
            "failed",
            "review_required",
            name="diagnosis_status_enum",
        ),
        nullable=True,
        default="completed",
        server_default="completed",
    )
    created_at: Mapped[Optional[datetime]] = mapped_column(
        TIMESTAMP,
        nullable=True,
        server_default=func.current_timestamp(),
    )

    # 10 added Phase 3 columns
    filename: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    crop_identification_source: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    bioclip_verified: Mapped[Optional[bool]] = mapped_column(Boolean, nullable=True)
    plant_status: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    disease_status: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    is_healthy: Mapped[Optional[bool]] = mapped_column(Boolean, nullable=True)
    crop_support_tier: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    language: Mapped[Optional[str]] = mapped_column(String(30), nullable=True)
    summary: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    report_json: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)


class ChatConversationRecord(Base):
    """
    SQLAlchemy ORM mapping for the existing MySQL `chat_conversations` table in
    `krishimitra`. This model only maps existing columns and must never execute DDL.
    """

    __tablename__ = "chat_conversations"

    conversation_id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("users.user_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    conversation_title: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    language: Mapped[Optional[str]] = mapped_column(
        String(30),
        nullable=True,
        default="English",
        server_default="English",
    )
    created_at: Mapped[Optional[datetime]] = mapped_column(
        TIMESTAMP,
        nullable=True,
        server_default=func.current_timestamp(),
    )
    updated_at: Mapped[Optional[datetime]] = mapped_column(
        TIMESTAMP,
        nullable=True,
        server_default=func.current_timestamp(),
        onupdate=func.current_timestamp(),
    )

    messages_rel: Mapped[list["ChatMessageRecord"]] = relationship(
        "ChatMessageRecord",
        back_populates="conversation",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="ChatMessageRecord.created_at, ChatMessageRecord.message_id",
    )


class ChatMessageRecord(Base):
    """
    SQLAlchemy ORM mapping for the existing MySQL `chat_messages` table in
    `krishimitra`. This model only maps existing columns and must never execute DDL.
    """

    __tablename__ = "chat_messages"

    message_id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    conversation_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("chat_conversations.conversation_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    sender: Mapped[str] = mapped_column(
        Enum("user", "assistant", name="chat_sender_enum"),
        nullable=False,
    )
    message_text: Mapped[str] = mapped_column(Text, nullable=False)
    language: Mapped[Optional[str]] = mapped_column(String(30), nullable=True)
    model_name: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    rag_grounded: Mapped[Optional[bool]] = mapped_column(
        Boolean,
        nullable=True,
        default=False,
        server_default="0",
    )
    knowledge_base_status: Mapped[Optional[str]] = mapped_column(String(40), nullable=True)
    sources_json: Mapped[Optional[list[dict[str, Any]]]] = mapped_column(JSON, nullable=True)
    evidence_notice: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[Optional[datetime]] = mapped_column(
        TIMESTAMP,
        nullable=True,
        server_default=func.current_timestamp(),
    )

    conversation: Mapped["ChatConversationRecord"] = relationship(
        "ChatConversationRecord",
        back_populates="messages_rel",
    )


class WeatherHistoryRecord(Base):
    """
    SQLAlchemy ORM mapping for the existing MySQL `weather_history` table in
    `krishimitra`. This model only maps existing columns and must never execute DDL.
    """

    __tablename__ = "weather_history"

    weather_id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    farm_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("farms.farm_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    temperature: Mapped[Optional[Decimal]] = mapped_column(Numeric(6, 2), nullable=True)
    humidity: Mapped[Optional[Decimal]] = mapped_column(Numeric(6, 2), nullable=True)
    rainfall: Mapped[Optional[Decimal]] = mapped_column(Numeric(8, 2), nullable=True)
    wind_speed: Mapped[Optional[Decimal]] = mapped_column(Numeric(7, 2), nullable=True)
    weather_condition: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    recorded_at: Mapped[Optional[datetime]] = mapped_column(
        TIMESTAMP,
        nullable=True,
        server_default=func.current_timestamp(),
    )
    forecast_date: Mapped[Optional[date]] = mapped_column(Date, nullable=True)
    source: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)


class ProductRecord(Base):
    """
    SQLAlchemy ORM mapping for the existing MySQL `products` table in `krishimitra`.
    This model only maps existing columns and must never execute DDL.
    """

    __tablename__ = "products"

    product_id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    product_name: Mapped[str] = mapped_column(String(200), nullable=False)
    brand: Mapped[Optional[str]] = mapped_column(String(150), nullable=True)
    product_category: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    active_ingredient: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)
    target_crop: Mapped[Optional[str]] = mapped_column(String(150), nullable=True)
    target_disease: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    usage_instructions: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    safety_precautions: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    image_url: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    manufacturer: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)
    source: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    is_verified: Mapped[Optional[bool]] = mapped_column(
        Boolean,
        nullable=True,
        default=False,
        server_default="0",
    )
    created_at: Mapped[Optional[datetime]] = mapped_column(
        TIMESTAMP,
        nullable=True,
        server_default=func.current_timestamp(),
    )


class ProductRecommendationRecord(Base):
    """
    SQLAlchemy ORM mapping for the existing MySQL `product_recommendations` table
    in `krishimitra`. This model only maps existing columns and must never execute DDL.
    """

    __tablename__ = "product_recommendations"
    __table_args__ = (
        UniqueConstraint("diagnosis_id", "product_id", name="unique_diagnosis_product"),
    )

    recommendation_id: Mapped[int] = mapped_column(
        BigInteger,
        primary_key=True,
        autoincrement=True,
    )
    diagnosis_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("diagnoses.diagnosis_id", ondelete="CASCADE"),
        nullable=False,
    )
    product_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("products.product_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    recommendation_reason: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[Optional[datetime]] = mapped_column(
        TIMESTAMP,
        nullable=True,
        server_default=func.current_timestamp(),
    )

    product: Mapped["ProductRecord"] = relationship("ProductRecord")
