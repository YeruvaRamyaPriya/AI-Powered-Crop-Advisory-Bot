from typing import Literal, Optional
from pydantic import BaseModel, Field


class DatabaseHealthResponse(BaseModel):
    success: bool = True
    status: Literal["healthy"] = "healthy"
    database: str
    dialect: str
    table_count: int = Field(..., ge=0)
    tables: list[str] = Field(default_factory=list)
    message: str


class DatabaseErrorResponse(BaseModel):
    success: bool = False
    status: Literal["unhealthy"] = "unhealthy"
    error_code: str
    message: str
    detail: Optional[str] = None
