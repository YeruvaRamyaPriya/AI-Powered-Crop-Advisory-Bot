from fastapi import APIRouter
from fastapi.responses import JSONResponse

from app.db.mysql import MySQLDatabaseError, check_database_health
from app.schemas.database_schema import DatabaseErrorResponse, DatabaseHealthResponse

router = APIRouter(prefix="/api/database", tags=["Database Health"])


@router.get(
    "/health",
    response_model=DatabaseHealthResponse,
    responses={
        500: {"model": DatabaseErrorResponse, "description": "Invalid database configuration"},
        503: {"model": DatabaseErrorResponse, "description": "Database not configured or unreachable"},
    },
    summary="Check MySQL database connectivity and report existing tables (read-only)",
    description=(
        "Verifies connectivity to the configured MySQL database (`krishimitra`) using read-only "
        "queries without creating, altering, or dropping any existing tables."
    ),
)
def database_health_check():
    try:
        info = check_database_health()
        return DatabaseHealthResponse(
            success=True,
            status="healthy",
            database=info.database,
            dialect=info.dialect,
            table_count=info.table_count,
            tables=info.tables,
            message=f"Connected to '{info.database}' ({info.dialect}); detected {info.table_count} existing table(s).",
        )
    except MySQLDatabaseError as exc:
        return JSONResponse(
            status_code=exc.status_code,
            content=DatabaseErrorResponse(
                success=False,
                status="unhealthy",
                error_code=exc.error_code,
                message=exc.message,
            ).model_dump(),
        )
