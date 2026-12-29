from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path
import sys
import time
from typing import Any

# Set before importing PyTorch to avoid OpenMP conflicts and keep RAM/CPU usage low.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# Load backend/.env before importing routes so LOW_MEMORY_MODE selects lightweight ONNX singletons accurately.
load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=False)

from app.routes.chat_routes import router as chat_router
from app.routes.disease_routes import router as disease_router
from app.routes.metrics_routes import router as metrics_router
from app.routes.plant_routes import router as plant_router
from app.services.metrics_service import metrics_registry

logger = logging.getLogger(__name__)

DEFAULT_DEV_CORS_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:5174",
    "http://127.0.0.1:5174",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]


def _normalize_cors_origin(raw_origin: str) -> str:
    return raw_origin.strip().strip("\"'").rstrip("/")


def get_cors_allowed_origins() -> list[str]:
    """
    Resolve explicit CORS origins from environment variables.
    - Never permits unrestricted wildcard '*' in production (or by default).
    - Strips accidental whitespace, surrounding quotes, and trailing slashes.
    - Falls back to standard local Vite/React origins only when ENVIRONMENT != production.
    """
    env_mode = os.getenv("ENVIRONMENT", "development").strip().lower()
    raw = os.getenv("CORS_ALLOWED_ORIGINS", "").strip()
    if raw:
        origins: list[str] = []
        for entry in raw.split(","):
            normalized = _normalize_cors_origin(entry)
            if normalized and normalized != "*" and normalized not in origins:
                origins.append(normalized)
        return origins
    if env_mode == "production":
        return []
    return list(DEFAULT_DEV_CORS_ORIGINS)


class _MetricsMiddleware:
    """
    Pure ASGI middleware registered *inside* _SafeErrorMiddleware so unhandled 500s
    are counted accurately while still receiving JSON error handling and CORS headers.
    Uses FastAPI's matched route template (never raw paths) to keep label cardinality low.
    """

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope.get("type") != "http" or scope.get("path") == "/metrics":
            await self.app(scope, receive, send)
            return

        method = scope.get("method", "OTHER")
        status_code = 500
        start = time.perf_counter()
        metrics_registry.inc_in_flight()

        async def _send_wrapper(message: Any) -> None:
            nonlocal status_code
            if message.get("type") == "http.response.start":
                status_code = int(message.get("status", 500))
            await send(message)

        try:
            await self.app(scope, receive, _send_wrapper)
        finally:
            elapsed = time.perf_counter() - start
            metrics_registry.dec_in_flight()
            route = scope.get("route")
            route_path = getattr(route, "path", None) or "unmatched"
            if route_path != "/metrics":
                metrics_registry.observe_http_request(method, route_path, status_code, elapsed)


class _SafeErrorMiddleware:
    """
    Pure ASGI middleware registered *inside* CORSMiddleware so unhandled 500
    responses remain inside CORS wrapping and always carry Access-Control-Allow-Origin.
    """

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        response_started = False

        async def _send_wrapper(message: Any) -> None:
            nonlocal response_started
            if message.get("type") == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, receive, _send_wrapper)
        except Exception as exc:
            logger.exception("Unhandled server error (%s).", type(exc).__name__)
            if response_started:
                raise
            response = JSONResponse(
                status_code=500,
                content={
                    "success": False,
                    "error": "internal_server_error",
                    "message": "An unexpected server error occurred.",
                },
            )
            await response(scope, receive, send)


def _configure_cpu_threads() -> None:
    """Apply conservative CPU thread caps without forcing heavy imports during startup."""
    raw_threads = os.getenv("TORCH_NUM_THREADS", "1").strip()
    try:
        thread_count = max(1, int(raw_threads))
    except ValueError:
        thread_count = 1

    # Only call native setters if already imported; otherwise env vars above cap threads on lazy import.
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        try:
            torch_mod.set_num_threads(thread_count)
            if hasattr(torch_mod, "set_num_interop_threads"):
                try:
                    torch_mod.set_num_interop_threads(1)
                except RuntimeError:
                    # Inter-op thread pool cannot be changed once initialized in-process.
                    pass
        except Exception:
            pass


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Low-memory startup: do not eagerly preload AI models.
    # Lightweight ONNX INT8 models (LOW_MEMORY_MODE=true) or local backup models load lazily on first request.
    _configure_cpu_threads()
    logger.info(
        "KrishiMitra AI started with lazy AI model loading enabled (OMP/TORCH threads capped)."
    )
    yield


app = FastAPI(
    title="KrishiMitra AI",
    description="Intelligent Agricultural Assistant",
    version="1.0.0",
    lifespan=lifespan,
)

# Middleware wraps in reverse order of registration:
# CORSMiddleware (outer) -> _SafeErrorMiddleware -> _MetricsMiddleware (inner) -> FastAPI routers.
app.add_middleware(_MetricsMiddleware)
app.add_middleware(_SafeErrorMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_cors_allowed_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Accept", "Authorization"],
)

from app.db.database import init_db as _init_auth_db
from app.routes.auth_routes import router as auth_router
from app.routes.database_routes import router as database_router
from app.routes.farmer_routes import router as farmer_router
from app.routes.products_routes import router as products_router
from app.routes.weather_routes import router as weather_router

_init_auth_db()
app.include_router(auth_router)
app.include_router(database_router)
app.include_router(farmer_router)
app.include_router(weather_router)
app.include_router(products_router)

app.include_router(plant_router)
app.include_router(disease_router)
app.include_router(chat_router)
app.include_router(metrics_router)


@app.get("/")
def home():
    return {
        "message": "Welcome to KrishiMitra AI Backend!",
        "status": "Running successfully"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy"
    }
