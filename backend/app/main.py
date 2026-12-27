from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path
import sys

# Set before importing FAISS and PyTorch to avoid OpenMP conflicts and keep RAM/CPU usage low.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.routes.chat_routes import router as chat_router
from app.routes.disease_routes import router as disease_router
from app.routes.knowledge_routes import router as knowledge_router
from app.routes.plant_routes import router as plant_router

logger = logging.getLogger(__name__)

load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=False)

DEFAULT_DEV_CORS_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:5174",
    "http://127.0.0.1:5174",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]


def get_cors_allowed_origins() -> list[str]:
    """
    Resolve explicit CORS origins from environment variables.
    - Never permits unrestricted wildcard '*' in production (or by default).
    - Falls back to standard local Vite/React origins only when ENVIRONMENT != production.
    """
    env_mode = os.getenv("ENVIRONMENT", "development").strip().lower()
    raw = os.getenv("CORS_ALLOWED_ORIGINS", "").strip()
    if raw:
        origins = [
            origin.strip().rstrip("/")
            for origin in raw.split(",")
            if origin.strip() and origin.strip() != "*"
        ]
        return origins
    if env_mode == "production":
        return []
    return list(DEFAULT_DEV_CORS_ORIGINS)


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

    faiss_mod = sys.modules.get("faiss")
    if faiss_mod is not None:
        try:
            faiss_mod.omp_set_num_threads(thread_count)
        except Exception:
            pass


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Low-memory startup: do not eagerly preload BioCLIP, EfficientNet, or E5 RAG models.
    # Each shared singleton loads lazily on its first matching request under a thread lock.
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
app.include_router(knowledge_router)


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
