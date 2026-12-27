from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path

# Set before importing FAISS and PyTorch on Windows to avoid OpenMP runtime conflicts.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.routes.chat_routes import router as chat_router
from app.routes.disease_routes import disease_classifier, router as disease_router
from app.routes.knowledge_routes import knowledge_retrieval_service, router as knowledge_router
from app.routes.plant_routes import plant_classifier, router as plant_router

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


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Preload BioCLIP weights, cached catalog embeddings, Phase 5.1 disease classifier,
    # and the RAG multilingual-e5 embedding model once at application startup.
    if not plant_classifier.load():
        logger.warning("BioCLIP plant classifier failed to load at startup: %s", plant_classifier.get_model_info().load_error)
    if not disease_classifier.load():
        logger.warning("Phase 5.1 disease classifier failed to load at startup: %s", disease_classifier.get_model_info().load_error)
    try:
        knowledge_retrieval_service.embedding_service.load()
    except Exception as exc:
        logger.warning("RAG embedding service preload warning: %s", type(exc).__name__)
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
