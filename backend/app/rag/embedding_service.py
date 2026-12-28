from abc import ABC, abstractmethod
import logging
import os
from pathlib import Path
import threading
from typing import Any

import numpy as np

from app.runtime_config import is_low_memory_mode

logger = logging.getLogger(__name__)

DEFAULT_EMBEDDING_MODEL_ID = os.getenv("RAG_EMBEDDING_MODEL", "intfloat/multilingual-e5-small")
DEFAULT_EMBEDDING_CACHE_DIR = Path(
    os.getenv(
        "RAG_MODEL_CACHE_DIR",
        str(Path(__file__).resolve().parents[2] / "knowledge_base" / "model_cache"),
    )
)


class EmbeddingModelError(Exception):
    """Raised when the sentence embedding model is not loaded or cannot encode text."""

    def __init__(self, message: str, error_code: str = "EMBEDDING_MODEL_ERROR") -> None:
        super().__init__(message)
        self.message = message
        self.error_code = error_code


class BaseEmbeddingService(ABC):
    @property
    @abstractmethod
    def model_name(self) -> str:
        raise NotImplementedError

    @property
    @abstractmethod
    def is_loaded(self) -> bool:
        raise NotImplementedError

    @property
    def load_error(self) -> str | None:
        return None

    @property
    def dimension(self) -> int:
        raise NotImplementedError

    @abstractmethod
    def load(self) -> bool:
        raise NotImplementedError

    @abstractmethod
    def encode_passages(self, passages: list[str]) -> np.ndarray:
        raise NotImplementedError

    @abstractmethod
    def encode_query(self, query: str) -> np.ndarray:
        raise NotImplementedError


def format_e5_passage(text: str) -> str:
    cleaned = (text or "").strip()
    if cleaned.lower().startswith("passage:"):
        return cleaned
    return f"passage: {cleaned}"


def format_e5_query(query: str) -> str:
    cleaned = (query or "").strip()
    if cleaned.lower().startswith("query:"):
        return cleaned
    return f"query: {cleaned}"


class MultilingualE5EmbeddingService(BaseEmbeddingService):
    """
    Sentence Transformers embedding service running intfloat/multilingual-e5-small on CPU.
    Supports English, Hindi, and Telugu queries with E5 query/passage prefixes and L2
    normalization, cached locally inside knowledge_base/model_cache.
    """

    def __init__(
        self,
        model_id: str = DEFAULT_EMBEDDING_MODEL_ID,
        cache_dir: Path = DEFAULT_EMBEDDING_CACHE_DIR,
        device: str = "cpu",
    ) -> None:
        self._model_id = model_id
        self._cache_dir = Path(cache_dir)
        self._device = device
        self._lock = threading.Lock()
        self._model: Any = None
        self._is_loaded = False
        self._dimension = 384
        self._load_error: str | None = None

    @property
    def model_name(self) -> str:
        return self._model_id

    @property
    def is_loaded(self) -> bool:
        return self._is_loaded

    @property
    def load_error(self) -> str | None:
        return self._load_error

    @property
    def dimension(self) -> int:
        return self._dimension

    def load(self) -> bool:
        with self._lock:
            if self._is_loaded and self._model is not None:
                return True
            if is_low_memory_mode():
                self._model = None
                self._is_loaded = False
                self._load_error = (
                    "Local RAG embedding model (multilingual-e5-small) is temporarily disabled "
                    "in low-memory mode (LOW_MEMORY_MODE=true) to keep the server stable within 512 MB RAM."
                )
                return False
            try:
                from sentence_transformers import SentenceTransformer

                self._cache_dir.mkdir(parents=True, exist_ok=True)
                try:
                    model = SentenceTransformer(
                        self._model_id,
                        device=self._device,
                        cache_folder=str(self._cache_dir),
                    )
                except Exception:
                    # Fallback cleanly to locally cached model files when offline
                    model = SentenceTransformer(
                        self._model_id,
                        device=self._device,
                        cache_folder=str(self._cache_dir),
                        local_files_only=True,
                    )
                dim_fn = getattr(model, "get_embedding_dimension", None) or getattr(
                    model, "get_sentence_embedding_dimension", None
                )
                dim = dim_fn() if callable(dim_fn) else None
                self._model = model
                if isinstance(dim, int) and dim > 0:
                    self._dimension = dim
                self._is_loaded = True
                self._load_error = None
                logger.info(
                    "Loaded RAG embedding model '%s' on %s (dim=%d).",
                    self._model_id,
                    self._device,
                    self._dimension,
                )
                return True
            except Exception as exc:
                self._model = None
                self._is_loaded = False
                self._load_error = f"Failed to load embedding model '{self._model_id}': {exc}"
                logger.exception(self._load_error)
                return False

    def encode_passages(self, passages: list[str]) -> np.ndarray:
        if not passages:
            return np.empty((0, self._dimension), dtype=np.float32)

        if not self._is_loaded or self._model is None:
            if not self.load():
                raise EmbeddingModelError(
                    self._load_error or "Embedding model is not loaded.",
                    error_code="EMBEDDING_MODEL_NOT_READY",
                )

        prefixed = [format_e5_passage(p) for p in passages]
        vectors = self._model.encode(
            prefixed,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        cleaned = (query or "").strip()
        if not cleaned:
            raise ValueError("Query cannot be empty.")

        if not self._is_loaded or self._model is None:
            if not self.load():
                raise EmbeddingModelError(
                    self._load_error or "Embedding model is not loaded.",
                    error_code="EMBEDDING_MODEL_NOT_READY",
                )

        prefixed = format_e5_query(cleaned)
        vector = self._model.encode(
            [prefixed],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vector, dtype=np.float32)
