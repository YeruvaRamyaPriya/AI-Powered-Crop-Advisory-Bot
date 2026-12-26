import os

# Prevent Windows OpenMP runtime initialization conflicts when FAISS and PyTorch load in one test process.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

try:
    import faiss  # noqa: F401
except Exception:
    pass
