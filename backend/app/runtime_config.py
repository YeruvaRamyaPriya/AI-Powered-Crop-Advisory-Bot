import os


def is_low_memory_mode() -> bool:
    """
    Return True when LOW_MEMORY_MODE is explicitly enabled (e.g. Render Free 512 MB).
    Defaults to False so local development and higher-RAM hosts keep all AI models enabled.
    """
    raw = os.getenv("LOW_MEMORY_MODE", "false").strip().lower()
    return raw in {"1", "true", "yes", "on"}
