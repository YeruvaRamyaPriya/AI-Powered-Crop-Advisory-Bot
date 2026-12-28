import os

# Prevent Windows OpenMP runtime initialization conflicts across native math libraries.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
