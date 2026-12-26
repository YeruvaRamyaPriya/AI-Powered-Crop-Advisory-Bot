from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

from fastapi import UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError

from app.schemas.plant_schema import ImageMetadata

ALLOWED_MIME_TYPES = {
    "image/jpeg",
    "image/png",
    "image/webp",
}
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
ALLOWED_PIL_FORMATS = {"JPEG", "PNG", "WEBP"}
MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB
MIN_IMAGE_DIMENSION = 64

# Guard against decompression bombs on malformed images
Image.MAX_IMAGE_PIXELS = 40_000_000


class ImageValidationError(Exception):
    """Raised when an uploaded file fails format, size, or Pillow integrity checks."""

    def __init__(
        self,
        message: str,
        status_code: int = 400,
        error_code: str = "INVALID_IMAGE",
        detail: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_code = error_code
        self.detail = detail


@dataclass
class ValidatedImageData:
    image: Image.Image
    metadata: ImageMetadata


async def validate_and_preprocess_image(file: UploadFile) -> ValidatedImageData:
    """
    Validate an uploaded multipart image file and preprocess it into an upright RGB Pillow Image.
    Rejects empty files, unsupported MIME types/extensions, oversized uploads, tiny images,
    and corrupted or disguised image payloads.
    """
    if file is None or not file.filename:
        raise ImageValidationError(
            message="No image file was provided.",
            status_code=400,
            error_code="MISSING_FILE",
        )

    filename = Path(file.filename).name
    extension = Path(filename).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise ImageValidationError(
            message=f"Unsupported file extension '{extension or 'none'}'. Allowed: .jpg, .jpeg, .png, .webp.",
            status_code=415,
            error_code="UNSUPPORTED_FILE_EXTENSION",
        )

    content_type = (file.content_type or "").lower().strip()
    if content_type and content_type not in ALLOWED_MIME_TYPES:
        raise ImageValidationError(
            message=f"Unsupported MIME type '{content_type}'. Allowed: image/jpeg, image/png, image/webp.",
            status_code=415,
            error_code="UNSUPPORTED_MEDIA_TYPE",
        )

    raw_bytes = await file.read()
    file_size = len(raw_bytes)
    if file_size == 0:
        raise ImageValidationError(
            message="Uploaded image file is empty.",
            status_code=400,
            error_code="EMPTY_FILE",
        )

    if file_size > MAX_FILE_SIZE_BYTES:
        raise ImageValidationError(
            message=f"Image exceeds the maximum allowed size of {MAX_FILE_SIZE_BYTES // (1024 * 1024)} MB.",
            status_code=413,
            error_code="FILE_TOO_LARGE",
        )

    # Pass 1: Structural integrity verification
    try:
        with Image.open(BytesIO(raw_bytes)) as probe_img:
            detected_format = (probe_img.format or "").upper()
            probe_img.verify()
    except Image.DecompressionBombError as exc:
        raise ImageValidationError(
            message="Image dimensions are dangerously large or malformed.",
            status_code=400,
            error_code="MALFORMED_IMAGE",
            detail=str(exc),
        ) from exc
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise ImageValidationError(
            message="Uploaded file is corrupted or not a valid image.",
            status_code=400,
            error_code="CORRUPTED_IMAGE",
            detail=str(exc),
        ) from exc

    if detected_format not in ALLOWED_PIL_FORMATS:
        raise ImageValidationError(
            message=f"Unsupported image format '{detected_format or 'unknown'}'. Allowed: JPEG, PNG, WEBP.",
            status_code=415,
            error_code="UNSUPPORTED_IMAGE_FORMAT",
        )

    # Pass 2: Full pixel decode, dimension check, EXIF orientation normalization, and RGB conversion
    try:
        with Image.open(BytesIO(raw_bytes)) as decoded_img:
            decoded_img.load()
            normalized_img = ImageOps.exif_transpose(decoded_img)
            width, height = normalized_img.size
            if width < MIN_IMAGE_DIMENSION or height < MIN_IMAGE_DIMENSION:
                raise ImageValidationError(
                    message=(
                        f"Image resolution ({width}x{height}) is too small. "
                        f"Minimum required resolution is {MIN_IMAGE_DIMENSION}x{MIN_IMAGE_DIMENSION} pixels."
                    ),
                    status_code=422,
                    error_code="IMAGE_TOO_SMALL",
                )
            rgb_image = normalized_img.convert("RGB")
    except ImageValidationError:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise ImageValidationError(
            message="Image pixel data is truncated or corrupted.",
            status_code=400,
            error_code="CORRUPTED_IMAGE_DATA",
            detail=str(exc),
        ) from exc

    metadata = ImageMetadata(
        filename=filename,
        content_type=content_type or None,
        detected_format=detected_format,
        width=width,
        height=height,
        color_mode=rgb_image.mode,
        file_size_bytes=file_size,
    )
    return ValidatedImageData(image=rgb_image, metadata=metadata)
