from dataclasses import dataclass
from typing import Literal
import numpy as np
from PIL import Image


QualityStatus = Literal["good", "fair", "poor"]


@dataclass(frozen=True)
class ImageQualityReport:
    """Deterministic image quality diagnostics computed via Pillow + NumPy."""

    quality_status: QualityStatus
    blur_score: float
    brightness_mean: float
    green_vegetation_ratio: float
    is_blurry: bool
    is_too_dark: bool
    is_overexposed: bool
    low_plant_visibility: bool
    warnings: list[str]
    guidance_tips: list[str]


def analyze_image_quality(image: Image.Image) -> ImageQualityReport:
    """
    Assess sharpness (discrete Laplacian variance), exposure/lighting, and visible plant foliage.

    Pure Pillow + NumPy so it works safely with zero extra native dependencies.
    """
    resized = image.convert("RGB")
    resized.thumbnail((320, 320), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32)

    r = arr[:, :, 0]
    g = arr[:, :, 1]
    b = arr[:, :, 2]

    # Rec.601 luminance in [0, 255]
    gray = 0.299 * r + 0.587 * g + 0.114 * b
    brightness_mean = float(np.mean(gray))
    overexposed_fraction = float(np.mean(gray >= 242.0))
    underexposed_fraction = float(np.mean(gray <= 28.0))

    # 3x3 4-neighbor Laplacian kernel on interior pixels
    lap = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    blur_score = float(np.var(lap))

    # Vegetation / chlorotic plant tissue mask (covers healthy green + yellow/brown-tinted crop foliage)
    excess_green = (2.0 * g - r - b) > 10.0
    green_dominant = (g > r * 0.92) & (g > b * 1.04) & (g > 35.0)
    plant_mask = excess_green | green_dominant
    green_ratio = float(np.mean(plant_mask))

    is_blurry = blur_score < 65.0
    is_too_dark = brightness_mean < 48.0 or underexposed_fraction > 0.65
    is_overexposed = brightness_mean > 224.0 or overexposed_fraction > 0.55
    low_plant_visibility = green_ratio < 0.08

    warnings: list[str] = []
    tips: list[str] = []

    if is_blurry:
        warnings.append("image_blurry")
        tips.append("Hold your camera steady and tap to focus clearly on the leaf or plant.")
    if is_too_dark:
        warnings.append("lighting_too_dark")
        tips.append("Move into bright daylight or shade-free outdoor light before capturing.")
    if is_overexposed:
        warnings.append("lighting_overexposed")
        tips.append("Avoid harsh direct flash or strong glare washing out leaf texture.")
    if low_plant_visibility:
        warnings.append("low_plant_visibility")
        tips.append("Fill the frame with the affected leaves and whole plant stem against a simple background.")

    if len(warnings) >= 2 or (is_blurry and is_too_dark):
        status: QualityStatus = "poor"
    elif warnings:
        status = "fair"
    else:
        status = "good"

    return ImageQualityReport(
        quality_status=status,
        blur_score=round(blur_score, 2),
        brightness_mean=round(brightness_mean, 2),
        green_vegetation_ratio=round(green_ratio, 4),
        is_blurry=is_blurry,
        is_too_dark=is_too_dark,
        is_overexposed=is_overexposed,
        low_plant_visibility=low_plant_visibility,
        warnings=warnings,
        guidance_tips=tips,
    )
