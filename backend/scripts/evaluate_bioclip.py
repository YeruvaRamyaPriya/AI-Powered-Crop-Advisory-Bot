"""
Offline evaluation script for KrishiMitra AI BioCLIP plant species identification.

Expected dataset directory layout:
    dataset_dir/
        Tomato/
            img1.jpg
            img2.png
        Papaya/
            img1.jpg
        out_of_catalog/   # Optional folder of weeds, ornamentals, or non-plant images
            weed1.jpg

Usage:
    python -m scripts.evaluate_bioclip --dataset-dir path/to/labeled_dataset --plant-part whole_plant
"""

import argparse
import asyncio
from collections import defaultdict
import csv
from io import BytesIO
import json
from pathlib import Path
import statistics
from typing import Any

from starlette.datastructures import Headers, UploadFile

from app.ai_models.plant_classifier import BioCLIPPlantClassifier, load_crop_catalog
from app.schemas.plant_schema import PlantPartHint
from app.services.plant_identification_service import PlantIdentificationService

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
MIME_BY_EXT = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}
OUT_OF_CATALOG_FOLDER_NAMES = {"out_of_catalog", "_out_of_catalog", "ooc", "negative"}


def _quantile(sorted_vals: list[float], q: float) -> float | None:
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return round(sorted_vals[0], 4)
    idx = q * (len(sorted_vals) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = idx - lo
    return round(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac, 4)


def summarize_distribution(values: list[float]) -> dict[str, Any]:
    if not values:
        return {
            "count": 0,
            "min": None,
            "p10": None,
            "median": None,
            "mean": None,
            "p90": None,
            "max": None,
        }
    ordered = sorted(values)
    return {
        "count": len(ordered),
        "min": round(ordered[0], 4),
        "p10": _quantile(ordered, 0.10),
        "median": round(statistics.median(ordered), 4),
        "mean": round(statistics.fmean(ordered), 4),
        "p90": _quantile(ordered, 0.90),
        "max": round(ordered[-1], 4),
    }


CSV_FIELDNAMES = [
    "image_filename",
    "actual_crop",
    "predicted_crop",
    "top2_crop",
    "top3_crop",
    "top1_similarity",
    "top2_similarity",
    "similarity_margin",
    "relative_softmax_score",
    "negative_anchor_score",
    "matched_negative_anchor",
    "acceptance_status",
    "rejection_reason",
    "classification_result",
    "top3_correct",
]


def write_per_image_csv(records: list[dict[str, Any]], output_csv: Path) -> None:
    """Write per-image evaluation diagnostics (both in-catalog and out-of-catalog) to CSV."""
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDNAMES)
        writer.writeheader()
        for row in records:
            writer.writerow({key: row.get(key, "") for key in CSV_FIELDNAMES})


def _extract_per_image_record(
    img_path: Path,
    actual_crop: str,
    is_ooc: bool,
    response: Any,
) -> dict[str, Any]:
    scoring = response.scoring_details
    pred_name = response.predicted_plant.plant_name if response.predicted_plant else "NONE"
    alt_names = [alt.plant_name for alt in response.alternative_predictions]
    top2_name = alt_names[0] if len(alt_names) > 0 else ""
    top3_name = alt_names[1] if len(alt_names) > 1 else ""
    top3_names = [pred_name] + alt_names

    accepted = response.status == "identified"
    acceptance_status = "accepted" if accepted else "rejected"
    rejection_reason = ";".join(response.uncertainty_reasons) if response.uncertainty_reasons else ""

    if is_ooc:
        classification_result = (
            "incorrect (out_of_catalog false accept)" if accepted else "out_of_catalog rejected"
        )
        top3_correct: str = "n/a"
    else:
        is_top1 = pred_name == actual_crop
        is_top3 = actual_crop in top3_names
        classification_result = "correct" if is_top1 else "incorrect"
        top3_correct = str(is_top3).lower()

    def _fmt(val: float | None) -> float | str:
        return val if val is not None else ""

    return {
        "image_filename": img_path.name,
        "actual_crop": actual_crop,
        "predicted_crop": pred_name,
        "top2_crop": top2_name,
        "top3_crop": top3_name,
        "top1_similarity": _fmt(scoring.top1_similarity if scoring else None),
        "top2_similarity": _fmt(scoring.top2_similarity if scoring else None),
        "similarity_margin": _fmt(scoring.similarity_margin if scoring else None),
        "relative_softmax_score": _fmt(scoring.relative_softmax_score if scoring else None),
        "negative_anchor_score": _fmt(
            scoring.max_negative_anchor_similarity if scoring else None
        ),
        "matched_negative_anchor": (
            scoring.matched_negative_anchor
            if scoring and scoring.matched_negative_anchor is not None
            else ""
        ),
        "acceptance_status": acceptance_status,
        "rejection_reason": rejection_reason,
        "classification_result": classification_result,
        "top3_correct": top3_correct,
    }


def _normalize_label(folder_name: str, catalog_lookup: dict[str, str]) -> str | None:
    key = folder_name.strip().lower().replace("_", " ")
    return catalog_lookup.get(key)


async def evaluate_dataset(
    dataset_dir: Path,
    service: PlantIdentificationService,
    plant_part: PlantPartHint = "unknown",
    output_csv: Path | None = None,
) -> dict[str, Any]:
    if not dataset_dir.exists() or not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {dataset_dir}")

    catalog = load_crop_catalog()
    catalog_lookup: dict[str, str] = {}
    for entry in catalog:
        catalog_lookup[entry.plant_name.lower()] = entry.plant_name
        catalog_lookup[entry.scientific_name.lower()] = entry.plant_name
        for alias in entry.aliases:
            catalog_lookup[alias.lower()] = entry.plant_name

    in_catalog_total = 0
    top1_correct = 0
    top3_correct = 0
    accepted_in_catalog = 0
    accepted_correct = 0
    accepted_wrong_species = 0
    rejected_in_catalog = 0
    rejected_though_top1_correct = 0

    ooc_total = 0
    ooc_false_accepts = 0

    confusion_matrix: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    per_crop_stats: dict[str, dict[str, int]] = defaultdict(
        lambda: {"total": 0, "top1_correct": 0, "top3_correct": 0, "accepted": 0}
    )
    all_margins: list[float] = []
    correct_margins: list[float] = []
    incorrect_margins: list[float] = []
    skipped_files: list[dict[str, str]] = []
    per_image_records: list[dict[str, Any]] = []

    for sub_dir in sorted(p for p in dataset_dir.iterdir() if p.is_dir()):
        folder_lower = sub_dir.name.strip().lower()
        is_ooc = folder_lower in OUT_OF_CATALOG_FOLDER_NAMES
        canonical_label = None if is_ooc else _normalize_label(sub_dir.name, catalog_lookup)

        if not is_ooc and canonical_label is None:
            continue

        image_files = sorted(
            p for p in sub_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        for img_path in image_files:
            raw_bytes = img_path.read_bytes()
            mime = MIME_BY_EXT.get(img_path.suffix.lower(), "image/jpeg")
            upload = UploadFile(
                file=BytesIO(raw_bytes),
                filename=img_path.name,
                headers=Headers({"content-type": mime}),
            )
            try:
                response = await service.identify_plant(upload, plant_part=plant_part, top_k=3)
            except Exception as exc:
                skipped_files.append({"file": str(img_path), "error": str(exc)})
                continue

            actual_crop = "out_of_catalog" if is_ooc else str(canonical_label)
            per_image_records.append(
                _extract_per_image_record(
                    img_path=img_path,
                    actual_crop=actual_crop,
                    is_ooc=is_ooc,
                    response=response,
                )
            )

            if is_ooc:
                ooc_total += 1
                if response.status == "identified":
                    ooc_false_accepts += 1
                continue

            assert canonical_label is not None
            in_catalog_total += 1
            per_crop_stats[canonical_label]["total"] += 1

            pred_name = response.predicted_plant.plant_name if response.predicted_plant else "NONE"
            top3_names = [pred_name] + [alt.plant_name for alt in response.alternative_predictions]

            is_top1 = pred_name == canonical_label
            is_top3 = canonical_label in top3_names
            confusion_matrix[canonical_label][pred_name] += 1

            if is_top1:
                top1_correct += 1
                per_crop_stats[canonical_label]["top1_correct"] += 1
            if is_top3:
                top3_correct += 1
                per_crop_stats[canonical_label]["top3_correct"] += 1

            margin = response.scoring_details.similarity_margin if response.scoring_details else None
            if margin is not None:
                all_margins.append(margin)
                if is_top1:
                    correct_margins.append(margin)
                else:
                    incorrect_margins.append(margin)

            if response.status == "identified":
                accepted_in_catalog += 1
                per_crop_stats[canonical_label]["accepted"] += 1
                if is_top1:
                    accepted_correct += 1
                else:
                    accepted_wrong_species += 1
            else:
                rejected_in_catalog += 1
                if is_top1:
                    rejected_though_top1_correct += 1

    misclassified_total = in_catalog_total - top1_correct
    total_false_accepts = accepted_wrong_species + ooc_false_accepts
    total_negative_cases = misclassified_total + ooc_total

    if output_csv is not None:
        write_per_image_csv(per_image_records, output_csv)

    return {
        "dataset_dir": str(dataset_dir),
        "plant_part": plant_part,
        "thresholds": service.get_thresholds().model_dump(),
        "counts": {
            "in_catalog_images": in_catalog_total,
            "out_of_catalog_images": ooc_total,
            "skipped_invalid_images": len(skipped_files),
        },
        "metrics": {
            "top1_accuracy": round(top1_correct / in_catalog_total, 4) if in_catalog_total else None,
            "top3_accuracy": round(top3_correct / in_catalog_total, 4) if in_catalog_total else None,
            "accepted_in_catalog_count": accepted_in_catalog,
            "accepted_top1_precision": (
                round(accepted_correct / accepted_in_catalog, 4)
                if accepted_in_catalog
                else None
            ),
            "false_acceptance_rate_wrong_species": (
                round(accepted_wrong_species / misclassified_total, 4)
                if misclassified_total
                else 0.0
            ),
            "false_acceptance_rate_out_of_catalog": (
                round(ooc_false_accepts / ooc_total, 4) if ooc_total else None
            ),
            "overall_false_acceptance_rate": (
                round(total_false_accepts / total_negative_cases, 4)
                if total_negative_cases
                else 0.0
            ),
            "false_rejection_rate_overall": (
                round(rejected_in_catalog / in_catalog_total, 4) if in_catalog_total else None
            ),
            "false_rejection_rate_among_top1_correct": (
                round(rejected_though_top1_correct / top1_correct, 4) if top1_correct else None
            ),
        },
        "similarity_margin_distribution": {
            "all_in_catalog": summarize_distribution(all_margins),
            "top1_correct": summarize_distribution(correct_margins),
            "top1_incorrect": summarize_distribution(incorrect_margins),
        },
        "per_crop_breakdown": {
            crop: {
                **stats,
                "top1_accuracy": round(stats["top1_correct"] / stats["total"], 4)
                if stats["total"]
                else None,
            }
            for crop, stats in sorted(per_crop_stats.items())
        },
        "confusion_matrix": {
            actual: dict(preds) for actual, preds in sorted(confusion_matrix.items())
        },
        "skipped_files": skipped_files,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate KrishiMitra BioCLIP plant identification on labeled crop photographs."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        required=True,
        help="Path to labeled folder structure (<dataset_dir>/<PlantName>/*.jpg)",
    )
    parser.add_argument(
        "--plant-part",
        default="unknown",
        choices=["unknown", "whole_plant", "leaf", "flower", "fruit", "stem"],
        help="Plant part prompt mode to evaluate.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to save full evaluation JSON report.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=None,
        help="Optional path to save per-image evaluation diagnostics CSV.",
    )
    args = parser.parse_args()

    classifier = BioCLIPPlantClassifier()
    if not classifier.load():
        raise RuntimeError(classifier.load_error or "Failed to load BioCLIP model.")

    service = PlantIdentificationService(classifier=classifier)
    report = asyncio.run(
        evaluate_dataset(
            dataset_dir=args.dataset_dir,
            service=service,
            plant_part=args.plant_part,
            output_csv=args.output_csv,
        )
    )

    print(json.dumps(report, indent=2))
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
