"""
Controlled whole-plant organ_specific prompt ablation experiment for KrishiMitra AI.

Preserves all production code, weights, preprocessing, prompt weights, crop_catalog.json,
negative anchors, and PlantIdentificationService thresholds verbatim. Only varies the
whole_plant `organ_specific` base template in memory.
"""

import asyncio
from collections import defaultdict
import csv
from io import BytesIO
import json
from pathlib import Path
import sys
from typing import Any

from starlette.datastructures import Headers, UploadFile

BACKEND_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BACKEND_DIR))

from app.ai_models.plant_classifier import (
    BioCLIPPlantClassifier,
    CropCatalogEntry,
    PROMPT_FAMILIES,
)
from app.services.plant_identification_service import PlantIdentificationService
from scripts.evaluate_bioclip import (
    IMAGE_EXTENSIONS,
    MIME_BY_EXT,
    OUT_OF_CATALOG_FOLDER_NAMES,
    _extract_per_image_record,
    _normalize_label,
    summarize_distribution,
    write_per_image_csv,
)

DATASET_DIR = BACKEND_DIR / "dataset" / "labeled_dataset"
BASELINE_REPORT_PATH = BACKEND_DIR / "evaluation_report.json"
V2_REPORT_PATH = BACKEND_DIR / "evaluation_report_prompt_v2.json"
EXPERIMENT_DIR = Path(__file__).resolve().parent

PROMPT_VARIANTS: dict[str, dict[str, str]] = {
    "variant_A": {
        "label": "Variant A",
        "template": "a photograph of a {plant_name} ({scientific_name}) plant",
        "prompt_text": "a photograph of a {plant_name} plant",
    },
    "variant_B": {
        "label": "Variant B",
        "template": "a photograph of a {plant_name} ({scientific_name}) plant growing naturally",
        "prompt_text": "a photograph of a {plant_name} plant growing naturally",
    },
    "variant_C": {
        "label": "Variant C",
        "template": "a field image showing a {plant_name} ({scientific_name}) plant",
        "prompt_text": "a field image showing a {plant_name} plant",
    },
    "variant_D": {
        "label": "Variant D",
        "template": "a photograph of the whole {plant_name} ({scientific_name}) plant in its natural growing environment",
        "prompt_text": "a photograph of the whole {plant_name} plant in its natural growing environment",
    },
    "variant_E_prompt_v2": {
        "label": "Variant E (Prompt v2)",
        "template": "a field photograph of the entire {plant_name} ({scientific_name}) plant",
        "prompt_text": "a field photograph of the entire {plant_name} plant",
    },
}


def build_variant_prompts(entry: CropCatalogEntry, base_template: str) -> dict[str, str]:
    """Keep taxonomic and common_alias identical to production; swap only organ_specific whole_plant base."""
    taxonomic_prompt = f"{entry.taxonomic_lineage}, {entry.plant_name}"
    alias_str = ", ".join(entry.aliases[:3])
    if alias_str:
        common_alias_prompt = (
            f"a photograph of {entry.plant_name}, also known as {alias_str}, "
            f"scientific name {entry.scientific_name}"
        )
    else:
        common_alias_prompt = (
            f"a photograph of {entry.plant_name}, scientific name {entry.scientific_name}"
        )

    base_organ_prompt = base_template.format(
        plant_name=entry.plant_name,
        scientific_name=entry.scientific_name,
    )
    organ_note = entry.organ_notes.get("whole_plant", "")
    organ_prompt = f"{base_organ_prompt}, {organ_note}" if organ_note else base_organ_prompt
    return {
        "taxonomic": taxonomic_prompt,
        "common_alias": common_alias_prompt,
        "organ_specific": organ_prompt,
    }


def encode_variant_text_embeddings(
    classifier: BioCLIPPlantClassifier,
    base_template: str,
) -> Any:
    torch = classifier._torch
    torch_device = torch.device(classifier.device_name)
    all_texts: list[str] = []
    for entry in classifier._catalog:
        prompt_map = build_variant_prompts(entry, base_template)
        for family in PROMPT_FAMILIES:
            all_texts.append(prompt_map[family])

    with torch.no_grad():
        tokens = classifier._tokenizer(all_texts).to(torch_device)
        feats = classifier._model.encode_text(tokens)
        feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats.view(len(classifier._catalog), len(PROMPT_FAMILIES), -1)


async def evaluate_variant(
    variant_key: str,
    variant_spec: dict[str, str],
    classifier: BioCLIPPlantClassifier,
    service: PlantIdentificationService,
    dataset_images: list[tuple[Path, str, bool]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    classifier._text_embeddings_cache["whole_plant"] = encode_variant_text_embeddings(
        classifier,
        variant_spec["template"],
    )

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
    per_image_records: list[dict[str, Any]] = []

    for img_path, actual_crop, is_ooc in dataset_images:
        raw_bytes = img_path.read_bytes()
        mime = MIME_BY_EXT.get(img_path.suffix.lower(), "image/jpeg")
        upload = UploadFile(
            file=BytesIO(raw_bytes),
            filename=img_path.name,
            headers=Headers({"content-type": mime}),
        )
        response = await service.identify_plant(upload, plant_part="whole_plant", top_k=3)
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

        in_catalog_total += 1
        per_crop_stats[actual_crop]["total"] += 1

        pred_name = response.predicted_plant.plant_name if response.predicted_plant else "NONE"
        top3_names = [pred_name] + [alt.plant_name for alt in response.alternative_predictions]
        is_top1 = pred_name == actual_crop
        is_top3 = actual_crop in top3_names
        confusion_matrix[actual_crop][pred_name] += 1

        if is_top1:
            top1_correct += 1
            per_crop_stats[actual_crop]["top1_correct"] += 1
        if is_top3:
            top3_correct += 1
            per_crop_stats[actual_crop]["top3_correct"] += 1

        margin = response.scoring_details.similarity_margin if response.scoring_details else None
        if margin is not None:
            all_margins.append(margin)
            if is_top1:
                correct_margins.append(margin)
            else:
                incorrect_margins.append(margin)

        if response.status == "identified":
            accepted_in_catalog += 1
            per_crop_stats[actual_crop]["accepted"] += 1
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

    report = {
        "variant_key": variant_key,
        "variant_label": variant_spec["label"],
        "organ_specific_base_template": variant_spec["template"],
        "prompt_text_spec": variant_spec["prompt_text"],
        "dataset_dir": str(DATASET_DIR.relative_to(BACKEND_DIR)),
        "plant_part": "whole_plant",
        "thresholds": service.get_thresholds().model_dump(),
        "counts": {
            "in_catalog_images": in_catalog_total,
            "out_of_catalog_images": ooc_total,
            "skipped_invalid_images": 0,
        },
        "metrics": {
            "top1_accuracy": round(top1_correct / in_catalog_total, 4),
            "top3_accuracy": round(top3_correct / in_catalog_total, 4),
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
            "false_rejection_rate_overall": round(rejected_in_catalog / in_catalog_total, 4),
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
                "top1_accuracy": round(stats["top1_correct"] / stats["total"], 4),
            }
            for crop, stats in sorted(per_crop_stats.items())
        },
        "confusion_matrix": {
            actual: dict(preds) for actual, preds in sorted(confusion_matrix.items())
        },
    }
    return report, per_image_records


def load_dataset_images(classifier: BioCLIPPlantClassifier) -> list[tuple[Path, str, bool]]:
    catalog_lookup: dict[str, str] = {}
    for entry in classifier._catalog:
        catalog_lookup[entry.plant_name.lower()] = entry.plant_name
        catalog_lookup[entry.scientific_name.lower()] = entry.plant_name
        for alias in entry.aliases:
            catalog_lookup[alias.lower()] = entry.plant_name

    items: list[tuple[Path, str, bool]] = []
    for sub_dir in sorted(p for p in DATASET_DIR.iterdir() if p.is_dir()):
        folder_lower = sub_dir.name.strip().lower()
        is_ooc = folder_lower in OUT_OF_CATALOG_FOLDER_NAMES
        canonical_label = None if is_ooc else _normalize_label(sub_dir.name, catalog_lookup)
        if not is_ooc and canonical_label is None:
            continue
        actual_crop = "out_of_catalog" if is_ooc else str(canonical_label)
        for img_path in sorted(
            p for p in sub_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ):
            items.append((img_path, actual_crop, is_ooc))
    return items


async def main() -> None:
    baseline_report = json.loads(BASELINE_REPORT_PATH.read_text(encoding="utf-8"))
    v2_report = json.loads(V2_REPORT_PATH.read_text(encoding="utf-8"))

    classifier = BioCLIPPlantClassifier()
    if not classifier.load():
        raise RuntimeError(classifier.load_error or "Failed to load BioCLIP model.")
    service = PlantIdentificationService(classifier=classifier)

    dataset_images = load_dataset_images(classifier)
    EXPERIMENT_DIR.mkdir(parents=True, exist_ok=True)
    per_image_dir = EXPERIMENT_DIR / "per_image_predictions"
    per_image_dir.mkdir(parents=True, exist_ok=True)

    variant_reports: dict[str, dict[str, Any]] = {}
    per_variant_records: dict[str, dict[str, dict[str, Any]]] = {}

    for key, spec in PROMPT_VARIANTS.items():
        report, records = await evaluate_variant(key, spec, classifier, service, dataset_images)
        variant_reports[key] = report
        per_variant_records[key] = {r["image_filename"]: r for r in records}

        (EXPERIMENT_DIR / f"report_{key}.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        write_per_image_csv(records, per_image_dir / f"{key}.csv")

    # Verify exact parity of Variant E with evaluation_report_prompt_v2.json
    e_rep = variant_reports["variant_E_prompt_v2"]
    parity_e_v2 = (
        e_rep["metrics"] == v2_report["metrics"]
        and e_rep["per_crop_breakdown"] == v2_report["per_crop_breakdown"]
        and e_rep["confusion_matrix"] == v2_report["confusion_matrix"]
        and e_rep["similarity_margin_distribution"] == v2_report["similarity_margin_distribution"]
    )
    print("PARITY_VARIANT_E_WITH_V2:", parity_e_v2)

    # Combined comparison rows (Baseline, v2, and A..E)
    comparison_entries = [
        ("baseline_v1", "Baseline (v1 close-up phrasing)", baseline_report),
        ("variant_A", "Variant A (a photograph of a {plant_name} plant)", variant_reports["variant_A"]),
        ("variant_B", "Variant B (growing naturally)", variant_reports["variant_B"]),
        ("variant_C", "Variant C (field image showing)", variant_reports["variant_C"]),
        ("variant_D", "Variant D (whole plant in natural growing environment)", variant_reports["variant_D"]),
        ("variant_E_prompt_v2", "Variant E / Prompt v2 (field photograph of entire)", variant_reports["variant_E_prompt_v2"]),
    ]

    summary_rows: list[dict[str, Any]] = []
    for k, label, rep in comparison_entries:
        m = rep["metrics"]
        pc = rep["per_crop_breakdown"]
        margins_all = rep["similarity_margin_distribution"]["all_in_catalog"]
        summary_rows.append(
            {
                "variant": k,
                "label": label,
                "top1_accuracy": m["top1_accuracy"],
                "top3_accuracy": m["top3_accuracy"],
                "accepted_count": m["accepted_in_catalog_count"],
                "accepted_top1_precision": m["accepted_top1_precision"],
                "false_acceptance_wrong_species": m["false_acceptance_rate_wrong_species"],
                "false_acceptance_out_of_catalog": m["false_acceptance_rate_out_of_catalog"],
                "false_rejection_overall": m["false_rejection_rate_overall"],
                "false_rejection_top1_correct": m["false_rejection_rate_among_top1_correct"],
                "margin_median_all": margins_all["median"],
                "margin_mean_all": margins_all["mean"],
                "chilli_top1": pc["Chilli"]["top1_accuracy"],
                "neem_top1": pc["Neem"]["top1_accuracy"],
                "okra_top1": pc["Okra"]["top1_accuracy"],
                "papaya_top1": pc["Papaya"]["top1_accuracy"],
                "rice_top1": pc["Rice"]["top1_accuracy"],
                "tomato_top1": pc["Tomato"]["top1_accuracy"],
                "wheat_top1": pc["Wheat"]["top1_accuracy"],
            }
        )

    comp_csv = EXPERIMENT_DIR / "ablation_comparison.csv"
    with comp_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    # Combined per-image prediction matrix across baseline + A..E for diff tracking
    v1_csv = {
        r["image_filename"]: r
        for r in csv.DictReader((BACKEND_DIR / "evaluation_error_analysis.csv").open("r", encoding="utf-8"))
    }
    matrix_rows: list[dict[str, Any]] = []
    for img_path, actual_crop, _ in dataset_images:
        fname = img_path.name
        row: dict[str, Any] = {
            "image_filename": fname,
            "actual_crop": actual_crop,
            "v1_pred": v1_csv[fname]["predicted_crop"],
            "v1_sim": v1_csv[fname]["top1_similarity"],
            "v1_margin": v1_csv[fname]["similarity_margin"],
            "v1_status": v1_csv[fname]["acceptance_status"],
        }
        for key in PROMPT_VARIANTS:
            rec = per_variant_records[key][fname]
            row[f"{key}_pred"] = rec["predicted_crop"]
            row[f"{key}_sim"] = rec["top1_similarity"]
            row[f"{key}_margin"] = rec["similarity_margin"]
            row[f"{key}_status"] = rec["acceptance_status"]
        preds_across_variants = {row["v1_pred"]} | {row[f"{k}_pred"] for k in PROMPT_VARIANTS}
        statuses_across_variants = {row["v1_status"]} | {row[f"{k}_status"] for k in PROMPT_VARIANTS}
        row["any_prediction_changed"] = str(len(preds_across_variants) > 1).lower()
        row["any_status_changed"] = str(len(statuses_across_variants) > 1).lower()
        matrix_rows.append(row)

    matrix_csv = EXPERIMENT_DIR / "per_image_comparison_matrix.csv"
    with matrix_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(matrix_rows[0].keys()))
        writer.writeheader()
        writer.writerows(matrix_rows)

    ablation_report = {
        "experiment": "whole_plant_organ_specific_prompt_ablation",
        "parity_variant_E_matches_evaluation_report_prompt_v2": parity_e_v2,
        "comparison_summary": summary_rows,
        "variants": variant_reports,
    }
    (EXPERIMENT_DIR / "ablation_report.json").write_text(
        json.dumps(ablation_report, indent=2), encoding="utf-8"
    )
    print("COMPARISON_SUMMARY:")
    print(json.dumps(summary_rows, indent=2))
    print("\nIMAGES_WITH_CHANGED_PREDICTION_OR_STATUS:")
    for r in matrix_rows:
        if r["any_prediction_changed"] == "true" or r["any_status_changed"] == "true":
            print(json.dumps(r))


if __name__ == "__main__":
    asyncio.run(main())
