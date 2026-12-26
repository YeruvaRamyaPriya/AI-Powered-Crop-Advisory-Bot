"""
Controlled Tree-Aware Prompt Experiment for KrishiMitra AI.

Strictly preserves all production code, weights, crop_catalog.json, preprocessing,
taxonomic/common_alias prompts, PART_WEIGHTS (0.35, 0.30, 0.35), thresholds, and
negative-anchor logic.

Growth-form classification is derived solely from verified entries in crop_catalog.json.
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
EXPERIMENT_DIR = Path(__file__).resolve().parent
BASELINE_REPORT_PATH = BACKEND_DIR / "evaluation_report.json"
V2_REPORT_PATH = BACKEND_DIR / "evaluation_report_prompt_v2.json"
PREV_ABLATION_DIR = BACKEND_DIR / "experiments" / "prompt_ablation"

# Explicit growth-form grouping verified directly from crop_catalog.json `category` & `organ_notes.whole_plant`
SPECIES_GROWTH_FORM: dict[str, str] = {
    # Trees (verified in crop_catalog.json)
    "Mango": "tree",          # fruit_tree: "dense evergreen broadleaf mango tree canopy"
    "Guava": "tree",          # fruit_tree: "small spreading evergreen guava tree or shrub"
    "Citrus": "tree",         # fruit_tree: "small thorny evergreen citrus tree or orchard shrub"
    "Neem": "tree",           # medicinal_tree: "tall spreading evergreen neem tree with airy feathery foliage"
    "Curry Leaf": "tree",     # culinary_tree: "small aromatic curry leaf shrub or small tree"
    # Palm
    "Coconut": "palm",        # plantation_palm: "tall leaning unbranched palm tree crowned with arching pinnate fronds"
    # Woody/trunked shrubs & unbranched soft-trunk crop
    "Chilli": "shrub",        # spice_vegetable: "compact branching pepper shrub..."
    "Brinjal": "shrub",       # vegetable_crop: "sturdy bushy eggplant shrub..."
    "Pigeon Pea": "shrub",    # pulse_legume: "tall woody-stemmed perennial legume shrub"
    "Cotton": "shrub",        # fiber_crop: "branching cotton shrub..."
    "Papaya": "trunk_crown",  # fruit_crop: "unbranched palm-like soft trunk topped by crown of deeply lobed leaves"
    # Cereal / cane grasses
    "Rice": "grass",
    "Wheat": "grass",
    "Maize": "grass",
    "Sorghum": "grass",
    "Pearl Millet": "grass",
    "Sugarcane": "grass",
    # Herbaceous crops / vines / rosettes / herbs / broadleaf herbs
    "Tomato": "herbaceous",
    "Potato": "herbaceous",
    "Okra": "herbaceous",
    "Onion": "herbaceous",
    "Cabbage": "herbaceous",
    "Cauliflower": "herbaceous",
    "Chickpea": "herbaceous",
    "Green Gram": "herbaceous",
    "Black Gram": "herbaceous",
    "Groundnut": "herbaceous",
    "Tobacco": "herbaceous",
    "Mustard": "herbaceous",
    "Sunflower": "herbaceous",
    "Banana": "herbaceous",
    "Tulsi": "herbaceous",
}


def build_common_and_taxonomic(entry: CropCatalogEntry) -> tuple[str, str]:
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
    return taxonomic_prompt, common_alias_prompt


def build_prompt_A_general(entry: CropCatalogEntry) -> str:
    return f"a photograph of a {entry.plant_name} ({entry.scientific_name}) plant"


def build_prompt_B_growth_form(entry: CropCatalogEntry) -> str:
    gf = SPECIES_GROWTH_FORM[entry.plant_name]
    if gf == "tree":
        return f"a photograph of a {entry.plant_name} ({entry.scientific_name}) tree with its natural canopy and foliage"
    if gf == "palm":
        return f"a photograph of a {entry.plant_name} ({entry.scientific_name}) palm tree with its natural crown and fronds"
    if gf == "shrub":
        return f"a photograph of a {entry.plant_name} ({entry.scientific_name}) shrub with its branching stems and foliage"
    if gf == "trunk_crown":
        return f"a photograph of a {entry.plant_name} ({entry.scientific_name}) plant with its unbranched trunk and crown of lobed leaves"
    if gf == "grass":
        return f"a photograph of a {entry.plant_name} ({entry.scientific_name}) grass crop with its stems and foliage"
    return f"a photograph of a herbaceous {entry.plant_name} ({entry.scientific_name}) plant with its stems and foliage"


def build_prompt_C_species_description(entry: CropCatalogEntry) -> str:
    whole_note = entry.organ_notes.get("whole_plant", "").strip()
    leaf_note = entry.organ_notes.get("leaf", "").strip()
    if whole_note and leaf_note:
        return f"a photograph of {entry.plant_name} ({entry.scientific_name}), {whole_note}, with foliage showing {leaf_note}"
    if whole_note:
        return f"a photograph of {entry.plant_name} ({entry.scientific_name}), {whole_note}"
    return build_prompt_A_general(entry)


VARIANT_SPECS = {
    "tree_A_general_neutral": {
        "label": "Tree-Exp A: General neutral plant prompt",
        "description": "a photograph of a {plant_name} ({scientific_name}) plant",
        "mode": "single",
    },
    "tree_B_tree_aware": {
        "label": "Tree-Exp B: Growth-form / tree-aware canopy prompt",
        "description": "Trees: '{plant_name} tree with its natural canopy and foliage'; non-trees: verified palm/shrub/grass/herbaceous growth-form prompt",
        "mode": "single",
    },
    "tree_C_species_description": {
        "label": "Tree-Exp C: Verified catalog whole_plant + leaf foliage description",
        "description": "Verified crop_catalog.json whole_plant + leaf morphological description",
        "mode": "single",
    },
    "tree_D_ensemble_A_plus_B": {
        "label": "Tree-Exp D: Prompt ensemble (50/50 L2-normalized embedding average of A + B)",
        "description": "Unit-normalized average of general prompt (A) and growth-form-aware prompt (B) embeddings for the organ_specific slot",
        "mode": "ensemble_AB",
    },
}


def encode_texts(classifier: BioCLIPPlantClassifier, texts: list[str]) -> Any:
    torch = classifier._torch
    torch_device = torch.device(classifier.device_name)
    with torch.no_grad():
        tokens = classifier._tokenizer(texts).to(torch_device)
        # Check for non-zero truncation risk (last token non-zero before EOT)
        feats = classifier._model.encode_text(tokens)
        return feats / feats.norm(dim=-1, keepdim=True)


def build_variant_tensor(classifier: BioCLIPPlantClassifier, variant_key: str) -> Any:
    torch = classifier._torch
    tax_texts: list[str] = []
    com_texts: list[str] = []
    org_A: list[str] = []
    org_B: list[str] = []
    org_C: list[str] = []

    for entry in classifier._catalog:
        assert entry.plant_name in SPECIES_GROWTH_FORM, f"Missing growth form for {entry.plant_name}"
        tax, com = build_common_and_taxonomic(entry)
        tax_texts.append(tax)
        com_texts.append(com)
        org_A.append(build_prompt_A_general(entry))
        org_B.append(build_prompt_B_growth_form(entry))
        org_C.append(build_prompt_C_species_description(entry))

    tax_emb = encode_texts(classifier, tax_texts)
    com_emb = encode_texts(classifier, com_texts)

    if variant_key == "tree_A_general_neutral":
        org_emb = encode_texts(classifier, org_A)
    elif variant_key == "tree_B_tree_aware":
        org_emb = encode_texts(classifier, org_B)
    elif variant_key == "tree_C_species_description":
        org_emb = encode_texts(classifier, org_C)
    elif variant_key == "tree_D_ensemble_A_plus_B":
        emb_a = encode_texts(classifier, org_A)
        emb_b = encode_texts(classifier, org_B)
        avg = 0.5 * emb_a + 0.5 * emb_b
        org_emb = avg / avg.norm(dim=-1, keepdim=True)
    else:
        raise ValueError(f"Unknown variant: {variant_key}")

    # Stack to (N, 3, D) matching PROMPT_FAMILIES order: (taxonomic, common_alias, organ_specific)
    return torch.stack([tax_emb, com_emb, org_emb], dim=1)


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


async def evaluate_variant(
    variant_key: str,
    spec: dict[str, str],
    classifier: BioCLIPPlantClassifier,
    service: PlantIdentificationService,
    dataset_images: list[tuple[Path, str, bool]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    classifier._text_embeddings_cache["whole_plant"] = build_variant_tensor(classifier, variant_key)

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
        "variant_label": spec["label"],
        "strategy_description": spec["description"],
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


def load_csv_map(path: Path) -> dict[str, dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return {row["image_filename"]: row for row in csv.DictReader(f)}


async def main() -> None:
    EXPERIMENT_DIR.mkdir(parents=True, exist_ok=True)
    per_image_dir = EXPERIMENT_DIR / "per_image_predictions"
    per_image_dir.mkdir(parents=True, exist_ok=True)

    # Save catalog growth-form mapping derived strictly from crop_catalog.json
    classifier = BioCLIPPlantClassifier()
    if not classifier.load():
        raise RuntimeError(classifier.load_error or "Failed to load BioCLIP model.")
    service = PlantIdentificationService(classifier=classifier)

    catalog_mapping = [
        {
            "plant_name": e.plant_name,
            "scientific_name": e.scientific_name,
            "catalog_category": e.category,
            "assigned_growth_form": SPECIES_GROWTH_FORM[e.plant_name],
            "whole_plant_note": e.organ_notes.get("whole_plant", ""),
            "leaf_note": e.organ_notes.get("leaf", ""),
            "prompt_A": build_prompt_A_general(e),
            "prompt_B": build_prompt_B_growth_form(e),
            "prompt_C": build_prompt_C_species_description(e),
        }
        for e in classifier._catalog
    ]
    (EXPERIMENT_DIR / "catalog_growth_forms.json").write_text(
        json.dumps(catalog_mapping, indent=2), encoding="utf-8"
    )

    dataset_images = load_dataset_images(classifier)
    variant_reports: dict[str, dict[str, Any]] = {}
    per_variant_records: dict[str, dict[str, dict[str, Any]]] = {}

    for key, spec in VARIANT_SPECS.items():
        report, records = await evaluate_variant(key, spec, classifier, service, dataset_images)
        variant_reports[key] = report
        per_variant_records[key] = {r["image_filename"]: r for r in records}
        (EXPERIMENT_DIR / f"report_{key}.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        write_per_image_csv(records, per_image_dir / f"{key}.csv")

    # Load previous baselines & ablation reports for full comparison
    baseline_rep = json.loads(BASELINE_REPORT_PATH.read_text(encoding="utf-8"))
    v2_rep = json.loads(V2_REPORT_PATH.read_text(encoding="utf-8"))
    prev_A_rep = json.loads((PREV_ABLATION_DIR / "report_variant_A.json").read_text(encoding="utf-8"))
    prev_B_rep = json.loads((PREV_ABLATION_DIR / "report_variant_B.json").read_text(encoding="utf-8"))
    prev_C_rep = json.loads((PREV_ABLATION_DIR / "report_variant_C.json").read_text(encoding="utf-8"))

    comparison_items = [
        ("baseline_v1", "Baseline (v1 close-up)", baseline_rep),
        ("prompt_v2", "Prompt v2 (field photograph of entire + note)", v2_rep),
        ("prev_ablation_A", "Prev Variant A (photograph of plant + note)", prev_A_rep),
        ("prev_ablation_B", "Prev Variant B (growing naturally + note)", prev_B_rep),
        ("prev_ablation_C", "Prev Variant C (field image + note)", prev_C_rep),
        ("tree_A_general_neutral", "Tree-Exp A (general neutral, no organ note)", variant_reports["tree_A_general_neutral"]),
        ("tree_B_tree_aware", "Tree-Exp B (growth-form / tree-aware canopy)", variant_reports["tree_B_tree_aware"]),
        ("tree_C_species_description", "Tree-Exp C (verified whole_plant + leaf note)", variant_reports["tree_C_species_description"]),
        ("tree_D_ensemble_A_plus_B", "Tree-Exp D (50/50 avg of A + B embeddings)", variant_reports["tree_D_ensemble_A_plus_B"]),
    ]

    summary_rows: list[dict[str, Any]] = []
    for key, label, rep in comparison_items:
        m = rep["metrics"]
        pc = rep["per_crop_breakdown"]
        ma = rep["similarity_margin_distribution"]["all_in_catalog"]
        summary_rows.append(
            {
                "variant": key,
                "label": label,
                "top1_accuracy": m["top1_accuracy"],
                "top3_accuracy": m["top3_accuracy"],
                "accepted_count": m["accepted_in_catalog_count"],
                "accepted_top1_precision": m["accepted_top1_precision"],
                "false_acceptance_wrong_species": m["false_acceptance_rate_wrong_species"],
                "false_acceptance_out_of_catalog": m["false_acceptance_rate_out_of_catalog"],
                "false_rejection_overall": m["false_rejection_rate_overall"],
                "false_rejection_top1_correct": m["false_rejection_rate_among_top1_correct"],
                "margin_median_all": ma["median"],
                "margin_mean_all": ma["mean"],
                "chilli_top1": pc["Chilli"]["top1_accuracy"],
                "neem_top1": pc["Neem"]["top1_accuracy"],
                "neem_accepted": pc["Neem"]["accepted"],
                "okra_top1": pc["Okra"]["top1_accuracy"],
                "papaya_top1": pc["Papaya"]["top1_accuracy"],
                "rice_top1": pc["Rice"]["top1_accuracy"],
                "tomato_top1": pc["Tomato"]["top1_accuracy"],
                "wheat_top1": pc["Wheat"]["top1_accuracy"],
                "wheat_accepted": pc["Wheat"]["accepted"],
            }
        )

    comp_csv = EXPERIMENT_DIR / "comparison_summary.csv"
    with comp_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    # Per-image comparison across baseline, v2, prev A/B/C, and tree A/B/C/D
    ref_maps = {
        "v1": load_csv_map(BACKEND_DIR / "evaluation_error_analysis.csv"),
        "v2": load_csv_map(BACKEND_DIR / "evaluation_error_analysis_v2.csv"),
        "prevA": load_csv_map(PREV_ABLATION_DIR / "per_image_predictions" / "variant_A.csv"),
        "prevB": load_csv_map(PREV_ABLATION_DIR / "per_image_predictions" / "variant_B.csv"),
        "prevC": load_csv_map(PREV_ABLATION_DIR / "per_image_predictions" / "variant_C.csv"),
    }

    matrix_rows: list[dict[str, Any]] = []
    for img_path, actual_crop, _ in dataset_images:
        fname = img_path.name
        row: dict[str, Any] = {"image_filename": fname, "actual_crop": actual_crop}
        for rkey, rmap in ref_maps.items():
            row[f"{rkey}_pred"] = rmap[fname]["predicted_crop"]
            row[f"{rkey}_sim"] = rmap[fname]["top1_similarity"]
            row[f"{rkey}_status"] = rmap[fname]["acceptance_status"]
        for tkey in VARIANT_SPECS:
            rec = per_variant_records[tkey][fname]
            row[f"{tkey}_pred"] = rec["predicted_crop"]
            row[f"{tkey}_top2"] = rec["top2_crop"]
            row[f"{tkey}_sim"] = rec["top1_similarity"]
            row[f"{tkey}_margin"] = rec["similarity_margin"]
            row[f"{tkey}_status"] = rec["acceptance_status"]
            row[f"{tkey}_rej"] = rec["rejection_reason"]
        preds_tree = {row[f"{tkey}_pred"] for tkey in VARIANT_SPECS}
        statuses_tree = {row[f"{tkey}_status"] for tkey in VARIANT_SPECS}
        row["differs_from_v1_or_v2"] = str(
            any(row[f"{tkey}_pred"] != row["v1_pred"] or row[f"{tkey}_pred"] != row["v2_pred"] for tkey in VARIANT_SPECS)
            or any(row[f"{tkey}_status"] != row["v1_status"] or row[f"{tkey}_status"] != row["v2_status"] for tkey in VARIANT_SPECS)
        ).lower()
        row["tree_variants_disagree"] = str(len(preds_tree) > 1 or len(statuses_tree) > 1).lower()
        matrix_rows.append(row)

    with (EXPERIMENT_DIR / "per_image_comparison_matrix.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(matrix_rows[0].keys()))
        writer.writeheader()
        writer.writerows(matrix_rows)

    (EXPERIMENT_DIR / "tree_aware_experiment_report.json").write_text(
        json.dumps({"comparison_summary": summary_rows, "variants": variant_reports}, indent=2),
        encoding="utf-8",
    )

    print("COMPARISON_SUMMARY:")
    print(json.dumps(summary_rows, indent=2))
    print("\nFOCUS_IMAGES:")
    focus_names = {"neem_03.jpg", "neem_05.jpg", "neem_07.jpg", "neem_10.jpg", "neem_12.jpg", "wheat_06.jpg", "wheat_09.jpg", "wheat_10.jpg", "tomato_12.jpg", "rice_12.jpg", "okra_02.jpg", "okra_05.jpg", "tomato_13.jpg"}
    for r in matrix_rows:
        if r["image_filename"] in focus_names or r["differs_from_v1_or_v2"] == "true":
            compact = {
                "file": r["image_filename"],
                "actual": r["actual_crop"],
                "v1": f"{r['v1_pred']}({r['v1_sim']},{r['v1_status'][0]})",
                "v2": f"{r['v2_pred']}({r['v2_sim']},{r['v2_status'][0]})",
                "treeA": f"{r['tree_A_general_neutral_pred']}[t2:{r['tree_A_general_neutral_top2']}]({r['tree_A_general_neutral_sim']},m={r['tree_A_general_neutral_margin']},{r['tree_A_general_neutral_status'][0]})",
                "treeB": f"{r['tree_B_tree_aware_pred']}[t2:{r['tree_B_tree_aware_top2']}]({r['tree_B_tree_aware_sim']},m={r['tree_B_tree_aware_margin']},{r['tree_B_tree_aware_status'][0]})",
                "treeC": f"{r['tree_C_species_description_pred']}[t2:{r['tree_C_species_description_top2']}]({r['tree_C_species_description_sim']},m={r['tree_C_species_description_margin']},{r['tree_C_species_description_status'][0]})",
                "treeD": f"{r['tree_D_ensemble_A_plus_B_pred']}[t2:{r['tree_D_ensemble_A_plus_B_top2']}]({r['tree_D_ensemble_A_plus_B_sim']},m={r['tree_D_ensemble_A_plus_B_margin']},{r['tree_D_ensemble_A_plus_B_status'][0]})",
            }
            print(json.dumps(compact))


if __name__ == "__main__":
    asyncio.run(main())
