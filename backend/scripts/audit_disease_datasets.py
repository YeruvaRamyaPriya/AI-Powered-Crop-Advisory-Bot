from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

BACKEND_DIR = Path(__file__).resolve().parents[1]
PV_ROOT = BACKEND_DIR / "dataset" / "disease_sources" / "plantvillage_raw" / "raw" / "color"
PD_ROOT = BACKEND_DIR / "dataset" / "disease_sources" / "plantdoc_clean"
ALL_PV_LIST = Path(
    r"C:\Users\Admin\.gemini\antigravity\brain\eb0a7c14-5e6e-4a97-9306-ee6369b9f7f9\scratch\plantvillage_all_raw_files.txt"
)
ALL_PD_LIST = Path(
    r"C:\Users\Admin\.gemini\antigravity\brain\eb0a7c14-5e6e-4a97-9306-ee6369b9f7f9\scratch\plantdoc_all_files.txt"
)

AUDIT_JSON_PATH = BACKEND_DIR / "dataset" / "disease_audit_report.json"
SPLIT_MANIFEST_PATH = BACKEND_DIR / "dataset" / "disease_splits" / "split_manifest.json"
SPLIT_CSV_PATH = BACKEND_DIR / "dataset" / "disease_splits" / "split_manifest.csv"

# Map verified PlantVillage class directories to normalized KrishiMitra canonical crop & disease labels
CLASS_MAPPING: dict[str, dict[str, str | bool]] = {
    "Tomato___Bacterial_spot": {"crop": "Tomato", "disease": "Bacterial Spot", "is_healthy": False},
    "Tomato___Early_blight": {"crop": "Tomato", "disease": "Early Blight", "is_healthy": False},
    "Tomato___Late_blight": {"crop": "Tomato", "disease": "Late Blight", "is_healthy": False},
    "Tomato___Leaf_Mold": {"crop": "Tomato", "disease": "Leaf Mold", "is_healthy": False},
    "Tomato___Septoria_leaf_spot": {"crop": "Tomato", "disease": "Septoria Leaf Spot", "is_healthy": False},
    "Tomato___Spider_mites Two-spotted_spider_mite": {"crop": "Tomato", "disease": "Two-spotted Spider Mites", "is_healthy": False},
    "Tomato___Target_Spot": {"crop": "Tomato", "disease": "Target Spot", "is_healthy": False},
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": {"crop": "Tomato", "disease": "Yellow Leaf Curl Virus", "is_healthy": False},
    "Tomato___Tomato_mosaic_virus": {"crop": "Tomato", "disease": "Mosaic Virus", "is_healthy": False},
    "Tomato___healthy": {"crop": "Tomato", "disease": "Healthy", "is_healthy": True},
    "Potato___Early_blight": {"crop": "Potato", "disease": "Early Blight", "is_healthy": False},
    "Potato___Late_blight": {"crop": "Potato", "disease": "Late Blight", "is_healthy": False},
    "Potato___healthy": {"crop": "Potato", "disease": "Healthy", "is_healthy": True},
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": {"crop": "Maize", "disease": "Gray Leaf Spot (Cercospora)", "is_healthy": False},
    "Corn_(maize)___Common_rust_": {"crop": "Maize", "disease": "Common Rust", "is_healthy": False},
    "Corn_(maize)___Northern_Leaf_Blight": {"crop": "Maize", "disease": "Northern Leaf Blight", "is_healthy": False},
    "Corn_(maize)___healthy": {"crop": "Maize", "disease": "Healthy", "is_healthy": True},
}

# Map PlantDoc Tomato/Potato/Corn folders -> matching PlantVillage canonical labels (for field evaluation)
PLANTDOC_TO_CANONICAL: dict[str, str | None] = {
    "Tomato leaf bacterial spot": "Tomato___Bacterial_spot",
    "Tomato Early blight leaf": "Tomato___Early_blight",
    "Tomato leaf late blight": "Tomato___Late_blight",
    "Tomato mold leaf": "Tomato___Leaf_Mold",
    "Tomato Septoria leaf spot": "Tomato___Septoria_leaf_spot",
    "Tomato two spotted spider mites leaf": "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato leaf yellow virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato leaf mosaic virus": "Tomato___Tomato_mosaic_virus",
    "Tomato leaf": "Tomato___healthy",
    "Potato leaf early blight": "Potato___Early_blight",
    "Potato leaf late blight": "Potato___Late_blight",
    "Corn Gray leaf spot": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn rust leaf": "Corn_(maize)___Common_rust_",
    "Corn leaf blight": "Corn_(maize)___Northern_Leaf_Blight",
}


def compute_dhash64(img: Image.Image) -> int:
    gray = ImageOps.exif_transpose(img).convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = 0
    for bit in diff.flatten():
        bits = (bits << 1) | int(bit)
    return bits


def hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def audit_directory_images(root: Path, allowed_dirs: set[str] | None = None) -> dict:
    records = []
    corrupted = []
    raw_counts = Counter()

    for cls_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        if allowed_dirs is not None and cls_dir.name not in allowed_dirs:
            continue
        files = sorted(p for p in cls_dir.iterdir() if p.is_file())
        raw_counts[cls_dir.name] = len(files)
        for img_path in files:
            raw_bytes = img_path.read_bytes()
            sha256 = hashlib.sha256(raw_bytes).hexdigest()
            try:
                with Image.open(img_path) as probe:
                    probe.verify()
                with Image.open(img_path) as img:
                    img.load()
                    dhash = compute_dhash64(img)
                    w, h = img.size
            except Exception as exc:
                corrupted.append({"path": str(img_path.relative_to(BACKEND_DIR)), "error": f"{type(exc).__name__}: {exc}"})
                continue
            records.append({
                "class_name": cls_dir.name,
                "rel_path": img_path.relative_to(BACKEND_DIR).as_posix(),
                "sha256": sha256,
                "dhash": dhash,
                "width": w,
                "height": h,
            })

    # Exact SHA-256 deduplication (keep first sorted path) + near-duplicate detection (exact dhash=0)
    seen_sha: dict[str, dict] = {}
    seen_dhash: dict[int, dict] = {}
    exact_dups = []
    near_dups = []
    unique_records = []

    for rec in records:
        if rec["sha256"] in seen_sha:
            exact_dups.append({"dropped": rec["rel_path"], "kept": seen_sha[rec["sha256"]]["rel_path"], "class": rec["class_name"]})
            continue
        seen_sha[rec["sha256"]] = rec

        if rec["dhash"] in seen_dhash:
            near_dups.append({"dropped": rec["rel_path"], "kept": seen_dhash[rec["dhash"]]["rel_path"], "class": rec["class_name"]})
            continue
        seen_dhash[rec["dhash"]] = rec
        unique_records.append(rec)

    return {
        "raw_counts": dict(raw_counts),
        "total_scanned": len(records) + len(corrupted),
        "corrupted": corrupted,
        "exact_duplicates_removed": exact_dups,
        "exact_dhash_duplicates_removed": near_dups,
        "unique_records": unique_records,
    }


def stratified_split(records: list[dict], seed: int = 42, train_ratio: float = 0.70, val_ratio: float = 0.15) -> list[dict]:
    rng = np.random.default_rng(seed)
    by_cls: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_cls[r["class_name"]].append(r)

    manifest = []
    for cls_name in sorted(by_cls):
        items = list(by_cls[cls_name])
        perm = rng.permutation(len(items))
        items = [items[i] for i in perm]
        n = len(items)
        n_train = int(round(n * train_ratio))
        n_val = int(round(n * val_ratio))
        n_test = n - n_train - n_val
        assert n_train > 0 and n_val > 0 and n_test > 0, f"Class {cls_name} too small for split: n={n}"
        meta = CLASS_MAPPING[cls_name]
        for idx, item in enumerate(items):
            if idx < n_train:
                split = "train"
            elif idx < n_train + n_val:
                split = "val"
            else:
                split = "test"
            manifest.append({
                "rel_path": item["rel_path"],
                "class_name": cls_name,
                "crop": meta["crop"],
                "disease": meta["disease"],
                "is_healthy": meta["is_healthy"],
                "split": split,
                "sha256": item["sha256"],
                "width": item["width"],
                "height": item["height"],
            })
    return manifest


def main() -> None:
    # Full 38-class PlantVillage repo inventory
    pv_all_counts = Counter()
    if ALL_PV_LIST.exists():
        for ln in ALL_PV_LIST.read_text(encoding="utf-8").splitlines():
            parts = ln.split("/")
            if len(parts) >= 3:
                pv_all_counts[parts[2]] += 1

    # Full 28-class PlantDoc repo inventory
    pd_all_counts = defaultdict(lambda: {"train": 0, "test": 0})
    if ALL_PD_LIST.exists():
        for ln in ALL_PD_LIST.read_text(encoding="utf-8").splitlines():
            parts = ln.split("/")
            if len(parts) >= 3 and parts[0] in {"train", "test"}:
                pd_all_counts[parts[1]][parts[0]] += 1

    pv_audit = audit_directory_images(PV_ROOT, allowed_dirs=set(CLASS_MAPPING))
    manifest = stratified_split(pv_audit["unique_records"], seed=42)

    split_counts = defaultdict(lambda: {"train": 0, "val": 0, "test": 0, "total_unique": 0})
    for row in manifest:
        split_counts[row["class_name"]][row["split"]] += 1
        split_counts[row["class_name"]]["total_unique"] += 1

    # Audit PlantDoc field images (train + test combined as field benchmark)
    pd_records = []
    pd_corrupted = []
    for sub_split in ["train", "test"]:
        sub_dir = PD_ROOT / sub_split
        if not sub_dir.exists():
            continue
        for cls_dir in sorted(p for p in sub_dir.iterdir() if p.is_dir()):
            canon = PLANTDOC_TO_CANONICAL.get(cls_dir.name)
            if not canon:
                continue
            for img_path in sorted(p for p in cls_dir.iterdir() if p.is_file()):
                try:
                    with Image.open(img_path) as probe:
                        probe.verify()
                    with Image.open(img_path) as img:
                        img.load()
                except Exception as exc:
                    pd_corrupted.append({"path": str(img_path), "err": str(exc)})
                    continue
                pd_records.append({
                    "rel_path": img_path.relative_to(BACKEND_DIR).as_posix(),
                    "plantdoc_split": sub_split,
                    "plantdoc_class": cls_dir.name,
                    "canonical_class": canon,
                    "crop": CLASS_MAPPING[canon]["crop"],
                    "disease": CLASS_MAPPING[canon]["disease"],
                })

    pd_cls_counts = Counter(r["canonical_class"] for r in pd_records)

    SPLIT_MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    SPLIT_MANIFEST_PATH.write_text(json.dumps({"plantvillage_splits": manifest, "plantdoc_field_eval": pd_records}, indent=2), encoding="utf-8")

    with SPLIT_CSV_PATH.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["rel_path", "class_name", "crop", "disease", "is_healthy", "split", "sha256", "width", "height"])
        writer.writeheader()
        writer.writerows(manifest)

    totals = Counter(r["split"] for r in manifest)
    audit_report = {
        "datasets": {
            "plantvillage": {
                "name": "PlantVillage (spMohanty/PlantVillage-Dataset, raw/color)",
                "source_url": "https://github.com/spMohanty/PlantVillage-Dataset",
                "license": "CC BY-SA 3.0",
                "full_repo_class_count": len(pv_all_counts),
                "full_repo_total_images": sum(pv_all_counts.values()),
                "full_repo_class_counts": dict(sorted(pv_all_counts.items())),
                "selected_bioclip_matching_crops": ["Tomato", "Potato", "Maize"],
                "selected_class_count": len(CLASS_MAPPING),
                "scanned_images": pv_audit["total_scanned"],
                "corrupted_images": len(pv_audit["corrupted"]),
                "exact_sha256_duplicates_removed": len(pv_audit["exact_duplicates_removed"]),
                "exact_dhash_duplicates_removed": len(pv_audit["exact_dhash_duplicates_removed"]),
                "unique_verified_images": len(pv_audit["unique_records"]),
                "raw_vs_unique_and_splits_per_class": {
                    k: {"raw_count": pv_audit["raw_counts"].get(k, 0), **split_counts[k]}
                    for k in sorted(CLASS_MAPPING)
                },
                "split_totals": dict(totals),
                "excluded_plantvillage_reason": (
                    "21 PlantVillage classes belong to crops outside BioCLIP's 32-species catalog "
                    "(Blueberry, Squash) or lack a complete healthy+disease contrast in this dataset "
                    "(Citrus has Orange___Haunglongbing only with 0 healthy images; Pepper,_bell is "
                    "sweet bell pepper excluded from Chilli; Apple, Cherry, Grape, Peach, Raspberry, "
                    "Soybean, Strawberry exist in PlantVillage only partially without full BioCLIP coverage)."
                ),
            },
            "plantdoc": {
                "name": "PlantDoc (pratikkayal/PlantDoc-Dataset, CoDS-COMAD 2020)",
                "source_url": "https://github.com/pratikkayal/PlantDoc-Dataset",
                "license": "CC BY 4.0",
                "full_repo_class_count": len(pd_all_counts),
                "full_repo_class_counts": {k: dict(v) for k, v in sorted(pd_all_counts.items())},
                "matching_field_eval_images": len(pd_records),
                "matching_field_eval_corrupted": len(pd_corrupted),
                "matching_field_eval_counts_by_canonical_class": dict(sorted(pd_cls_counts.items())),
                "role_in_pipeline": "Out-of-distribution real field-background robustness evaluation (not mixed into PlantVillage splits; note PlantDoc omits Potato healthy & Maize healthy).",
            },
        },
        "class_imbalance": {
            "min_class": min((v["total_unique"], k) for k, v in split_counts.items()),
            "max_class": max((v["total_unique"], k) for k, v in split_counts.items()),
            "imbalance_ratio_max_over_min": round(
                max(v["total_unique"] for v in split_counts.values()) / max(1, min(v["total_unique"] for v in split_counts.values())),
                2,
            ),
        },
        "limitations": [
            "PlantVillage leaves are photographed individually against controlled studio backgrounds; real field canopy photos can shift predictions.",
            "Only 3 of the 32 BioCLIP crops (Tomato: 10 classes, Potato: 3 classes, Maize: 4 classes) have verified multi-class disease+healthy data in this model; the remaining 29 BioCLIP crops must be rejected cleanly by the disease classifier.",
            "PlantVillage exhibits substantial class imbalance (Tomato___Yellow_Leaf_Curl_Virus ~5,300+ vs Potato___healthy ~152), addressed via inverse-frequency class weights during training.",
        ],
    }
    AUDIT_JSON_PATH.write_text(json.dumps(audit_report, indent=2), encoding="utf-8")
    print("Audit & split build COMPLETE!")
    print("PlantVillage unique images:", len(pv_audit["unique_records"]), "| split totals:", dict(totals))
    print("Corrupted:", len(pv_audit["corrupted"]), "| SHA dups:", len(pv_audit["exact_duplicates_removed"]), "| dHash dups:", len(pv_audit["exact_dhash_duplicates_removed"]))
    print("Imbalance ratio:", audit_report["class_imbalance"]["imbalance_ratio_max_over_min"])
    print("PlantDoc matching field eval images:", len(pd_records))


if __name__ == "__main__":
    main()
