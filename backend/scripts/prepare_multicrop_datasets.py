import gc
from collections import Counter, defaultdict
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
import ssl
import tempfile
import time
import urllib.request

import numpy as np
from PIL import Image, ImageOps
import pyarrow.parquet as pq

BACKEND_DIR = Path(__file__).resolve().parents[1]
PV_PHASE4_MANIFEST = BACKEND_DIR / "dataset" / "disease_splits" / "split_manifest.json"
OUT_IMG_ROOT = BACKEND_DIR / "dataset" / "multicrop_disease"
INDEX_JSONL = OUT_IMG_ROOT / "_extracted_index.jsonl"
SPLIT_MANIFEST_PATH = BACKEND_DIR / "dataset" / "multicrop_splits" / "split_manifest.json"
AUDIT_REPORT_PATH = BACKEND_DIR / "dataset" / "multicrop_audit_report.json"

CTX = ssl.create_default_context()
HEADERS = {"User-Agent": "Mozilla/5.0 (KrishiMitra-AI Phase5 Dataset Builder)"}
SEED = 42
MIN_CLASS_SAMPLES = 20

# Ordered smallest -> largest; Wheat (3 large raw DSLR shards) near the end.
DATASET_SPECS = [
    {
        "crop": "Banana",
        "dataset_id": "Project-AgML/banana_leaf_disease_classification",
        "source_url": "https://huggingface.co/datasets/Project-AgML/banana_leaf_disease_classification",
        "license": "CC BY 4.0",
        "domain_type": "field_leaf",
        "label_map": {
            "healthy": ("Healthy", True),
            "segatoka": ("Sigatoka Leaf Spot", False),
            "xamthomonas": ("Xanthomonas Wilt", False),
        },
    },
    {
        "crop": "Chilli",
        "dataset_id": "Project-AgML/COLD_chili_leaf_disease_classification",
        "source_url": "https://huggingface.co/datasets/Project-AgML/COLD_chili_leaf_disease_classification",
        "license": "CC BY 4.0",
        "domain_type": "field_leaf",
        "label_map": {
            "cercospora": ("Cercospora Leaf Spot", False),
            "healthy": ("Healthy", True),
            "mites_and_trips": ("Mites and Thrips (Pest)", False),
            "nutritional": ("Nutritional Deficiency", False),
            "powdery mildew": ("Powdery Mildew", False),
        },
    },
    {
        "crop": "Onion",
        "dataset_id": "Project-AgML/COLD_onion_leaf_disease_classification",
        "source_url": "https://huggingface.co/datasets/Project-AgML/COLD_onion_leaf_disease_classification",
        "license": "CC BY 4.0",
        "domain_type": "field_leaf",
        "label_map": {
            "healthy": ("Healthy", True),
            "Iris yellow virus": ("Iris Yellow Virus", False),
            "purple blotch": ("Purple Blotch", False),
            "Stemphylium leaf blight and collectrichum leaf blight": ("Stemphylium & Colletotrichum Blight", False),
        },
    },
    {
        "crop": "Banana",
        "dataset_id": "Project-AgML/BananaLSD_leaf_disease_classification",
        "source_url": "https://huggingface.co/datasets/Project-AgML/BananaLSD_leaf_disease_classification",
        "license": "CC BY 4.0",
        "domain_type": "field_leaf",
        "label_map": {
            "cordana": ("Cordana Leaf Spot", False),
            "healthy": ("Healthy", True),
            "pestalotiopsis": ("Pestalotiopsis Leaf Spot", False),
            "sigatoka": ("Sigatoka Leaf Spot", False),
        },
    },
    {
        "crop": "Citrus",
        "dataset_id": "Project-AgML/citrus_fruit_leaf_disease_classification",
        "source_url": "https://huggingface.co/datasets/Project-AgML/citrus_fruit_leaf_disease_classification",
        "license": "CC BY 4.0",
        "domain_type": "field_leaf",
        "label_map": {
            "black_spot": ("Black Spot", False),
            "canker": ("Citrus Canker", False),
            "greening": ("Citrus Greening (HLB)", False),
            "healthy": ("Healthy", True),
            "melanose": ("Melanose", False),
            "scab": ("Scab", False),
        },
    },
    {
        "crop": "Chilli",
        "dataset_id": "Project-AgML/chili_pepper_virus_classification",
        "source_url": "https://huggingface.co/datasets/Project-AgML/chili_pepper_virus_classification",
        "license": "CC BY 4.0",
        "domain_type": "field_and_controlled",
        "label_map": {
            "healthy": ("Healthy", True),
            "flood_stress": ("Flood Stress", False),
            "bbwv2_infected": ("Broad Bean Wilt Virus 2", False),
        },
    },
    {
        "crop": "Black Gram",
        "dataset_id": "Project-AgML/blackgram_plant_leaf_disease_classification",
        "source_url": "https://huggingface.co/datasets/Project-AgML/blackgram_plant_leaf_disease_classification",
        "license": "CC BY 4.0",
        "domain_type": "field_leaf",
        "label_map": {
            "anthracnose": ("Anthracnose", False),
            "healthy": ("Healthy", True),
            "leaf_crinckle": ("Leaf Crinkle", False),
            "powdery_mildew": ("Powdery Mildew", False),
            "yellow_mosaic": ("Yellow Mosaic Virus", False),
        },
    },
    {
        "crop": "Tomato",
        "dataset_id": "Project-AgML/TOM2024_disease_classification",
        "source_url": "https://huggingface.co/datasets/Project-AgML/TOM2024_disease_classification",
        "license": "CC BY 4.0",
        "domain_type": "field_tomato_tom2024",
        "require_crop_type_tomato": True,
        "label_map": {
            "healthy-leaf": ("Healthy", True),
            "tomato-late-blight-d": ("Late Blight", False),
            "alternaria-d": ("Early Blight", False),
            "mite-d": ("Two-spotted Spider Mites", False),
            "virosis-d": ("Mosaic Virus", False),
            "aphids-p": ("Aphids (Pest)", False),
            "tuta-absoluta-p": ("Tuta Absoluta (Pest)", False),
            "helicoverpa-armigera-p": ("Helicoverpa Fruit Borer (Pest)", False),
            "caterpillar-p": ("Caterpillar (Pest)", False),
            "blossom-end-rot-d": ("Blossom End Rot (Abiotic)", False),
            "sunburn-d": ("Sunburn (Abiotic)", False),
            "excess-nitrogen-d": ("Excess Nitrogen (Nutritional)", False),
        },
    },
    {
        "crop": "Guava",
        "dataset_id": "Project-AgML/guava_disease_classification_bangladesh",
        "source_url": "https://huggingface.co/datasets/Project-AgML/guava_disease_classification_bangladesh",
        "license": "CC BY 4.0",
        "domain_type": "field_leaf_and_fruit",
        "label_map": {
            "Disease Free": ("Healthy", True),
            "Phytopthora": ("Phytophthora Blight", False),
            "Red rust": ("Red Rust", False),
            "Scab": ("Scab", False),
            "Styler and Root": ("Styler & Root Disease", False),
        },
    },
    {
        "crop": "Rice",
        "dataset_id": "Project-AgML/rice_leaf_disease_classification_india",
        "source_url": "https://huggingface.co/datasets/Project-AgML/rice_leaf_disease_classification_india",
        "license": "CC BY 4.0",
        "domain_type": "mixed_field_and_lab",
        "label_map": {
            "Bacterialblight": ("Bacterial Blight", False),
            "Blast": ("Rice Blast", False),
            "Brownspot": ("Brown Spot", False),
            "Tungro": ("Rice Tungro", False),
        },
    },
    {
        "crop": "Cotton",
        "dataset_id": "Project-AgML/cotton_leaf_disease_classification_bangladesh_2",
        "source_url": "https://huggingface.co/datasets/Project-AgML/cotton_leaf_disease_classification_bangladesh_2",
        "license": "CC BY 4.0",
        "domain_type": "field_leaf",
        "label_map": {
            "Bacterial Blight": ("Bacterial Blight", False),
            "Curl Virus": ("Leaf Curl Virus", False),
            "Healthy Leaf": ("Healthy", True),
            "Herbicide Growth Damage": ("Herbicide Growth Damage", False),
            "Leaf Hopper Jassids": ("Leaf Hopper / Jassids (Pest)", False),
            "Leaf Redding": ("Leaf Reddening", False),
            "Leaf Variegation": ("Leaf Variegation", False),
        },
    },
    {
        "crop": "Citrus",
        "dataset_id": "Project-AgML/lemon_leaf_disease_classification",
        "source_url": "https://huggingface.co/datasets/Project-AgML/lemon_leaf_disease_classification",
        "license": "CC BY 4.0",
        "domain_type": "field_leaf",
        "label_map": {
            "Anthracnose": ("Anthracnose", False),
            "Bacterial Blight": ("Bacterial Blight", False),
            "Citrus Canker": ("Citrus Canker", False),
            "Curl Virus": ("Curl Virus", False),
            "Deficiency Leaf": ("Nutrient Deficiency", False),
            "Dry Leaf": ("Dry Leaf", False),
            "Healthy Leaf": ("Healthy", True),
            "Sooty Mould": ("Sooty Mould", False),
            "Spider Mites": ("Spider Mites (Pest)", False),
        },
    },
    {
        "crop": "Groundnut",
        "dataset_id": "Project-AgML/groundnut_leaf_disease_classification",
        "source_url": "https://huggingface.co/datasets/Project-AgML/groundnut_leaf_disease_classification",
        "license": "CC BY 4.0",
        "domain_type": "field_leaf",
        "label_map": {
            "ALTERNARIA LEAF SPOT": ("Alternaria Leaf Spot", False),
            "HEALTHY": ("Healthy", True),
            "LEAF SPOT": ("Leaf Spot", False),
            "ROSETTE": ("Rosette Virus", False),
            "RUST": ("Rust", False),
        },
    },
    {
        "crop": "Rice",
        "dataset_id": "Project-AgML/rice_disease_classification_bangladesh",
        "source_url": "https://huggingface.co/datasets/Project-AgML/rice_disease_classification_bangladesh",
        "license": "CC BY 4.0",
        "domain_type": "field_leaf",
        "label_map": {
            "Healthy": ("Healthy", True),
            "Insect": None,
            "Leaf Scald": ("Leaf Scald", False),
            "Rice": None,
            "Rice Blast": ("Rice Blast", False),
            "Rice Leaffolder": ("Rice Leaffolder (Pest)", False),
            "Rice Stripes": ("Rice Stripes", False),
            "Rice Tungro": ("Rice Tungro", False),
        },
    },
    {
        "crop": "Sugarcane",
        "dataset_id": "Project-AgML/sugarcane_leaf_disease_classification",
        "source_url": "https://huggingface.co/datasets/Project-AgML/sugarcane_leaf_disease_classification",
        "license": "CC BY 4.0",
        "domain_type": "field_leaf",
        "label_map": {
            "Banded Chlorosis": ("Banded Chlorosis", False),
            "Brown Spot": ("Brown Spot", False),
            "BrownRust": ("Brown Rust", False),
            "Dried": ("Dried Leaf", False),
            "Grassy shoot": ("Grassy Shoot", False),
            "Healthy": ("Healthy", True),
            "Pokkah Boeng": ("Pokkah Boeng", False),
            "Sett Rot": ("Sett Rot", False),
            "Smut": ("Smut", False),
            "Viral Disease": ("Viral Disease", False),
            "Yellow Leaf": ("Yellow Leaf Disease", False),
        },
    },
    {
        "crop": "Wheat",
        "dataset_id": "InriaXagriscienceFM/bread_wheat_wheat_leaf_ethiopia_stripe_rust_classification",
        "source_url": "https://huggingface.co/datasets/InriaXagriscienceFM/bread_wheat_wheat_leaf_ethiopia_stripe_rust_classification",
        "license": "CC BY 4.0",
        "domain_type": "field_leaf",
        "label_map": {
            "Healthy": ("Healthy", True),
            "septoria": ("Septoria Leaf Blotch", False),
            "stripe_rust": ("Stripe (Yellow) Rust", False),
        },
    },
]


def get_json(url: str, retries: int = 3) -> dict:
    last_exc = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=30, context=CTX) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as exc:
            last_exc = exc
            time.sleep(3 * attempt)
    raise last_exc


def slugify(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_")


def compute_dhash64(img: Image.Image) -> int:
    gray = ImageOps.exif_transpose(img).convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = 0
    for bit in diff.flatten():
        bits = (bits << 1) | int(bit)
    return bits


def download_parquet_with_retry(url: str, dest: Path, retries: int = 4):
    last_exc = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=300, context=CTX) as resp, dest.open("wb") as out:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
            with pq.ParquetFile(dest) as pf:
                table = pf.read()
            gc.collect()
            return table
        except Exception as exc:
            last_exc = exc
            gc.collect()
            try:
                if dest.exists():
                    dest.unlink()
            except OSError:
                pass
            print(f"    Retry {attempt}/{retries} failed ({exc})", flush=True)
            time.sleep(4 * attempt)
    raise last_exc


def bootstrap_existing_from_disk(seen_sha: dict, seen_dhash: dict) -> tuple[list[dict], dict[str, dict]]:
    """
    If a previous run already extracted some datasets cleanly (e.g. Rice India/Bangladesh),
    load their records from _extracted_index.jsonl or existing audit report + disk files.
    """
    recovered_rows: list[dict] = []
    recovered_stats: dict[str, dict] = {}

    if INDEX_JSONL.exists():
        for ln in INDEX_JSONL.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if (BACKEND_DIR / r["rel_path"]).exists():
                seen_sha[r["sha256"]] = r["rel_path"]
                if "dhash" in r:
                    seen_dhash[int(r["dhash"])] = r["rel_path"]
                recovered_rows.append(r)

    if AUDIT_REPORT_PATH.exists():
        prev = json.loads(AUDIT_REPORT_PATH.read_text(encoding="utf-8"))
        for st in prev.get("dataset_ingestion_stats", []):
            if st.get("unique_kept", 0) > 0 and st.get("status") == "processed":
                # Only treat as complete if no shard error skipped part of it
                if not any(r["source_dataset"] == st["dataset_id"] for r in recovered_rows) and OUT_IMG_ROOT.exists():
                    # Reconstruct from disk filenames matching slugify(dataset_id) for Rice
                    pass
                else:
                    recovered_stats[st["dataset_id"]] = st

    # Special recovery for the immediately preceding Rice run where _extracted_index.jsonl didn't exist yet
    if not recovered_rows and (OUT_IMG_ROOT / "Rice").exists() and AUDIT_REPORT_PATH.exists():
        prev = json.loads(AUDIT_REPORT_PATH.read_text(encoding="utf-8"))
        prev_stats_map = {s["dataset_id"]: s for s in prev.get("dataset_ingestion_stats", [])}
        rice_specs = {slugify(s["dataset_id"]): s for s in DATASET_SPECS if s["crop"] == "Rice"}
        # Build disease slug -> (disease_name, is_healthy)
        dmap = {}
        for s in rice_specs.values():
            for mapped in s["label_map"].values():
                if mapped:
                    dname, is_h = mapped
                    ck = f"Rice___{slugify(dname)}"
                    dmap[slugify(ck)] = (ck, dname, is_h)
        for cls_dir in sorted((OUT_IMG_ROOT / "Rice").iterdir()):
            if not cls_dir.is_dir() or cls_dir.name not in dmap:
                continue
            ck, dname, is_h = dmap[cls_dir.name]
            for img_p in sorted(cls_dir.glob("*.jpg")):
                matched_spec = None
                for slug_id, sp in rice_specs.items():
                    if img_p.name.startswith(slug_id + "_"):
                        matched_spec = sp
                        break
                if matched_spec is None:
                    continue
                with Image.open(img_p) as im:
                    dh = compute_dhash64(im)
                    w, h = im.size
                sha = hashlib.sha256(img_p.read_bytes()).hexdigest()
                rel = img_p.relative_to(BACKEND_DIR).as_posix()
                seen_sha[sha] = rel
                seen_dhash[dh] = rel
                recovered_rows.append({
                    "rel_path": rel,
                    "class_key": ck,
                    "crop": "Rice",
                    "disease": dname,
                    "is_healthy": is_h,
                    "source_dataset": matched_spec["dataset_id"],
                    "license": matched_spec["license"],
                    "domain_type": matched_spec["domain_type"],
                    "sha256": sha,
                    "dhash": dh,
                    "width": w,
                    "height": h,
                })
        for did in ["Project-AgML/rice_leaf_disease_classification_india", "Project-AgML/rice_disease_classification_bangladesh"]:
            if did in prev_stats_map and prev_stats_map[did].get("unique_kept", 0) > 0:
                recovered_stats[did] = prev_stats_map[did]

    return recovered_rows, recovered_stats


def main() -> None:
    OUT_IMG_ROOT.mkdir(parents=True, exist_ok=True)
    SPLIT_MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)

    pv_manifest = json.loads(PV_PHASE4_MANIFEST.read_text(encoding="utf-8"))
    pv_rows = pv_manifest["plantvillage_splits"]
    plantdoc_field_eval = pv_manifest["plantdoc_field_eval"]

    seen_sha: dict[str, str] = {}
    seen_dhash: dict[int, str] = {}

    pv_fixed_rows = []
    for r in pv_rows:
        img_path = BACKEND_DIR / r["rel_path"]
        with Image.open(img_path) as img:
            dh = compute_dhash64(img)
        seen_sha[r["sha256"]] = r["rel_path"]
        seen_dhash[dh] = r["rel_path"]
        pv_fixed_rows.append({
            "rel_path": r["rel_path"],
            "class_key": r["class_name"],
            "crop": r["crop"],
            "disease": r["disease"],
            "is_healthy": r["is_healthy"],
            "split": r["split"],
            "source_dataset": "spMohanty/PlantVillage-Dataset",
            "license": "CC BY-SA 3.0",
            "domain_type": "controlled_lab",
            "sha256": r["sha256"],
            "width": r["width"],
            "height": r["height"],
        })

    all_candidates, recovered_stats = bootstrap_existing_from_disk(seen_sha, seen_dhash)
    dataset_stats = list(recovered_stats.values())
    if recovered_stats:
        print(f"Resumed cleanly with already-extracted datasets: {list(recovered_stats.keys())} ({len(all_candidates)} rows)", flush=True)

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir_str, INDEX_JSONL.open("w", encoding="utf-8") as idx_fh:
        for row in all_candidates:
            idx_fh.write(json.dumps(row) + "\n")
        idx_fh.flush()

        tmpdir = Path(tmpdir_str)
        for spec in DATASET_SPECS:
            ds_id = spec["dataset_id"]
            crop = spec["crop"]
            if ds_id in recovered_stats:
                print(f"\n=== Skipping already extracted [{crop}] {ds_id} ===", flush=True)
                continue

            print(f"\n=== Processing [{crop}] {ds_id} ===", flush=True)
            try:
                info = get_json(f"https://datasets-server.huggingface.co/info?dataset={ds_id}")
                dinfo_map = info.get("dataset_info", {})
                cfg_name = "raw" if "raw" in dinfo_map else ("default" if "default" in dinfo_map else next(iter(dinfo_map)))
                dinfo = dinfo_map.get(cfg_name, {})
                feats = dinfo.get("features", {})
                label_names = feats.get("label", {}).get("names", [])
                crop_type_names = feats.get("crop_type", {}).get("names", []) if "crop_type" in feats else None
                pq_info = get_json(f"https://huggingface.co/api/datasets/{ds_id}/parquet")
                pq_cfg = "raw" if "raw" in pq_info else ("default" if "default" in pq_info else next(iter(pq_info)))
                shard_urls = []
                for split_shards in pq_info.get(pq_cfg, {}).values():
                    shard_urls.extend(split_shards)
                print(f"  Using config='{pq_cfg}', shards={len(shard_urls)}", flush=True)
            except Exception as exc:
                print(f"  FAILED metadata/parquet lookup: {exc}", flush=True)
                dataset_stats.append({"crop": crop, "dataset_id": ds_id, "status": "failed", "reason": str(exc)})
                continue

            ds_scanned = 0
            ds_corrupted = 0
            ds_sha_dups = 0
            ds_dhash_dups = 0
            ds_skipped_label = 0
            ds_kept = 0
            shard_failures = 0
            tom2024_crop_types = Counter()

            for sidx, url in enumerate(shard_urls):
                local_pq = tmpdir / f"{slugify(ds_id)}_{sidx}.parquet"
                try:
                    table = download_parquet_with_retry(url, local_pq, retries=4)
                except Exception as exc:
                    print(f"  Shard {sidx} failed permanently: {exc}", flush=True)
                    shard_failures += 1
                    try:
                        local_pq.unlink(missing_ok=True)
                    except OSError:
                        pass
                    continue

                cols = table.column_names
                img_col = table["image"].to_pylist()
                lbl_col = table["label"].to_pylist()
                ct_col = table["crop_type"].to_pylist() if "crop_type" in cols else [None] * len(lbl_col)

                for ridx, (img_cell, raw_lbl, raw_ct) in enumerate(zip(img_col, lbl_col, ct_col)):
                    ds_scanned += 1
                    lbl_str = label_names[raw_lbl] if isinstance(raw_lbl, int) and raw_lbl < len(label_names) else str(raw_lbl)
                    if crop_type_names and isinstance(raw_ct, int) and raw_ct < len(crop_type_names):
                        ct_str = crop_type_names[raw_ct]
                    else:
                        ct_str = str(raw_ct) if raw_ct is not None else None
                    if ct_str:
                        tom2024_crop_types[ct_str] += 1

                    if spec.get("require_crop_type_tomato") and ct_str and "tomato" not in ct_str.lower():
                        ds_skipped_label += 1
                        continue

                    mapped = spec["label_map"].get(lbl_str)
                    if mapped is None:
                        ds_skipped_label += 1
                        continue
                    disease_name, is_healthy = mapped

                    raw_bytes = img_cell.get("bytes") if isinstance(img_cell, dict) else None
                    if not raw_bytes:
                        ds_corrupted += 1
                        continue

                    sha = hashlib.sha256(raw_bytes).hexdigest()
                    if sha in seen_sha:
                        ds_sha_dups += 1
                        continue

                    try:
                        with Image.open(BytesIO(raw_bytes)) as probe:
                            probe.verify()
                        with Image.open(BytesIO(raw_bytes)) as im:
                            im = ImageOps.exif_transpose(im).convert("RGB")
                            if im.width < 32 or im.height < 32:
                                ds_corrupted += 1
                                continue
                            dh = compute_dhash64(im)
                            if dh in seen_dhash:
                                ds_dhash_dups += 1
                                continue
                            if max(im.width, im.height) > 512:
                                im.thumbnail((512, 512), Image.Resampling.LANCZOS)
                            w, h = im.size
                            cls_slug = f"{slugify(crop)}___{slugify(disease_name)}"
                            if crop == "Tomato":
                                pv_key_map = {
                                    "Healthy": "Tomato___healthy",
                                    "Late Blight": "Tomato___Late_blight",
                                    "Early Blight": "Tomato___Early_blight",
                                    "Two-spotted Spider Mites": "Tomato___Spider_mites Two-spotted_spider_mite",
                                    "Mosaic Virus": "Tomato___Tomato_mosaic_virus",
                                }
                                class_key = pv_key_map.get(disease_name, cls_slug)
                            else:
                                class_key = cls_slug

                            out_dir = OUT_IMG_ROOT / slugify(crop) / slugify(class_key)
                            out_dir.mkdir(parents=True, exist_ok=True)
                            out_file = out_dir / f"{slugify(ds_id)}_{sidx}_{ridx}.jpg"
                            im.save(out_file, format="JPEG", quality=92)
                    except Exception:
                        ds_corrupted += 1
                        continue

                    rel_p = out_file.relative_to(BACKEND_DIR).as_posix()
                    seen_sha[sha] = rel_p
                    seen_dhash[dh] = rel_p
                    ds_kept += 1
                    row_obj = {
                        "rel_path": rel_p,
                        "class_key": class_key,
                        "crop": crop,
                        "disease": disease_name,
                        "is_healthy": is_healthy,
                        "source_dataset": ds_id,
                        "license": spec["license"],
                        "domain_type": spec["domain_type"],
                        "sha256": sha,
                        "dhash": dh,
                        "width": w,
                        "height": h,
                    }
                    all_candidates.append(row_obj)
                    idx_fh.write(json.dumps(row_obj) + "\n")

                idx_fh.flush()
                del table
                gc.collect()
                try:
                    local_pq.unlink(missing_ok=True)
                except OSError:
                    pass

            st = {
                "crop": crop,
                "dataset_id": ds_id,
                "source_url": spec["source_url"],
                "license": spec["license"],
                "domain_type": spec["domain_type"],
                "status": "processed" if shard_failures == 0 else f"partial_{shard_failures}_shard_failures",
                "scanned": ds_scanned,
                "corrupted": ds_corrupted,
                "sha256_dups_removed": ds_sha_dups,
                "dhash_dups_removed": ds_dhash_dups,
                "excluded_label_rows": ds_skipped_label,
                "unique_kept": ds_kept,
                "crop_type_values": dict(tom2024_crop_types) if tom2024_crop_types else None,
            }
            dataset_stats.append(st)
            print(f"  -> kept={ds_kept}, scanned={ds_scanned}, corrupt={ds_corrupted}, dups={ds_sha_dups+ds_dhash_dups}, shard_fail={shard_failures}", flush=True)

    # 3. Stratified splits (strip internal dhash from manifest rows)
    by_class: dict[str, list[dict]] = defaultdict(list)
    for row in all_candidates:
        by_class[row["class_key"]].append(row)

    dropped_small_classes = {}
    rng = np.random.default_rng(SEED)
    new_split_rows = []
    for class_key in sorted(by_class):
        items = by_class[class_key]
        if len(items) < MIN_CLASS_SAMPLES:
            dropped_small_classes[class_key] = len(items)
            continue
        perm = rng.permutation(len(items))
        items = [items[i] for i in perm]
        n = len(items)
        n_train = int(round(n * 0.70))
        n_val = int(round(n * 0.15))
        for idx, item in enumerate(items):
            if idx < n_train:
                split = "train"
            elif idx < n_train + n_val:
                split = "val"
            else:
                split = "test"
            clean_item = {k: v for k, v in item.items() if k != "dhash"}
            new_split_rows.append({**clean_item, "split": split})

    combined_splits = pv_fixed_rows + new_split_rows
    crop_classes = defaultdict(set)
    for r in combined_splits:
        crop_classes[r["crop"]].add(r["class_key"])
    excluded_single_class_crops = {c for c, clss in crop_classes.items() if len(clss) < 2}
    final_splits = [r for r in combined_splits if r["crop"] not in excluded_single_class_crops]

    per_class_counts = defaultdict(lambda: {"crop": "", "disease": "", "is_healthy": False, "train": 0, "val": 0, "test": 0, "total": 0})
    per_crop_summary = defaultdict(lambda: {"classes": set(), "train": 0, "val": 0, "test": 0, "total": 0})
    for r in final_splits:
        ck = r["class_key"]
        pc = per_class_counts[ck]
        pc["crop"] = r["crop"]
        pc["disease"] = r["disease"]
        pc["is_healthy"] = r["is_healthy"]
        pc[r["split"]] += 1
        pc["total"] += 1

        cr = per_crop_summary[r["crop"]]
        cr["classes"].add(ck)
        cr[r["split"]] += 1
        cr["total"] += 1

    SPLIT_MANIFEST_PATH.write_text(
        json.dumps(
            {
                "multicrop_splits": final_splits,
                "plantdoc_field_eval": plantdoc_field_eval,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    audit_out = {
        "seed": SEED,
        "min_class_samples": MIN_CLASS_SAMPLES,
        "supported_crops": sorted(per_crop_summary.keys()),
        "total_crops": len(per_crop_summary),
        "total_classes": len(per_class_counts),
        "total_unique_images": len(final_splits),
        "split_totals": dict(Counter(r["split"] for r in final_splits)),
        "dropped_small_classes": dropped_small_classes,
        "excluded_single_class_crops": sorted(excluded_single_class_crops),
        "dataset_ingestion_stats": dataset_stats,
        "per_crop_summary": {
            c: {
                "num_classes": len(v["classes"]),
                "train": v["train"],
                "val": v["val"],
                "test": v["test"],
                "total": v["total"],
            }
            for c, v in sorted(per_crop_summary.items())
        },
        "per_class_counts": dict(sorted(per_class_counts.items())),
        "independent_field_benchmark": {
            "name": "PlantDoc (pratikkayal/PlantDoc-Dataset, CC BY 4.0)",
            "total_images": len(plantdoc_field_eval),
        },
    }
    AUDIT_REPORT_PATH.write_text(json.dumps(audit_out, indent=2), encoding="utf-8")
    print(f"\n=== DONE! Supported Crops={len(per_crop_summary)}, Classes={len(per_class_counts)}, Total={len(final_splits)} ===", flush=True)
    for c, info in sorted(audit_out["per_crop_summary"].items()):
        print(f"  {c}: classes={info['num_classes']}, total={info['total']} (tr={info['train']}, val={info['val']}, te={info['test']})", flush=True)


if __name__ == "__main__":
    main()
