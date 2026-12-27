"""
Idempotent catalog seeder for KrishiMitra AI MySQL `products` and
`product_recommendations` tables.

Safety guarantees:
- Strictly uses existing ORM models; never executes DDL or `create_all()`.
- Deduplicates products case-insensitively by `(product_name, manufacturer)`.
- Deduplicates recommendations by `(diagnosis_id, product_id)`.
- Never deletes or modifies existing products, diagnoses, users, or SQLite data.
- Never invents dosages, application rates, safety precautions, registration
  claims, or image URLs. Unverified fields are stored as NULL (`None`).
- Defaults to `--dry-run`; pass `--apply` to write changes.

Usage:
    python scripts/seed_products.py            # dry-run
    python scripts/seed_products.py --apply    # commit to MySQL
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any, Optional

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from sqlalchemy import func  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

from app.db.models import (  # noqa: E402
    DiagnosisRecord,
    ProductRecommendationRecord,
    ProductRecord,
)
from app.db.mysql import SessionLocal, get_engine  # noqa: E402


# Verified initial catalog of 12 genuine Indian agricultural products.
# Every non-null field below is verified against official manufacturer portals,
# IFFCO eBAZAR, PIB, or CIBRC regulatory listings. Dosage numbers and per-product
# statutory safety leaflet text are intentionally omitted (NULL) rather than
# guessed or paraphrased; farmers are advised to read the printed product label
# and consult their local KVK officer.
VERIFIED_CATALOG: list[dict[str, Any]] = [
    # --- Fertilizers & Soil Nutrients (3) ---
    {
        "product_name": "IFFCO Nano Urea Plus (Liquid)",
        "brand": "IFFCO Nano",
        "product_category": "Fertilizer & Soil Nutrient",
        "active_ingredient": "Nitrogen 20% w/v (equivalent to 16% N w/w), nano particle size <100 nm",
        "target_crop": "All crops (cereals, pulses, oilseeds, vegetables, fruits)",
        "target_disease": None,
        "description": (
            "Liquid nano-nitrogen fertilizer notified under India's Fertilizer Control Order "
            "(FCO). Formulated with multiple forms of nitrogen functionalized with bio-polymers "
            "to support nitrogen supply during critical crop growth stages and reduce reliance "
            "on conventional top-dressed urea."
        ),
        "usage_instructions": (
            "Foliar application at critical crop growth stages. Refer to the printed product "
            "bottle label for exact crop-specific dilution and spray timing."
        ),
        "safety_precautions": None,
        "image_url": "https://iffcobazar.co.in/public/admin/news/nano_urea_plus_500ml_1.jpg",
        "manufacturer": "Indian Farmers Fertiliser Cooperative Limited (IFFCO)",
        "source": "https://www.iffcobazar.co.in/ | https://nanourea.in/ | https://pib.gov.in/",
        "is_verified": True,
    },
    {
        "product_name": "IFFCO Nano DAP (Liquid)",
        "brand": "IFFCO Nano",
        "product_category": "Fertilizer & Soil Nutrient",
        "active_ingredient": "Nitrogen 8.0% w/v + Phosphorus (P2O5) 16.0% w/v, nano particle size <100 nm",
        "target_crop": "All crops (cereals, pulses, oilseeds, vegetables, fruits)",
        "target_disease": None,
        "description": (
            "Liquid nano-fertilizer providing available nitrogen and phosphorus functionalized "
            "with bio-polymers and excipients for uptake through seed surfaces and plant "
            "stomata to support seed vigor, chlorophyll, and root development."
        ),
        "usage_instructions": (
            "Designed for seed treatment and foliar application as described on the official "
            "manufacturer label. Refer to the printed label for crop-specific rates."
        ),
        "safety_precautions": None,
        "image_url": None,  # No verified direct official packshot URL found.
        "manufacturer": "Indian Farmers Fertiliser Cooperative Limited (IFFCO)",
        "source": "https://www.iffco.in/en/nano-dap-liquid | https://nanodap.in/",
        "is_verified": True,
    },
    {
        "product_name": "IFFCO Sagarika (Liquid)",
        "brand": "Sagarika",
        "product_category": "Fertilizer & Soil Nutrient",
        "active_ingredient": "Seaweed extract concentrate 28% w/w (red & brown marine algae)",
        "target_crop": "All crops (cereals, pulses, oilseeds, vegetables, fruits)",
        "target_disease": None,
        "description": (
            "Organic seaweed extract bio-stimulant derived from red and brown marine algae "
            "collected off the Indian coast. Contains naturally occurring plant growth "
            "regulators (auxins, cytokinins, gibberellins), amino acids, macro- and "
            "micronutrients, and bio-potash."
        ),
        "usage_instructions": (
            "Follow the printed bottle label for crop-specific application method, stage, "
            "and dilution."
        ),
        "safety_precautions": None,
        "image_url": "https://iffcobazar.co.in/public/admin/news/sagrika_liquid_1_ltr_2_1.jpg",
        "manufacturer": "Indian Farmers Fertiliser Cooperative Limited (IFFCO)",
        "source": "https://www.iffco.in/ | https://www.iffcobazar.co.in/",
        "is_verified": True,
    },
    # --- Biofertilizers & Biopesticides (3) ---
    {
        "product_name": "IFFCO NPK Liquid Consortia",
        "brand": "IFFCO Biofertilizers",
        "product_category": "Biofertilizer & Biopesticide",
        "active_ingredient": "Rhizobium, Azotobacter, Acetobacter, Pseudomonas (PSB), Bacillus (KMB)",
        "target_crop": "All crops (cereals, pulses, oilseeds, vegetables, fruits)",
        "target_disease": None,
        "description": (
            "Multi-strain liquid biofertilizer consortium combining nitrogen-fixing, "
            "phosphate-solubilizing, and potassium-mobilizing beneficial microorganisms to "
            "enhance soil biological activity and nutrient availability."
        ),
        "usage_instructions": (
            "Refer to the official IFFCO label for seed treatment, seedling dip, or soil "
            "application instructions."
        ),
        "safety_precautions": None,
        "image_url": "https://iffcobazar.co.in/public/admin/news/liquid_consortia_2.jpg",
        "manufacturer": "Indian Farmers Fertiliser Cooperative Limited (IFFCO)",
        "source": "https://www.iffco.in/ | https://www.iffcobazar.co.in/",
        "is_verified": True,
    },
    {
        "product_name": "Multiplex Nisarga",
        "brand": "Multiplex",
        "product_category": "Biofertilizer & Biopesticide",
        "active_ingredient": "Trichoderma viride (1.5% WP / 5% LF formulations)",
        "target_crop": "Vegetables, Fruits, Field Crops, Pulses, Plantation Crops",
        "target_disease": "Root Rot, Damping-off, Collar Rot, Fungal Wilts (seed- & soil-borne)",
        "description": (
            "Biological fungicide based on the beneficial antagonist fungus Trichoderma viride. "
            "Used to help manage seed- and soil-borne fungal pathogens including Fusarium, "
            "Pythium, Rhizoctonia, and Phytophthora species."
        ),
        "usage_instructions": (
            "Applicable for seed treatment, nursery bed drenching, soil application with FYM/"
            "compost, or drip irrigation. Follow the printed label for exact formulation rate."
        ),
        "safety_precautions": None,
        "image_url": "https://www.multiplexgroup.com/uploads/products/1745320712_504649.jpg",
        "manufacturer": "Multiplex Group",
        "source": "https://www.multiplexgroup.com/",
        "is_verified": True,
    },
    {
        "product_name": "Multiplex Sparsha",
        "brand": "Multiplex",
        "product_category": "Biofertilizer & Biopesticide",
        "active_ingredient": "Pseudomonas fluorescens (min. 1 x 10^8 CFU/ml or CFU/g)",
        "target_crop": "Cereals, Vegetables, Pulses, Oilseeds, Spices, Plantation Crops",
        "target_disease": "Bacterial & Fungal Wilts, Root-knot Nematodes",
        "description": (
            "Biological bactericide and fungicide based on plant growth-promoting rhizobacteria "
            "(Pseudomonas fluorescens). Helps suppress bacterial/fungal wilts and plant-"
            "parasitic nematodes while supporting rhizosphere health."
        ),
        "usage_instructions": (
            "Available in liquid and carrier-based powder forms for seed treatment, seedling "
            "dip, nursery bed treatment, soil application, or foliar spray. Follow the printed "
            "product label for rates."
        ),
        "safety_precautions": None,
        "image_url": "https://www.multiplexgroup.com/uploads/products/1731390450_527378.jpg",
        "manufacturer": "Multiplex Group",
        "source": "https://www.multiplexgroup.com/",
        "is_verified": True,
    },
    # --- Neem-Based Products (2) ---
    {
        "product_name": "Multiplex Multineem",
        "brand": "Multiplex",
        "product_category": "Neem-Based Product",
        "active_ingredient": "Azadirachtin 0.03% EC (w/w min., neem oil-based)",
        "target_crop": "Cotton, Paddy, Vegetables, Pulses, Oilseeds, Fruits, Plantation Crops",
        "target_disease": "Aphids, Jassids, Thrips, Whiteflies, Caterpillars, Stem & Fruit Borers",
        "description": (
            "Neem oil-based botanical bio-pesticide containing azadirachtin. Acts as a "
            "repellent, antifeedant, and insect growth regulator against sucking, chewing, "
            "and boring insect pests."
        ),
        "usage_instructions": (
            "Foliar spray application. Check the printed container label for crop-specific "
            "dilution and spray timing."
        ),
        "safety_precautions": None,
        "image_url": "https://www.multiplexgroup.com/uploads/products/1722945872_130585.png",
        "manufacturer": "Multiplex Group",
        "source": "https://www.multiplexgroup.com/",
        "is_verified": True,
    },
    {
        "product_name": "NeemAzal T/S",
        "brand": "NeemAzal",
        "product_category": "Neem-Based Product",
        "active_ingredient": "Azadirachtin 1.0% EC (10,000 ppm)",
        "target_crop": "Tomato, Brinjal, Tea",
        "target_disease": "Fruit Borer, Shoot & Fruit Borer, Thrips, Red Spider Mites",
        "description": (
            "Botanical neem kernel extract formulation containing azadirachtin 1% EC. "
            "Listed crops and pests reflect CIBRC-approved Indian label scope (Tomato fruit "
            "borer, Brinjal shoot & fruit borer, Tea thrips & red spider mites)."
        ),
        "usage_instructions": (
            "Follow the CIBRC-approved printed label leaflet for exact dilution, timing, "
            "and spraying conditions."
        ),
        "safety_precautions": None,
        "image_url": "https://www.coromandel.biz/wp-content/uploads/2025/03/NEEMAZAL-TS-min.png",
        "manufacturer": "E.I.D. Parry / Coromandel International Ltd.",
        "source": "https://www.coromandel.biz/",
        "is_verified": True,
    },
    # --- Crop Protection Products (4) ---
    {
        "product_name": "Dhanuka M-45",
        "brand": "Dhanuka",
        "product_category": "Crop Protection",
        "active_ingredient": "Mancozeb 75% WP (dithiocarbamate)",
        "target_crop": "Tomato",
        "target_disease": "Early Blight, Leaf Spot",
        "description": (
            "Broad-spectrum, multi-site contact and protective fungicide (Wettable Powder). "
            "Officially listed by Dhanuka Agritech for Tomato Early Blight and Leaf Spot "
            "management, providing trace manganese and zinc."
        ),
        "usage_instructions": (
            "Foliar spray application. Strictly follow the printed product label leaflet "
            "and consult your local KVK or agricultural officer before application."
        ),
        "safety_precautions": None,
        "image_url": "https://api.dhanuka.com/images/2026/3/1772885984248-Dhanuka%20M-45.webp",
        "manufacturer": "Dhanuka Agritech Ltd.",
        "source": "https://www.dhanuka.com/",
        "is_verified": True,
    },
    {
        "product_name": "Amistar Top",
        "brand": "Syngenta",
        "product_category": "Crop Protection",
        "active_ingredient": "Azoxystrobin 18.2% w/w + Difenoconazole 11.4% w/w SC",
        "target_crop": "Tomato",
        "target_disease": "Early Blight, Late Blight",
        "description": (
            "Broad-spectrum Suspension Concentrate fungicide combining Azoxystrobin and "
            "Difenoconazole. Officially listed by Syngenta India for Tomato Early Blight "
            "and Late Blight management (among other registered crops)."
        ),
        "usage_instructions": (
            "Foliar spray application. Follow the official printed product label leaflet "
            "and consult your local KVK or agricultural officer for local recommendations."
        ),
        "safety_precautions": None,
        "image_url": (
            "https://www.syngenta.co.in/sites/g/files/kgtney376/files/styles/"
            "brand_logo/public/media/image/2021/07/29/400x135_amistartop_logo_52921.jpg"
            "?itok=s_jE5m0k"
        ),
        "manufacturer": "Syngenta India Ltd.",
        "source": "https://www.syngenta.co.in/amistar-top",
        "is_verified": True,
    },
    {
        "product_name": "Antracol",
        "brand": "Bayer",
        "product_category": "Crop Protection",
        "active_ingredient": "Propineb 70% WP (zinc-containing dithiocarbamate)",
        "target_crop": "Tomato, Potato, Chilli, Rice, Grapes, Apple",
        "target_disease": "Buckeye Rot (Tomato); Die-back (Chilli); Downy Mildew (Grapes); Scab (Apple)",
        "description": (
            "Broad-spectrum, multi-site contact fungicide containing zinc. Note: Under "
            "India CIBRC standalone Propineb 70% WP recommendations, the Tomato label "
            "target is Buckeye Rot (not Early Blight), while Potato covers Early & Late Blight."
        ),
        "usage_instructions": (
            "Follow the CIBRC-registered printed product label leaflet for crop-specific "
            "dosage, spray interval, and waiting period."
        ),
        "safety_precautions": None,
        "image_url": (
            "https://d21wnpygiixlkt.cloudfront.net/assets/Crop%20Protection%20Content/"
            "CP%20products/Fungicides%20final%20packshots/Antracol.png"
        ),
        "manufacturer": "Bayer CropScience India Ltd.",
        "source": "https://www.bayercropscience.in/",
        "is_verified": True,
    },
    {
        "product_name": "Saaf",
        "brand": "UPL",
        "product_category": "Crop Protection",
        "active_ingredient": "Carbendazim 12% + Mancozeb 63% WP",
        "target_crop": "Potato, Chilli, Cotton, Groundnut, Paddy, Mango, Grape, Apple, Maize, Soybean, Tea",
        "target_disease": "Early Blight & Late Blight (Potato); Blast (Paddy); Tikka Leaf Spot (Groundnut); Fruit Rot (Chilli)",
        "description": (
            "Dual-action systemic and contact Wettable Powder fungicide combining "
            "Carbendazim and Mancozeb. Listed on UPL India's official product page for "
            "Potato, Chilli, Cotton, Groundnut, Paddy, Mango, Grape, Apple, Maize, Soybean, "
            "and Tea (Tomato is not listed on the referenced UPL India summary)."
        ),
        "usage_instructions": (
            "Foliar spray or seed treatment depending on crop. Follow the official printed "
            "product label leaflet and consult your local KVK officer."
        ),
        "safety_precautions": None,
        "image_url": "https://in.upl-ltd.com/product_images/SAAF.png",
        "manufacturer": "UPL Ltd.",
        "source": "https://in.upl-ltd.com/",
        "is_verified": True,
    },
]


def _find_existing_product(
    session: Session,
    product_name: str,
    manufacturer: Optional[str],
) -> Optional[ProductRecord]:
    query = session.query(ProductRecord).filter(
        func.lower(ProductRecord.product_name) == product_name.strip().lower()
    )
    if manufacturer and manufacturer.strip():
        query = query.filter(
            func.lower(func.coalesce(ProductRecord.manufacturer, ""))
            == manufacturer.strip().lower()
        )
    return query.first()


def _matches_crop_and_disease(
    product: ProductRecord,
    crop: str,
    disease: str,
) -> bool:
    if not product.is_verified:
        return False
    p_crop = (product.target_crop or "").lower()
    p_disease = (product.target_disease or "").lower()
    return crop.strip().lower() in p_crop and disease.strip().lower() in p_disease


def seed_products(
    session: Session,
    *,
    apply: bool = False,
    link_existing_diagnoses: bool = True,
) -> dict[str, Any]:
    """
    Seed verified agricultural products and link verified matches to existing
    diagnoses (only when crop AND disease match verbatim in verified metadata).
    """
    summary: dict[str, Any] = {
        "mode": "apply" if apply else "dry-run",
        "products_inserted": 0,
        "products_skipped_existing": 0,
        "recommendations_inserted": 0,
        "recommendations_skipped_existing": 0,
        "inserted_product_names": [],
        "skipped_product_names": [],
        "linked_recommendations": [],
    }

    catalog_records: list[ProductRecord] = []

    for entry in VERIFIED_CATALOG:
        existing = _find_existing_product(
            session,
            entry["product_name"],
            entry.get("manufacturer"),
        )
        if existing is not None:
            summary["products_skipped_existing"] += 1
            summary["skipped_product_names"].append(entry["product_name"])
            catalog_records.append(existing)
            continue

        record = ProductRecord(
            product_name=entry["product_name"],
            brand=entry.get("brand"),
            product_category=entry.get("product_category"),
            active_ingredient=entry.get("active_ingredient"),
            target_crop=entry.get("target_crop"),
            target_disease=entry.get("target_disease"),
            description=entry.get("description"),
            usage_instructions=entry.get("usage_instructions"),
            safety_precautions=entry.get("safety_precautions"),
            image_url=entry.get("image_url"),
            manufacturer=entry.get("manufacturer"),
            source=entry.get("source"),
            is_verified=bool(entry.get("is_verified", False)),
        )
        if apply:
            session.add(record)
            session.flush()
        catalog_records.append(record)
        summary["products_inserted"] += 1
        summary["inserted_product_names"].append(entry["product_name"])

    if link_existing_diagnoses:
        diagnoses = (
            session.query(DiagnosisRecord)
            .filter(
                DiagnosisRecord.disease_status == "detected",
                DiagnosisRecord.plant_name.isnot(None),
                DiagnosisRecord.disease_name.isnot(None),
            )
            .order_by(DiagnosisRecord.diagnosis_id.asc())
            .all()
        )
        for diag in diagnoses:
            crop = (diag.plant_name or "").strip()
            disease = (diag.disease_name or "").strip()
            if not crop or not disease:
                continue

            for prod in catalog_records:
                if not _matches_crop_and_disease(prod, crop, disease):
                    continue

                if prod.product_id is not None:
                    existing_rec = (
                        session.query(ProductRecommendationRecord)
                        .filter(
                            ProductRecommendationRecord.diagnosis_id == diag.diagnosis_id,
                            ProductRecommendationRecord.product_id == prod.product_id,
                        )
                        .first()
                    )
                    if existing_rec is not None:
                        summary["recommendations_skipped_existing"] += 1
                        continue

                reason = (
                    f"Verified manufacturer catalog match for {crop} ({disease}). "
                    f"Source: {prod.source or 'Verified catalog'}. "
                    "Follow the printed product label and confirm with your local KVK officer."
                )
                if apply:
                    assert prod.product_id is not None
                    session.add(
                        ProductRecommendationRecord(
                            diagnosis_id=diag.diagnosis_id,
                            product_id=prod.product_id,
                            recommendation_reason=reason,
                        )
                    )
                    session.flush()
                summary["recommendations_inserted"] += 1
                summary["linked_recommendations"].append(
                    {
                        "diagnosis_id": diag.diagnosis_id,
                        "crop": crop,
                        "disease": disease,
                        "product_name": prod.product_name,
                    }
                )

    if apply:
        session.commit()
    else:
        session.rollback()

    return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Idempotently seed verified Indian agricultural products into MySQL."
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Commit changes to MySQL (default is dry-run).",
    )
    parser.add_argument(
        "--skip-recommendations",
        action="store_true",
        help="Seed products only without linking to existing diagnoses.",
    )
    args = parser.parse_args()

    engine = get_engine()
    if engine.dialect.name != "mysql":
        print(f"Refusing to run against non-MySQL dialect: {engine.dialect.name}")
        return 1

    session = SessionLocal()
    try:
        result = seed_products(
            session,
            apply=args.apply,
            link_existing_diagnoses=not args.skip_recommendations,
        )
    except Exception as exc:
        session.rollback()
        print(f"Seed failed ({type(exc).__name__}): {exc}")
        return 1
    finally:
        session.close()

    print(f"Mode: {result['mode']}")
    print(f"Products inserted: {result['products_inserted']}")
    print(f"Products skipped (already exist): {result['products_skipped_existing']}")
    print(f"Recommendations inserted: {result['recommendations_inserted']}")
    print(f"Recommendations skipped (already exist): {result['recommendations_skipped_existing']}")
    if result["inserted_product_names"]:
        print("Inserted products:", ", ".join(result["inserted_product_names"]))
    if result["linked_recommendations"]:
        print("Linked recommendations:")
        for link in result["linked_recommendations"]:
            print(
                f"  - diagnosis_id={link['diagnosis_id']} "
                f"({link['crop']} / {link['disease']}) -> {link['product_name']}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
