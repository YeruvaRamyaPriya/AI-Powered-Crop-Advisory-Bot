from fastapi.testclient import TestClient
import pytest
from sqlalchemy import text

from app.db.models import ProductRecommendationRecord, ProductRecord
from app.db.mysql import MySQLDatabaseError, SessionLocal, get_engine, reset_mysql_engine
from app.main import app
from scripts.seed_products import VERIFIED_CATALOG, _matches_crop_and_disease, seed_products


def _require_mysql():
    reset_mysql_engine()
    try:
        engine = get_engine()
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
            if engine.dialect.name != "mysql":
                pytest.skip("Requires MySQL DATABASE_URL.")
    except MySQLDatabaseError:
        pytest.skip("MySQL database not configured in environment.")


def test_catalog_metadata_integrity_and_no_false_tomato_matches():
    assert len(VERIFIED_CATALOG) == 12
    categories = {item["product_category"] for item in VERIFIED_CATALOG}
    assert categories == {
        "Fertilizer & Soil Nutrient",
        "Biofertilizer & Biopesticide",
        "Neem-Based Product",
        "Crop Protection",
    }

    keys = {
        (item["product_name"].strip().lower(), item["manufacturer"].strip().lower())
        for item in VERIFIED_CATALOG
    }
    assert len(keys) == len(VERIFIED_CATALOG)

    # Confirm zero false matches for Tomato Early Blight:
    # Only Dhanuka M-45 and Amistar Top are officially matched; Antracol & Saaf must NOT match.
    matched_tomato_eb = [
        item["product_name"]
        for item in VERIFIED_CATALOG
        if _matches_crop_and_disease(ProductRecord(**item), "Tomato", "Early Blight")
    ]
    assert sorted(matched_tomato_eb) == ["Amistar Top", "Dhanuka M-45"]

    # Confirm unverified image URLs are None and verified ones use HTTPS.
    for item in VERIFIED_CATALOG:
        assert item["safety_precautions"] is None
        assert item["source"]
        if item["image_url"] is not None:
            assert item["image_url"].startswith("https://")


def test_seed_products_dry_run_and_idempotency():
    _require_mysql()
    session = SessionLocal()
    try:
        before_products = session.query(ProductRecord).count()
        before_recs = session.query(ProductRecommendationRecord).count()

        dry = seed_products(session, apply=False, link_existing_diagnoses=True)
        assert dry["mode"] == "dry-run"
        assert session.query(ProductRecord).count() == before_products
        assert session.query(ProductRecommendationRecord).count() == before_recs

        # If catalog is already seeded in MySQL, re-running --apply must insert 0 duplicates.
        if before_products >= len(VERIFIED_CATALOG):
            rerun = seed_products(session, apply=True, link_existing_diagnoses=True)
            assert rerun["products_inserted"] == 0
            assert rerun["products_skipped_existing"] == len(VERIFIED_CATALOG)
            assert rerun["recommendations_inserted"] == 0
            assert session.query(ProductRecord).count() == before_products
            assert session.query(ProductRecommendationRecord).count() == before_recs
    finally:
        session.close()


def test_seeded_products_api_matching_tomato_early_blight():
    _require_mysql()
    session = SessionLocal()
    try:
        seeded_count = session.query(ProductRecord).filter(ProductRecord.is_verified == True).count()  # noqa: E712
    finally:
        session.close()

    if seeded_count < len(VERIFIED_CATALOG):
        pytest.skip("Seed script has not been applied to this MySQL database yet.")

    client = TestClient(app)
    res = client.get("/api/products?verified_only=true&limit=100")
    assert res.status_code == 200
    body = res.json()
    assert body["total"] >= len(VERIFIED_CATALOG)

    match = client.get("/api/products/matching?crop=Tomato&disease=Early%20Blight")
    assert match.status_code == 200
    matched_names = sorted(p["product_name"] for p in match.json()["products"])
    assert "Amistar Top" in matched_names
    assert "Dhanuka M-45" in matched_names
    assert "Antracol" not in matched_names
    assert "Saaf" not in matched_names
