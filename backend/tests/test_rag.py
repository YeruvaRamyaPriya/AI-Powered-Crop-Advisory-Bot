from io import BytesIO
from pathlib import Path

import pymupdf
from fastapi.testclient import TestClient
import numpy as np
import pytest

from app.main import app
from app.rag.crop_relevance import detect_crops_in_text, validate_chunks_for_query_crops
from app.rag.document_loader import (
    DocumentLoadError,
    extract_pdf_from_bytes,
)
from app.rag.embedding_service import (
    BaseEmbeddingService,
    MultilingualE5EmbeddingService,
    format_e5_passage,
    format_e5_query,
)
from app.rag.quality_filter import classify_chunk_quality
from app.rag.retrieval_service import KnowledgeRetrievalService
from app.rag.text_chunker import (
    DEFAULT_CHUNK_OVERLAP_TOKENS,
    DEFAULT_CHUNK_SIZE_TOKENS,
    chunk_loaded_document,
    count_tokens,
    split_text_with_overlap,
)
from app.rag.vector_store import FAISSVectorStore
from app.routes import knowledge_routes

client = TestClient(app)


def _make_pdf_bytes(pages_text: list[str], title: str | None = None) -> bytes:
    doc = pymupdf.open()
    if title is not None:
        doc.set_metadata({"title": title})
    for text in pages_text:
        page = doc.new_page()
        if text:
            page.insert_textbox(pymupdf.Rect(40, 40, 555, 780), text, fontsize=9)
    buf = BytesIO()
    doc.save(buf)
    doc.close()
    return buf.getvalue()


def _make_scanned_image_only_pdf_bytes() -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    # Draw a black rectangle raster-like vector without any text layer
    page.draw_rect(pymupdf.Rect(50, 50, 300, 300), color=(0, 0, 0), fill=(0.2, 0.2, 0.2))
    buf = BytesIO()
    doc.save(buf)
    doc.close()
    return buf.getvalue()


class _DeterministicStubEmbedder(BaseEmbeddingService):
    """Lightweight keyword-projection embedder for isolated unit tests."""

    KEYWORDS = ("tomato", "pest", "aphid", "rice", "irrigation", "paddy", "soil", "nitrogen")

    @property
    def model_name(self) -> str:
        return "stub-e5-test"

    @property
    def is_loaded(self) -> bool:
        return True

    @property
    def dimension(self) -> int:
        return len(self.KEYWORDS) + 1

    def load(self) -> bool:
        return True

    def _embed_one(self, text: str) -> np.ndarray:
        low = text.lower()
        vec = np.zeros(self.dimension, dtype=np.float32)
        for i, kw in enumerate(self.KEYWORDS):
            vec[i] = float(low.count(kw) + (1.0 if kw in low else 0.0))
        vec[-1] = 0.05
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0 else vec

    def encode_passages(self, passages: list[str]) -> np.ndarray:
        return np.stack([self._embed_one(format_e5_passage(p)) for p in passages], axis=0)

    def encode_query(self, query: str) -> np.ndarray:
        return self._embed_one(format_e5_query(query)).reshape(1, -1)


def test_pdf_extraction_preserves_pages_skips_empty_and_detects_scanned():
    pdf_bytes = _make_pdf_bytes(
        [
            "Tomato early blight and whitefly prevention using healthy transplants and staking.",
            "   ",
            "Use drip irrigation in tomato plots and inspect lower leaves twice weekly.",
        ],
        title="Tomato IPM Field Guide",
    )
    loaded = extract_pdf_from_bytes(
        pdf_bytes=pdf_bytes,
        filename="tomato_ipm.pdf",
        source_organization="ICAR Extension",
        publication_date="2025-01-15",
        source_url="https://example.org/tomato-ipm.pdf",
    )
    assert loaded.document_title == "Tomato IPM Field Guide"
    assert loaded.total_pages == 3
    assert loaded.extracted_page_count == 2
    assert loaded.skipped_empty_page_count == 1
    assert [p.page_number for p in loaded.pages] == [1, 3]
    assert loaded.source_organization == "ICAR Extension"

    scanned_bytes = _make_scanned_image_only_pdf_bytes()
    with pytest.raises(DocumentLoadError) as exc_info:
        extract_pdf_from_bytes(scanned_bytes, filename="scanned_scan.pdf")
    assert exc_info.value.needs_ocr is True
    assert exc_info.value.error_code == "SCANNED_PDF_NEEDS_OCR"


def test_text_chunker_respects_token_targets_overlap_and_multilingual_unicode():
    # Build a ~1350-token paragraph
    sentence = (
        "Farmers should maintain balanced soil organic matter, prune infected tomato leaves early, "
        "inspect undersides of foliage for whiteflies, and irrigate regularly in morning hours. "
    )
    long_text = sentence * 50
    pieces = split_text_with_overlap(
        long_text,
        chunk_size_tokens=DEFAULT_CHUNK_SIZE_TOKENS,
        chunk_overlap_tokens=DEFAULT_CHUNK_OVERLAP_TOKENS,
    )
    assert len(pieces) >= 2
    for chunk_str, tok_cnt in pieces:
        assert chunk_str.strip()
        assert 80 <= tok_cnt <= 700

    # Check consecutive chunk overlap (tail of chunk 0 overlaps head of chunk 1)
    first_words = pieces[0][0].split()
    second_words = pieces[1][0].split()
    assert any(" ".join(first_words[-5:]) in pieces[1][0] or w in second_words[:40] for w in first_words[-15:])

    # Multilingual Telugu + Hindi script text must never produce U+FFFD replacement chars
    indic_text = ("టమాటా పంటలో తెగుళ్ల నివారణకు ఆరోగ్యకరమైన మొక్కలు నాటాలి. " * 40) + (
        "टमाटर की फसल में कीट प्रबंधन के लिए नियमित निरीक्षण करें। " * 40
    )
    indic_pieces = split_text_with_overlap(indic_text, chunk_size_tokens=520, chunk_overlap_tokens=85)
    assert len(indic_pieces) >= 1
    assert all("\ufffd" not in p[0] for p in indic_pieces)

    pdf_bytes = _make_pdf_bytes([sentence * 35], title="Multi Chunk Guide")
    loaded = extract_pdf_from_bytes(
        pdf_bytes,
        filename="multi.pdf",
        source_organization="KVK",
        publication_date="2024",
    )
    chunks = chunk_loaded_document(loaded)
    assert len(chunks) >= 2
    for c in chunks:
        assert c.document_title == "Multi Chunk Guide"
        assert c.page_number == 1
        assert c.source_organization == "KVK"
        assert c.publication_date == "2024"


@pytest.mark.anyio
async def test_api_ingest_duplicate_invalid_scanned_and_search_preserve_metadata(tmp_path: Path):
    docs_dir = tmp_path / "documents"
    proc_dir = tmp_path / "processed"
    vs_dir = tmp_path / "vector_store"

    store = FAISSVectorStore(store_dir=vs_dir)
    service = KnowledgeRetrievalService(
        embedding_service=_DeterministicStubEmbedder(),
        vector_store=store,
        documents_dir=docs_dir,
        processed_dir=proc_dir,
        min_similarity_score=0.50,
    )

    orig_service = knowledge_routes.knowledge_retrieval_service
    knowledge_routes.knowledge_retrieval_service = service
    try:
        # 1. Invalid extension
        bad_ext = client.post(
            "/api/knowledge/ingest",
            files={"file": ("notes.txt", b"hello", "text/plain")},
        )
        assert bad_ext.status_code == 415

        # 2. Empty PDF
        empty_pdf = client.post(
            "/api/knowledge/ingest",
            files={"file": ("empty.pdf", b"", "application/pdf")},
        )
        assert empty_pdf.status_code == 400
        assert empty_pdf.json()["error_code"] == "EMPTY_FILE"

        # 3. Corrupted PDF
        corrupt_pdf = client.post(
            "/api/knowledge/ingest",
            files={"file": ("broken.pdf", b"%PDF-broken-payload", "application/pdf")},
        )
        assert corrupt_pdf.status_code == 400
        assert corrupt_pdf.json()["error_code"] == "CORRUPTED_PDF"

        # 4. Scanned PDF needing OCR
        scanned = _make_scanned_image_only_pdf_bytes()
        scan_res = client.post(
            "/api/knowledge/ingest",
            files={"file": ("scan.pdf", scanned, "application/pdf")},
        )
        assert scan_res.status_code == 422
        assert scan_res.json()["needs_ocr"] is True
        assert scan_res.json()["indexing_status"] == "needs_ocr"

        # 5. Valid PDF ingestion
        pdf1 = _make_pdf_bytes(
            [
                "Tomato pest management: remove aphid colonies early, maintain neem-free sticky traps, and prune diseased foliage.",
                "Rice paddy irrigation: keep shallow standing water during vegetative growth and drain before harvest.",
            ],
            title="Crop Guide 2025",
        )
        ingest1 = client.post(
            "/api/knowledge/ingest",
            files={"file": ("crop_guide.pdf", pdf1, "application/pdf")},
            data={
                "source_organization": "ANGRAU Extension",
                "publication_date": "2025",
                "source_url": "https://example.org/crop-guide",
            },
        )
        assert ingest1.status_code == 200
        body1 = ingest1.json()
        assert body1["success"] is True
        assert body1["extracted_page_count"] == 2
        assert body1["chunk_count"] >= 2
        assert body1["indexing_status"] == "indexed"
        assert (docs_dir / "crop_guide.pdf").exists()

        # 6. Duplicate upload prevented cleanly
        dup_res = client.post(
            "/api/knowledge/ingest",
            files={"file": ("crop_guide_copy.pdf", pdf1, "application/pdf")},
        )
        assert dup_res.status_code == 409
        assert dup_res.json()["duplicate_detected"] is True

        # 7. Upload a distinct PDF with identical filename -> original PDF must NOT be overwritten
        pdf2 = _make_pdf_bytes(
            ["Soil health management includes testing nitrogen phosphorus potassium before planting."],
            title="Soil Health Bulletin",
        )
        ingest2 = client.post(
            "/api/knowledge/ingest",
            files={"file": ("crop_guide.pdf", pdf2, "application/pdf")},
        )
        assert ingest2.status_code == 200
        assert (docs_dir / "crop_guide.pdf").read_bytes() == pdf1
        assert len(list(docs_dir.glob("*.pdf"))) == 2

        # 8. Search returns tomato pest page with provenance metadata and NO local paths
        search_res = client.post(
            "/api/knowledge/search",
            json={"query": "How should I manage tomato pests and aphids?", "top_k": 3},
        )
        assert search_res.status_code == 200
        sbody = search_res.json()
        assert sbody["total_results"] >= 1
        top_hit = sbody["results"][0]
        assert top_hit["document_title"] == "Crop Guide 2025"
        assert top_hit["page_number"] == 1
        assert top_hit["source_organization"] == "ANGRAU Extension"
        assert top_hit["source_url"] == "https://example.org/crop-guide"
        assert str(tmp_path) not in search_res.text

        # 9. Query with no sufficiently relevant match returns empty list
        irrelevant = client.post(
            "/api/knowledge/search",
            json={"query": "quantum aerospace superconductor turbines", "top_k": 3},
        )
        assert irrelevant.status_code == 200
        assert irrelevant.json()["total_results"] == 0
        assert irrelevant.json()["results"] == []

        # 10. Reload store from disk and rebuild index cleanly
        reloaded_store = FAISSVectorStore(store_dir=vs_dir)
        assert reloaded_store.total_documents == 2
        assert reloaded_store.total_vectors == store.total_vectors
        rebuilt = reloaded_store.rebuild_index(_DeterministicStubEmbedder(), documents_dir=docs_dir)
        assert rebuilt["documents"] == 2
        assert rebuilt["chunks"] >= 3
    finally:
        knowledge_routes.knowledge_retrieval_service = orig_service


def test_real_multilingual_e5_embedding_and_english_hindi_telugu_retrieval(tmp_path: Path):
    """
    Integration test using real intfloat/multilingual-e5-small model cached locally on CPU
    for English, Hindi, and Telugu retrieval over ingested agricultural passages.
    """
    assert format_e5_passage("Tomato pest guide") == "passage: Tomato pest guide"
    assert format_e5_query("టమాటా") == "query: టమాటా"

    embedder = MultilingualE5EmbeddingService()
    assert embedder.load() is True
    assert embedder.is_loaded is True
    assert embedder.dimension == 384

    vec = embedder.encode_query("How to prevent pests in tomato crops?")
    assert vec.shape == (1, 384)
    assert abs(float(np.linalg.norm(vec[0])) - 1.0) < 1e-4

    store = FAISSVectorStore(store_dir=tmp_path / "vs")
    rag = KnowledgeRetrievalService(
        embedding_service=embedder,
        vector_store=store,
        documents_dir=tmp_path / "docs",
        processed_dir=tmp_path / "proc",
        min_similarity_score=0.75,
    )

    tomato_pdf = _make_pdf_bytes(
        [
            "Integrated Pest Management for Tomato: regularly scout tomato plants for fruit borer, "
            "whiteflies, and aphids. Use pheromone traps, healthy nursery seedlings, and remove damaged leaves.",
        ],
        title="Tomato Pest Manual",
    )
    rice_pdf = _make_pdf_bytes(
        [
            "Water and Irrigation Management in Paddy Rice: maintain alternate wetting and drying "
            "in rice fields and ensure good drainage prior to harvesting mature grain.",
        ],
        title="Rice Irrigation Manual",
    )

    doc_t = extract_pdf_from_bytes(tomato_pdf, "tomato.pdf", document_title="Tomato Pest Manual")
    doc_r = extract_pdf_from_bytes(rice_pdf, "rice.pdf", document_title="Rice Irrigation Manual")
    chunks_t = chunk_loaded_document(doc_t)
    chunks_r = chunk_loaded_document(doc_r)

    store.add_document_chunks(
        {"file_hash": doc_t.file_hash, "filename": doc_t.filename, "document_title": doc_t.document_title},
        chunks_t,
        embedder.encode_passages([c.text for c in chunks_t]),
    )
    store.add_document_chunks(
        {"file_hash": doc_r.file_hash, "filename": doc_r.filename, "document_title": doc_r.document_title},
        chunks_r,
        embedder.encode_passages([c.text for c in chunks_r]),
    )

    # English query -> Tomato Pest Manual ranks #1
    res_en = rag.search_knowledge("How should I manage pests in tomato crops?", top_k=2)
    assert res_en.total_results >= 1
    assert res_en.results[0].document_title == "Tomato Pest Manual"

    # Hindi query -> Tomato Pest Manual ranks #1
    res_hi = rag.search_knowledge("टमाटर की फसल में कीटों का नियंत्रण कैसे करें?", top_k=2)
    assert res_hi.total_results >= 1
    assert res_hi.results[0].document_title == "Tomato Pest Manual"

    # Telugu query -> Rice Irrigation Manual ranks #1
    res_te = rag.search_knowledge("వరి పంటలో నీటి యాజమాన్యం ఎలా చేయాలి?", top_k=2)
    assert res_te.total_results >= 1
    assert res_te.results[0].document_title == "Rice Irrigation Manual"

    # Irrelevant out-of-domain query -> empty result returned cleanly
    res_irr = rag.search_knowledge("quantum aerospace superconductor turbines", top_k=2)
    assert res_irr.total_results == 0
    assert res_irr.results == []


def test_quality_filter_excludes_boilerplate_and_preserves_useful_content():
    cover = classify_chunk_quality(
        "1\nAESA based IPM - Tomato\nDepartment of Agriculture and Cooperation\n"
        "Ministry of Agriculture\nGovernment of India\nDirectorate of Plant Protection\n"
        "Quarantine and Storage\nAESA BASED IPM Package No. 18"
    )
    assert cover.exclude_from_results is True
    assert cover.content_category == "cover_page"

    credits_text = classify_chunk_quality(
        "The AESA based IPM - Tomato was compiled by the NIPHM working group.\n"
        "Chairman: Dr. K. Satyagopal\nVice-Chairmen: Dr. S. N. Sushil\n"
        "Contributions by External Experts: Dr. A. Krishnamurthy, Prof. S. Sreedharan"
    )
    assert credits_text.exclude_from_results is True
    assert credits_text.content_category == "contributor_credits"

    toc = classify_chunk_quality(
        "7\nContents\nI. Pests\nII. AESA based IPM\nIII. Ecological engineering\n"
        "IV. Crop stage-wise IPM\nV. Rodent pest management\nVIII. Description of diseases\n"
        "XII. Safety measures"
    )
    assert toc.exclude_from_results is True
    assert toc.content_category == "table_of_contents"

    refs_only = classify_chunk_quality(
        "94\nhttp://www.haifa-group.com/files/Guides/tomato/Tomato.pdf\n"
        "http://www.ipm.ucdavis.edu/PMG/r783301511.html\n"
        "http://www.omafra.gov.on.ca/english/crops/facts/00-055.htm\n"
        "Olson, S. M. 2012. University of Florida."
    )
    assert refs_only.exclude_from_results is True
    assert refs_only.content_category == "bibliography"

    stub = classify_chunk_quality("70\n2. Bacterial fruit & leaf spot and canker")
    assert stub.exclude_from_results is True
    assert stub.content_category == "short_stub"

    # Useful whitefly biology + damage symptoms WITH photo credit URLs MUST be preserved
    useful_with_urls = classify_chunk_quality(
        "54\nWhitefly, Bemisia tabaci\n"
        "http://www.forestryimages.org/browse/detail.cfm?imgnum=2511050\n"
        "http://www.fera.defra.gov.uk/plants/publications/documents/factsheets/bemisia.pdf\n"
        "http://www.entomology.umn.edu/cues/inter/inmine/Whitefg.html\n"
        "Damage symptoms:\n• Chlorotic spots\n• Yellowing\n"
        "• Downward curling and drying of leaves.\n• Vector of tomato leaf curl disease."
    )
    assert useful_with_urls.exclude_from_results is False
    assert useful_with_urls.quality_status == "indexed"
    assert useful_with_urls.ranking_adjustment > 0

    # Useful spraying safety precautions followed by References section -> down-ranked, NOT excluded
    mixed_safety_refs = classify_chunk_quality(
        "93\n7. Do not smoke, chew or eat while undertaking the spraying operation.\n"
        "8. Operator should take proper bath with soap after completing spraying.\n"
        "9. Do not blow the nozzle with mouth for any blockages.\n"
        "XVIII. References\n"
        "http://www.agritech.tnau.ac.in\nhttp://www.nhm.nic.in\n"
        "http://www.avrdc.org\nhttp://www.iihr.ernet.in\nhttp://www.angrau.ac.in"
    )
    assert mixed_safety_refs.exclude_from_results is False
    assert mixed_safety_refs.quality_status == "low_value_downranked"
    assert mixed_safety_refs.ranking_adjustment < 0


def test_retrieval_ranks_agricultural_ipm_above_boilerplate(tmp_path: Path):
    embedder = _DeterministicStubEmbedder()
    store = FAISSVectorStore(store_dir=tmp_path / "vs")
    rag = KnowledgeRetrievalService(
        embedding_service=embedder,
        vector_store=store,
        documents_dir=tmp_path / "docs",
        processed_dir=tmp_path / "proc",
        min_similarity_score=0.50,
    )

    boilerplate_plus_ipm_pdf = _make_pdf_bytes(
        [
            "AESA based IPM - Tomato\nDepartment of Agriculture and Cooperation\n"
            "Ministry of Agriculture\nGovernment of India\nAESA BASED IPM Package No. 18",
            "Tomato Pest Guide\nhttp://example.org/1\nhttp://example.org/2\n"
            "http://example.org/3\nhttp://example.org/4",
            "Cultural control and biological control for tomato pests:\n"
            "Damage symptoms include bored fruits caused by Helicoverpa armigera larvae.\n"
            "Use pheromone traps, yellow sticky traps for whitefly, and biological control agents.",
        ],
        title="Tomato IPM Test Doc",
    )
    loaded = extract_pdf_from_bytes(boilerplate_plus_ipm_pdf, "tomato_opt.pdf")
    chunks = chunk_loaded_document(loaded)
    assert len(chunks) == 3

    store.add_document_chunks(
        {"file_hash": loaded.file_hash, "filename": loaded.filename, "document_title": loaded.document_title},
        chunks,
        embedder.encode_passages([c.text for c in chunks]),
    )

    # Filtered search must return ONLY the genuine IPM body chunk (page 3)
    res = rag.search_knowledge("What tomato pest management and aphid practices are used?", top_k=5)
    assert res.total_results == 1
    assert res.results[0].page_number == 3
    assert "Cultural control" in res.results[0].chunk_text
    assert res.results[0].content_category == "agricultural_guidance"

    # Unfiltered baseline comparison retains boilerplate pages
    raw_res = rag.search_knowledge(
        "What tomato pest management and aphid practices are used?",
        top_k=5,
        apply_quality_filter=False,
    )
    assert raw_res.total_results == 3


def test_multilingual_crop_detection_and_mismatch_filtering(tmp_path: Path):
    assert "tomato" in detect_crops_in_text("How to manage tomato pests?")
    assert "tomato" in detect_crops_in_text("टमाटर की फसल में कीट नियंत्रण")
    assert "tomato" in detect_crops_in_text("టమాటా పంటలో పురుగులు")
    assert "saffron" in detect_crops_in_text("How to cultivate saffron in Ladakh?")
    assert "saffron" in detect_crops_in_text("केसर की खेती")
    assert "saffron" in detect_crops_in_text("కుంకుమపువ్వు సాగు")
    assert "rice" in detect_crops_in_text("వరికి నీరు పెట్టడం")
    # Ensure non-crop words like "diagram" or "price" do not false-trigger crops
    assert detect_crops_in_text("Soil organic matter diagram and market price") == set()

    # Incidental trap-crop mention inside a Tomato-titled manual must NOT validate Saffron/Sorghum queries
    embedder = _DeterministicStubEmbedder()
    store = FAISSVectorStore(store_dir=tmp_path / "vs_crop")
    rag = KnowledgeRetrievalService(
        embedding_service=embedder,
        vector_store=store,
        documents_dir=tmp_path / "docs_crop",
        processed_dir=tmp_path / "proc_crop",
        min_similarity_score=0.50,
    )
    tomato_only = _make_pdf_bytes(
        [
            "Tomato pest management: use marigold or sorghum as border crop around tomato plants, "
            "monitor pests weekly, and maintain healthy nursery seedlings.",
        ],
        title="AESA based IPM - Tomato (Package No. 18)",
    )
    loaded = extract_pdf_from_bytes(tomato_only, "Tomato_IPM.pdf")
    chunks = chunk_loaded_document(loaded)
    store.add_document_chunks(
        {"file_hash": loaded.file_hash, "filename": loaded.filename, "document_title": loaded.document_title},
        chunks,
        embedder.encode_passages([c.text for c in chunks]),
    )

    # Matching Tomato query -> 1 hit
    assert rag.search_knowledge("tomato pests", top_k=3).total_results == 1
    # Sorghum query against Tomato-titled manual -> rejected cleanly
    assert rag.search_knowledge("sorghum pest management", top_k=3).total_results == 0
    # General non-crop query -> preserved cleanly
    assert rag.search_knowledge("pest management weekly monitoring", top_k=3).total_results == 1


def test_quality_filter_dotted_toc_and_citation_blocks():
    dotted_toc = (
        "Table of Contents\n"
        "I. Crops, stage-wise major pests....... 10\n"
        "II. Insect pests of rice....... 14\n"
        "III. Diseases of rice....... 22"
    )
    toc_res = classify_chunk_quality(dotted_toc)
    assert toc_res.exclude_from_results is True
    assert toc_res.content_category == "table_of_contents"
    assert "dotted_leader_table_of_contents" in toc_res.reasons

    citation_block = (
        "Citation : NIPHM & NCIPM (2014). AESA based IPM - Rice\n"
        "Cover picture : Field crops\n"
        "Compiled by : Directorate of Plant Protection\n"
        "Published by : NIPHM, Hyderabad\n"
        "Year : 2014\n"
        "Copies : 1000\n"
        "© 2014 NIPHM"
    )
    cit_res = classify_chunk_quality(citation_block)
    assert cit_res.exclude_from_results is True
    assert cit_res.content_category == "contributor_credits"
    assert "citation_or_compiler_credits_block" in cit_res.reasons

    # Fill-in-the-blank field observation form with dots (no trailing page numbers) must stay indexed
    field_chart = (
        "Model AESA chart\n"
        "Date : ........ Village : ........ Farmer Name : ........ Crop : Rice\n"
        "Monitor pests and natural enemies weekly in the crop field for biological control "
        "and irrigation decisions based on plant health and crop stage."
    )
    chart_res = classify_chunk_quality(field_chart)
    assert chart_res.exclude_from_results is False
    assert chart_res.quality_status == "indexed"

    # Genuine numbered IPM guidance mentioning a citation must remain indexed
    numbered_guidance = (
        "3.4. Mechanical Practices\n"
        "Hand-pick egg masses of yellow stem borer and clip rice seedling tips before transplanting "
        "to reduce pest incidence. Maintain clean bunds and monitor fields weekly for natural enemies "
        "and biological control. (Citation: NCIPM Rice IPM Manual, 2014)."
    )
    guid_res = classify_chunk_quality(numbered_guidance)
    assert guid_res.exclude_from_results is False
    assert guid_res.quality_status == "indexed"
    assert guid_res.content_category == "agricultural_guidance"


def test_crop_aware_rice_tomato_cross_crop_and_general_retrieval(tmp_path: Path):
    embedder = _DeterministicStubEmbedder()
    store = FAISSVectorStore(store_dir=tmp_path / "vs_p32")
    rag = KnowledgeRetrievalService(
        embedding_service=embedder,
        vector_store=store,
        documents_dir=tmp_path / "docs_p32",
        processed_dir=tmp_path / "proc_p32",
        min_similarity_score=0.50,
    )

    tomato_pdf = _make_pdf_bytes(
        [
            "Contents\nI. Tomato insect pests....... 10\nII. Tomato disease management....... 18",
            "Tomato pest management: inspect tomato leaves for aphid colonies and conserve "
            "natural enemies using yellow sticky traps and integrated pest management.",
        ],
        title="AESA based IPM - Tomato",
    )
    rice_pdf = _make_pdf_bytes(
        [
            "Citation : NIPHM & NCIPM (2014). AESA based IPM - Rice\n"
            "Compiled by : NIPHM Team\nPublished by : NIPHM\nYear : 2014\n© 2014 NIPHM",
            "Contents\nI. Rice pest management....... 12\nII. Paddy diseases....... 22",
            "3.4. Mechanical Practices for rice: clip rice seedling tips before paddy transplanting, "
            "manage soil and irrigation drainage, and monitor rice insect pests weekly.",
            "General soil and nitrogen management with balanced irrigation and field scouting for pests.",
        ],
        title="AESA based IPM - Rice",
    )

    for fname, raw in [("Tomato.pdf", tomato_pdf), ("Rice.pdf", rice_pdf)]:
        loaded = extract_pdf_from_bytes(raw, fname)
        chunks = chunk_loaded_document(loaded)
        store.add_document_chunks(
            {"file_hash": loaded.file_hash, "filename": loaded.filename, "document_title": loaded.document_title},
            chunks,
            embedder.encode_passages([c.text for c in chunks]),
        )

    rice_hits = rag.search_knowledge("rice pest paddy irrigation", top_k=5)
    assert rice_hits.total_results >= 1
    assert all(r.document_title == "AESA based IPM - Rice" for r in rice_hits.results)
    assert all(r.page_number >= 3 for r in rice_hits.results)

    tomato_hits = rag.search_knowledge("tomato aphid pest", top_k=5)
    assert tomato_hits.total_results == 1
    assert tomato_hits.results[0].document_title == "AESA based IPM - Tomato"
    assert tomato_hits.results[0].page_number == 2

    cross_hits = rag.search_knowledge("saffron pest irrigation", top_k=5)
    assert cross_hits.total_results == 0

    general_hits = rag.search_knowledge("soil nitrogen irrigation pest", top_k=5)
    assert general_hits.total_results >= 1


def test_quality_filter_excludes_bulleted_bibliography_and_google_urls():
    bullet_refs = (
        "82\n"
        "XVIII. REFERENCES\n"
        "• Sharrow, S. H. 1990. Defoliation effects on biomass yield components of winter wheat. "
        "Can. J. Plant Sci. 70: 1191-94\n"
        "• Walmsley, M. R., Capinera, J. L. 1987. Growth of blue grama and western wheatgrass "
        "following grasshopper defoliation. J. Kansas Entomol. Soc. 60:51-57"
    )
    ref_res = classify_chunk_quality(bullet_refs)
    assert ref_res.exclude_from_results is True
    assert ref_res.content_category == "bibliography"

    bullet_google_urls = (
        "MU5S_M8PrrQfBpYGoCw&ved=0CAkQ_AUoAQ&biw=1280&bih=656#\n"
        "• https://www.google.co.in/search?q=hill+bunt&espv=210&es_sm=93\n"
        "• https://www.google.co.in/search?q=karnal+bunt+of+wheat&espv=210&es_sm=93"
    )
    url_res = classify_chunk_quality(bullet_google_urls)
    assert url_res.exclude_from_results is True
    assert url_res.content_category == "bibliography"

    # Genuine agricultural prose with inline citations or bulleted IPM measures must stay indexed
    wheat_prose = (
        "However, with late emerging wheat, high tiller production is less likely. "
        "A healthy wheat plant will typically have 3-5 tillers depending on growing conditions "
        "(Smith et al., 2002; Kumar, 2008). Monitor aphid colonies weekly during vegetative growth "
        "and conserve natural enemies in the field."
    )
    prose_res = classify_chunk_quality(wheat_prose)
    assert prose_res.exclude_from_results is False
    assert prose_res.quality_status == "indexed"


def test_wheat_tomato_rice_cotton_crop_validation_and_retrieval(tmp_path: Path):
    assert "wheat" in detect_crops_in_text("What are the major insect pests affecting wheat?")
    assert "wheat" in detect_crops_in_text("गेहूं की फसल में प्रमुख कीट कौन से हैं?")
    assert "wheat" in detect_crops_in_text("గోధుమ పంటలో ప్రధానమైన పురుగులు ఏవి?")
    assert "cotton" in detect_crops_in_text("What are the major pests affecting cotton?")

    embedder = _DeterministicStubEmbedder()
    store = FAISSVectorStore(store_dir=tmp_path / "vs_p33")
    rag = KnowledgeRetrievalService(
        embedding_service=embedder,
        vector_store=store,
        documents_dir=tmp_path / "docs_p33",
        processed_dir=tmp_path / "proc_p33",
        min_similarity_score=0.50,
    )

    tomato_pdf = _make_pdf_bytes(
        [
            "Tomato pest management: monitor tomato aphid pests and spray botanical formulations safely.",
        ],
        title="AESA based IPM - Tomato (Package No. 18)",
    )
    rice_pdf = _make_pdf_bytes(
        [
            "Rice pest management: monitor paddy irrigation drainage and stem borer pest stages weekly.",
        ],
        title="Integrated Pest Management Package for Rice",
    )
    wheat_pdf = _make_pdf_bytes(
        [
            "82\nXVIII. REFERENCES\n"
            "https://example.org/wheat-aphid-ref1\n"
            "https://example.org/wheat-pest-ref2\n"
            "https://example.org/wheat-soil-ref3\n"
            "https://example.org/wheat-ipm-ref4",
            "Wheat aphid pest management: aphids suck sap from wheat ears and leaves; "
            "monitor wheat soil nutrition, irrigation timing, and natural enemies weekly.",
        ],
        title="AESA based IPM - Wheat",
    )

    for fname, raw in [("Tomato.pdf", tomato_pdf), ("Rice.pdf", rice_pdf), ("Wheat.pdf", wheat_pdf)]:
        loaded = extract_pdf_from_bytes(raw, fname)
        chunks = chunk_loaded_document(loaded)
        store.add_document_chunks(
            {"file_hash": loaded.file_hash, "filename": loaded.filename, "document_title": loaded.document_title},
            chunks,
            embedder.encode_passages([c.text for c in chunks]),
        )

    wheat_hits = rag.search_knowledge("wheat aphid pest soil", top_k=5)
    assert wheat_hits.total_results == 1
    assert wheat_hits.results[0].document_title == "AESA based IPM - Wheat"
    assert wheat_hits.results[0].page_number == 2

    tomato_hits = rag.search_knowledge("tomato aphid pest", top_k=5)
    assert tomato_hits.total_results == 1
    assert tomato_hits.results[0].document_title == "AESA based IPM - Tomato (Package No. 18)"

    rice_hits = rag.search_knowledge("rice pest paddy irrigation", top_k=5)
    assert rice_hits.total_results == 1
    assert rice_hits.results[0].document_title == "Integrated Pest Management Package for Rice"

    cotton_hits = rag.search_knowledge("cotton aphid pest", top_k=5)
    assert cotton_hits.total_results == 0

    general_hits = rag.search_knowledge("pest irrigation soil", top_k=5)
    assert general_hits.total_results >= 1


def test_quality_filter_excludes_standalone_citation_author_block():
    potato_citation = (
        "Citation\n"
        "Satyagopal, K., S.N. Sushil, P. Jeyakumar, G. Shankar, O. P.\n"
        "Sharma, S.K. Sain, D.R. Boina, N. Srinivasa Rao, B.S. Sunanda.\n"
        "2014. AESA based IPM package for Potato. pp 62.\n"
        "Front cover picture: Model AESA chart for Potato\n"
        "Published by: National Institute of Plant Health Management.\n"
        "For internal circulation only. Not for sale.\n"
        "Printed at Balaji Scan Pvt. Ltd., Hyderabad."
    )
    res = classify_chunk_quality(potato_citation)
    assert res.exclude_from_results is True
    assert res.content_category == "contributor_credits"
    assert "citation_or_compiler_credits_block" in res.reasons


def test_phase34_crop_lexicon_and_boundary_precision():
    # Expanded NIPHM crop families (EN / HI / TE)
    assert detect_crops_in_text("What are the major pests in amla?") == {"amla"}
    assert detect_crops_in_text("कपास की फसल में कीट") == {"cotton"}
    assert detect_crops_in_text("పత్తి పంటలో పురుగులు") == {"cotton"}
    assert detect_crops_in_text("What IPM practices are recommended for tea?") == {"tea"}
    assert detect_crops_in_text("AESA based IPM – Safflower") == {"safflower"}
    assert detect_crops_in_text("AESA based IPM – Cruciferous Vegetables (Cabbage, Cauliflower)") >= {
        "cabbage",
        "cauliflower",
    }

    # Boundary isolation checks
    assert detect_crops_in_text("AESA based IPM - Custard Apple") == {"custard_apple"}
    assert detect_crops_in_text("काली मिर्च की फसल में प्रमुख कीट कौन से हैं?") == {"black_pepper"}
    assert detect_crops_in_text("AESA based IPM - Pigeon Pea") == {"pigeon_pea"}
    assert detect_crops_in_text("See Fig. 1 for stem borer life cycle in maize") == {"maize"}

    # Un-ingested crops remain cleanly detectable
    assert detect_crops_in_text("जौ की फसल में कीट") == {"barley"}
    assert detect_crops_in_text("What are the pests of finger millet?") == {"finger_millet"}


def test_phase34_live_faiss_multicrop_and_preservation():
    rag = knowledge_routes.knowledge_retrieval_service
    if rag.vector_store.total_vectors < 6000:
        pytest.skip("Full 82-document FAISS index not present in this environment.")

    assert rag.vector_store.total_vectors == 6178

    # Apple vs Custard Apple isolation across languages
    apple_res = rag.search_knowledge("What are the major insect pests affecting apple?", top_k=5)
    assert apple_res.total_results >= 1
    assert all(r.document_name == "NIPHM_Apple_IPM.pdf" for r in apple_res.results)

    custard_res = rag.search_knowledge("What are the major insect pests affecting custard apple?", top_k=5)
    assert custard_res.total_results >= 1
    assert all(r.document_name == "NIPHM_CustardApple_IPM.pdf" for r in custard_res.results)

    # Hindi Black Pepper ("काली मिर्च") must isolate to Black Pepper and never match Chilli
    bp_hi = rag.search_knowledge("काली मिर्च की फसल में प्रमुख कीट कौन से हैं?", top_k=5)
    assert bp_hi.total_results >= 1
    assert all(r.document_name == "NIPHM_Blackpepper_IPM.pdf" for r in bp_hi.results)

    # Potato Hindi query must NOT surface page-4 standalone Citation block
    pot_hi = rag.search_knowledge("आलू की फसल में प्रमुख कीट कौन से हैं?", top_k=5)
    assert pot_hi.total_results >= 1
    assert all(r.document_name == "NIPHM_Potato_IPM.pdf" and r.page_number != 4 for r in pot_hi.results)

    # Preserved existing Tomato, Rice, Wheat isolation
    for fn, q in [
        ("NIPHM_Tomato_AESA_IPM.pdf", "What are the major insect pests affecting tomato?"),
        ("NIPHM_Rice_IPM.pdf", "What are the major insect pests affecting rice?"),
        ("NIPHM_Wheat_IPM.pdf", "What are the major insect pests affecting wheat?"),
    ]:
        hit = rag.search_knowledge(q, top_k=3)
        assert hit.total_results >= 1
        assert all(r.document_name == fn for r in hit.results)

    # Un-ingested crops reject cleanly
    for q in [
        "What are the major insect pests affecting barley?",
        "How do I cultivate saffron in Ladakh?",
        "What are the pests affecting finger millet?",
    ]:
        miss = rag.search_knowledge(q, top_k=5)
        assert miss.total_results == 0

    # General agricultural safety retrieves multi-document grounded advice
    safety = rag.search_knowledge("What safety precautions should farmers follow while spraying pesticides?", top_k=5)
    assert safety.total_results >= 2
    assert len({r.document_name for r in safety.results}) >= 2



