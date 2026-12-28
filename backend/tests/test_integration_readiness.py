from fastapi.testclient import TestClient

from app.main import app, get_cors_allowed_origins
from app.routes import chat_routes, disease_routes, knowledge_routes, plant_routes

client = TestClient(app)


def test_all_documented_endpoints_registered_and_singletons_shared():
    openapi_paths = app.openapi()["paths"]
    expected = [
        ("/", "get"),
        ("/health", "get"),
        ("/api/plant/identify", "post"),
        ("/api/disease/supported-crops", "get"),
        ("/api/disease/detect", "post"),
        ("/api/chat/message", "post"),
        ("/api/knowledge/ingest", "post"),
        ("/api/knowledge/search", "post"),
    ]
    for path, method in expected:
        assert path in openapi_paths and method in openapi_paths[path], (
            f"Missing OpenAPI route {method.upper()} {path}"
        )

    # Verify singletons are reused without duplicate model or FAISS loading
    assert disease_routes.plant_identification_service is plant_routes.plant_identification_service
    assert disease_routes.groq_chat_service is chat_routes.groq_chat_service
    assert chat_routes.groq_chat_service._retrieval_service is knowledge_routes.knowledge_retrieval_service
    assert disease_routes.disease_detection_service.retrieval_service is knowledge_routes.knowledge_retrieval_service


def test_cors_allows_local_vite_and_blocks_wildcard_or_untrusted_origins(monkeypatch):
    # 1. Local Vite preflight passes for both 5173 and 5174 origins (localhost and 127.0.0.1)
    for origin in (
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5174",
    ):
        preflight = client.options(
            "/api/disease/detect",
            headers={
                "Origin": origin,
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "Content-Type, Authorization",
            },
        )
        assert preflight.status_code == 200
        assert preflight.headers.get("access-control-allow-origin") == origin
        allowed_headers = {
            h.strip().lower()
            for h in (preflight.headers.get("access-control-allow-headers") or "").split(",")
            if h.strip()
        }
        assert {"content-type", "authorization"}.issubset(allowed_headers)

    # Verify auth & workspace endpoints also respond with CORS headers for localhost:5174
    auth_preflight = client.options(
        "/api/auth/login",
        headers={
            "Origin": "http://localhost:5174",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "Content-Type, Authorization",
        },
    )
    assert auth_preflight.status_code == 200
    assert auth_preflight.headers.get("access-control-allow-origin") == "http://localhost:5174"
    assert "POST" in (auth_preflight.headers.get("access-control-allow-methods") or "")
    assert "PATCH" in (auth_preflight.headers.get("access-control-allow-methods") or "")
    assert "DELETE" in (auth_preflight.headers.get("access-control-allow-methods") or "")

    # 2. Untrusted external origin receives no ACAO header
    res_bad = client.get("/health", headers={"Origin": "https://untrusted.example.com"})
    assert res_bad.status_code == 200
    assert "access-control-allow-origin" not in res_bad.headers

    # 3. Environment helper never enables wildcard '*' and enforces explicit production origins
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.delenv("CORS_ALLOWED_ORIGINS", raising=False)
    assert get_cors_allowed_origins() == []

    monkeypatch.setenv("CORS_ALLOWED_ORIGINS", '*, "https://app.krishimitra.example/", \'https://ai-chatbot-nine-blue-59.vercel.app/\'')
    assert get_cors_allowed_origins() == [
        "https://app.krishimitra.example",
        "https://ai-chatbot-nine-blue-59.vercel.app",
    ]


def test_cors_preflight_and_unhandled_500_include_vercel_origin_header(monkeypatch):
    from fastapi import FastAPI
    from fastapi.middleware.cors import CORSMiddleware
    from app.main import _SafeErrorMiddleware

    vercel_origin = "https://ai-chatbot-nine-blue-59.vercel.app"
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("CORS_ALLOWED_ORIGINS", vercel_origin)
    allowed = get_cors_allowed_origins()
    assert allowed == [vercel_origin]

    probe_app = FastAPI()
    probe_app.add_middleware(_SafeErrorMiddleware)
    probe_app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "Accept", "Authorization"],
    )

    @probe_app.get("/api/auth/me")
    def _me():
        return {"ok": True}

    @probe_app.get("/api/boom")
    def _boom():
        raise RuntimeError("sensitive internal detail")

    probe_client = TestClient(probe_app, raise_server_exceptions=False)
    preflight = probe_client.options(
        "/api/auth/me",
        headers={
            "Origin": vercel_origin,
            "Access-Control-Request-Method": "GET",
            "Access-Control-Request-Headers": "Authorization, Content-Type",
        },
    )
    assert preflight.status_code == 200
    assert preflight.headers.get("access-control-allow-origin") == vercel_origin

    err_res = probe_client.get("/api/boom", headers={"Origin": vercel_origin})
    assert err_res.status_code == 500
    assert err_res.headers.get("access-control-allow-origin") == vercel_origin
    assert "sensitive internal detail" not in err_res.text
    assert err_res.json()["error"] == "internal_server_error"


def test_lifespan_skips_eager_ai_model_loading_and_caps_cpu_threads(monkeypatch):
    import os
    import sys

    monkeypatch.setattr(plant_routes.plant_classifier, "_is_loaded", False)
    monkeypatch.setattr(disease_routes.disease_classifier, "_loaded", False)
    monkeypatch.setattr(knowledge_routes.knowledge_retrieval_service.embedding_service, "_is_loaded", False)
    monkeypatch.setattr(knowledge_routes.knowledge_retrieval_service.vector_store, "_is_loaded", False)

    def _forbid_preload():
        raise AssertionError("AI model must not be eagerly loaded during FastAPI lifespan startup.")

    monkeypatch.setattr(plant_routes.plant_classifier, "load", _forbid_preload)
    monkeypatch.setattr(disease_routes.disease_classifier, "load", _forbid_preload)
    monkeypatch.setattr(
        knowledge_routes.knowledge_retrieval_service.embedding_service,
        "load",
        _forbid_preload,
    )

    with TestClient(app) as startup_client:
        health = startup_client.get("/health")
        assert health.status_code == 200
        assert health.json() == {"status": "healthy"}
        assert plant_routes.plant_classifier.is_loaded is False
        assert disease_routes.disease_classifier.is_loaded is False
        assert knowledge_routes.knowledge_retrieval_service.embedding_service.is_loaded is False
        assert knowledge_routes.knowledge_retrieval_service.vector_store.is_loaded is False

    assert os.environ.get("OMP_NUM_THREADS") == "1"
    assert os.environ.get("MKL_NUM_THREADS") == "1"
    assert os.environ.get("OPENBLAS_NUM_THREADS") == "1"
    assert os.environ.get("TOKENIZERS_PARALLELISM") == "false"
    if "torch" in sys.modules:
        assert sys.modules["torch"].get_num_threads() == 1
