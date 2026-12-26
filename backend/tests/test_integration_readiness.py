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
    # 1. Local Vite preflight passes
    preflight = client.options(
        "/api/disease/detect",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "Content-Type",
        },
    )
    assert preflight.status_code == 200
    assert preflight.headers.get("access-control-allow-origin") == "http://localhost:5173"

    # 2. Untrusted external origin receives no ACAO header
    res_bad = client.get("/health", headers={"Origin": "https://untrusted.example.com"})
    assert res_bad.status_code == 200
    assert "access-control-allow-origin" not in res_bad.headers

    # 3. Environment helper never enables wildcard '*' and enforces explicit production origins
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.delenv("CORS_ALLOWED_ORIGINS", raising=False)
    assert get_cors_allowed_origins() == []

    monkeypatch.setenv("CORS_ALLOWED_ORIGINS", "*, https://app.krishimitra.example/")
    assert get_cors_allowed_origins() == ["https://app.krishimitra.example"]
