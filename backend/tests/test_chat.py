from types import SimpleNamespace

from fastapi.testclient import TestClient
from groq import APIConnectionError, AuthenticationError, NotFoundError, RateLimitError
import httpx

from app.main import app
from app.rag.embedding_service import EmbeddingModelError
from app.rag.retrieval_service import KnowledgeRetrievalService
from app.routes import chat_routes, knowledge_routes
from app.schemas.knowledge_schema import KnowledgeSearchResponse, RetrievedKnowledgeChunk
from app.services.groq_service import GroqChatService, KRISHIMITRA_SYSTEM_PROMPT

client = TestClient(app)


def test_docs_health_and_chat_route_registered():
    assert client.get("/health").status_code == 200
    assert client.get("/docs").status_code == 200
    schema = client.get("/openapi.json").json()
    assert "/api/chat/message" in schema["paths"]
    assert "/api/plant/identify" in schema["paths"]


def test_groq_config_loads_without_exposing_secret(monkeypatch):
    service = GroqChatService()
    assert service.is_configured() is True
    assert bool(service.get_model_name())

    monkeypatch.delenv("GROQ_MODEL", raising=False)
    assert service.get_model_name() == "llama-3.3-70b-versatile"


def test_chat_rejects_empty_and_whitespace_messages():
    res_empty = client.post("/api/chat/message", json={"message": ""})
    assert res_empty.status_code == 422

    res_spaces = client.post("/api/chat/message", json={"message": "   \t\n  "})
    assert res_spaces.status_code == 422


def test_chat_missing_api_key_returns_503_without_secrets(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "")
    service = GroqChatService(env_path=chat_routes.groq_chat_service._env_path.parent / "nonexistent.env")
    orig = chat_routes.groq_chat_service
    chat_routes.groq_chat_service = service
    try:
        res = client.post("/api/chat/message", json={"message": "How to manage tomato wilt?"})
        assert res.status_code == 503
        body = res.json()
        assert body["success"] is False
        assert body["error_code"] == "GROQ_API_KEY_MISSING"
        assert "gsk_" not in res.text
    finally:
        chat_routes.groq_chat_service = orig


def _make_fake_httpx_response(status_code: int) -> httpx.Response:
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    return httpx.Response(status_code=status_code, request=req)


def test_chat_handles_invalid_key_rate_limit_and_service_errors_safely(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "dummy-test-value")

    class _FailingCompletions:
        def __init__(self, exc_to_raise):
            self._exc = exc_to_raise

        async def create(self, **kwargs):
            raise self._exc

    class _FailingClient:
        def __init__(self, exc_to_raise):
            self.chat = SimpleNamespace(completions=_FailingCompletions(exc_to_raise))

    orig = chat_routes.groq_chat_service
    try:
        # Invalid API key
        chat_routes.groq_chat_service = GroqChatService(
            client_factory=lambda _k: _FailingClient(
                AuthenticationError(
                    "Invalid key gsk_secret_should_never_leak",
                    response=_make_fake_httpx_response(401),
                    body=None,
                )
            )
        )
        r_auth = client.post("/api/chat/message", json={"message": "Hello"})
        assert r_auth.status_code == 502
        assert r_auth.json()["error_code"] == "GROQ_INVALID_API_KEY"
        assert "gsk_secret_should_never_leak" not in r_auth.text

        # Rate limit
        chat_routes.groq_chat_service = GroqChatService(
            client_factory=lambda _k: _FailingClient(
                RateLimitError(
                    "Rate limit exceeded internal detail",
                    response=_make_fake_httpx_response(429),
                    body=None,
                )
            )
        )
        r_rate = client.post("/api/chat/message", json={"message": "Hello"})
        assert r_rate.status_code == 429
        assert r_rate.json()["error_code"] == "GROQ_RATE_LIMIT_EXCEEDED"
        assert "internal detail" not in r_rate.text

        # Upstream connection error
        chat_routes.groq_chat_service = GroqChatService(
            client_factory=lambda _k: _FailingClient(
                APIConnectionError(
                    message="Connection failed internal stack",
                    request=httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions"),
                )
            )
        )
        r_conn = client.post("/api/chat/message", json={"message": "Hello"})
        assert r_conn.status_code == 502
        assert r_conn.json()["error_code"] == "GROQ_SERVICE_ERROR"
        assert "internal stack" not in r_conn.text

        # Model not found
        chat_routes.groq_chat_service = GroqChatService(
            client_factory=lambda _k: _FailingClient(
                NotFoundError(
                    "Model not found internal detail",
                    response=_make_fake_httpx_response(404),
                    body=None,
                )
            )
        )
        r_nf = client.post("/api/chat/message", json={"message": "Hello"})
        assert r_nf.status_code == 502
        assert r_nf.json()["error_code"] == "GROQ_MODEL_NOT_FOUND"
        assert "internal detail" not in r_nf.text
    finally:
        chat_routes.groq_chat_service = orig


def test_chat_success_response_format_and_system_prompt(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "dummy-test-value")
    monkeypatch.setenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    captured = {}

    class _SuccessCompletions:
        async def create(self, **kwargs):
            captured["kwargs"] = kwargs
            return SimpleNamespace(
                model="llama-3.3-70b-versatile",
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content="General guidance: inspect leaves carefully and consult your local KVK."
                        )
                    )
                ],
            )

    orig = chat_routes.groq_chat_service
    try:
        chat_routes.groq_chat_service = GroqChatService(
            client_factory=lambda _k: SimpleNamespace(
                chat=SimpleNamespace(completions=_SuccessCompletions())
            )
        )
        res = client.post(
            "/api/chat/message",
            json={"message": "How can I protect my tomato plants from pests?"},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["success"] is True
        assert "inspect leaves" in body["reply"]
        assert body["model"] == "llama-3.3-70b-versatile"
        sent_messages = captured["kwargs"]["messages"]
        assert sent_messages[0]["role"] == "system"
        assert sent_messages[0]["content"] == KRISHIMITRA_SYSTEM_PROMPT
        assert "Telugu" in KRISHIMITRA_SYSTEM_PROMPT and "Hindi" in KRISHIMITRA_SYSTEM_PROMPT
        assert sent_messages[1]["role"] == "user"
    finally:
        chat_routes.groq_chat_service = orig


def test_rag_grounded_chat_includes_exact_sources_and_prompts_groq(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "dummy-test-value")
    monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-120b")
    captured = {}

    class _StubRetriever:
        def search_knowledge(self, query: str, top_k: int = 4):
            return KnowledgeSearchResponse(
                success=True,
                query=query,
                top_k=top_k,
                total_results=2,
                embedding_model="intfloat/multilingual-e5-small",
                message="Retrieved 2 matching passage(s).",
                results=[
                    RetrievedKnowledgeChunk(
                        chunk_text="Use yellow sticky traps and observe natural defenders regularly.",
                        document_title="AESA based IPM - Tomato (Package No. 18)",
                        document_name="NIPHM_Tomato_AESA_IPM.pdf",
                        page_number=14,
                        chunk_index=14,
                        similarity_score=0.8576,
                        source_organization="NIPHM, DPPQ&S & ICAR-NCIPM",
                        source_url="https://niphm.gov.in/IPMPackages/Tomato.pdf",
                    ),
                    RetrievedKnowledgeChunk(
                        chunk_text="Gram pod borer (Helicoverpa armigera) damages tomato fruits.",
                        document_title="AESA based IPM - Tomato (Package No. 18)",
                        document_name="NIPHM_Tomato_AESA_IPM.pdf",
                        page_number=9,
                        chunk_index=9,
                        similarity_score=0.8391,
                        source_organization="NIPHM, DPPQ&S & ICAR-NCIPM",
                        source_url="https://niphm.gov.in/IPMPackages/Tomato.pdf",
                    ),
                ],
            )

    class _SuccessCompletions:
        async def create(self, **kwargs):
            captured["kwargs"] = kwargs
            return SimpleNamespace(
                model="openai/gpt-oss-120b",
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content="Use yellow sticky traps and monitor natural enemies (Source: AESA based IPM - Tomato, p. 14)."
                        )
                    )
                ],
            )

    orig = chat_routes.groq_chat_service
    try:
        chat_routes.groq_chat_service = GroqChatService(
            client_factory=lambda _k: SimpleNamespace(
                chat=SimpleNamespace(completions=_SuccessCompletions())
            ),
            retrieval_service=_StubRetriever(),
        )
        res = client.post(
            "/api/chat/message",
            json={"message": "What IPM practices help manage tomato pests?"},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["success"] is True
        assert body["rag_grounded"] is True
        assert body["knowledge_base_status"] == "grounded"
        assert len(body["sources"]) == 2
        assert body["sources"][0]["document_title"] == "AESA based IPM - Tomato (Package No. 18)"
        assert body["sources"][0]["source_organization"] == "NIPHM, DPPQ&S & ICAR-NCIPM"
        assert body["sources"][0]["page_number"] == 14
        assert body["sources"][0]["source_url"] == "https://niphm.gov.in/IPMPackages/Tomato.pdf"
        user_content = captured["kwargs"]["messages"][1]["content"]
        assert "AESA based IPM - Tomato (Package No. 18)" in user_content
        assert "Page Number: 14" in user_content
        assert "yellow sticky traps" in user_content
    finally:
        chat_routes.groq_chat_service = orig


def test_rag_no_evidence_and_retrieval_failure_handled_safely(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "dummy-test-value")
    captured_prompts = []

    class _EmptyRetriever:
        def search_knowledge(self, query: str, top_k: int = 4):
            return KnowledgeSearchResponse(
                success=True,
                query=query,
                top_k=top_k,
                total_results=0,
                results=[],
                embedding_model="intfloat/multilingual-e5-small",
                message="No sufficiently relevant passages found.",
            )

    class _FailingRetriever:
        def search_knowledge(self, query: str, top_k: int = 4):
            raise EmbeddingModelError("Vector index offline internal stack")

    class _SuccessCompletions:
        async def create(self, **kwargs):
            captured_prompts.append(kwargs["messages"][1]["content"])
            return SimpleNamespace(
                model="openai/gpt-oss-120b",
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content="General unverified guidance: monitor crop foliage and consult your local KVK."
                        )
                    )
                ],
            )

    orig = chat_routes.groq_chat_service
    try:
        # 1. No relevant evidence in KB
        chat_routes.groq_chat_service = GroqChatService(
            client_factory=lambda _k: SimpleNamespace(
                chat=SimpleNamespace(completions=_SuccessCompletions())
            ),
            retrieval_service=_EmptyRetriever(),
        )
        res_empty = client.post(
            "/api/chat/message",
            json={"message": "How do I manage cardamom thrips?"},
        )
        assert res_empty.status_code == 200
        b1 = res_empty.json()
        assert b1["success"] is True
        assert b1["rag_grounded"] is False
        assert b1["knowledge_base_status"] == "no_relevant_evidence"
        assert b1["sources"] == []
        assert "not verify" in b1["evidence_notice"].lower() or "not verified" in b1["evidence_notice"].lower()
        assert "NO_RELEVANT_EVIDENCE_FOUND" in captured_prompts[-1]

        # 2. Retrieval service exception -> safe degraded general guidance without leaking tracebacks
        chat_routes.groq_chat_service = GroqChatService(
            client_factory=lambda _k: SimpleNamespace(
                chat=SimpleNamespace(completions=_SuccessCompletions())
            ),
            retrieval_service=_FailingRetriever(),
        )
        res_fail = client.post(
            "/api/chat/message",
            json={"message": "How to control tomato aphids?"},
        )
        assert res_fail.status_code == 200
        b2 = res_fail.json()
        assert b2["rag_grounded"] is False
        assert b2["knowledge_base_status"] == "retrieval_unavailable"
        assert b2["sources"] == []
        assert "Vector index offline" not in res_fail.text
        assert "RETRIEVAL_UNAVAILABLE" in captured_prompts[-1]
    finally:
        chat_routes.groq_chat_service = orig


def test_multilingual_en_hi_te_chat_uses_live_faiss_index_and_grounded_prompts(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "dummy-test-value")
    captured_user_prompts = []

    class _RecordingCompletions:
        async def create(self, **kwargs):
            captured_user_prompts.append(kwargs["messages"][1]["content"])
            return SimpleNamespace(
                model="openai/gpt-oss-120b",
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content="Grounded response placeholder.")
                    )
                ],
            )

    orig = chat_routes.groq_chat_service
    try:
        shared_retriever: KnowledgeRetrievalService = knowledge_routes.knowledge_retrieval_service
        chat_routes.groq_chat_service = GroqChatService(
            client_factory=lambda _k: SimpleNamespace(
                chat=SimpleNamespace(completions=_RecordingCompletions())
            ),
            retrieval_service=shared_retriever,
        )

        queries = [
            "What are the major insect pests affecting tomato crops?",
            "टमाटर की फसल में प्रमुख कीट कौन से हैं?",
            "టమాటా పంటలో ప్రధానమైన పురుగులు ఏవి?",
        ]
        for q in queries:
            res = client.post("/api/chat/message", json={"message": q, "top_k": 3})
            assert res.status_code == 200
            body = res.json()
            assert body["rag_grounded"] is True
            assert body["knowledge_base_status"] == "grounded"
            assert len(body["sources"]) >= 1
            assert all(
                s["document_title"] == "AESA based IPM - Tomato (Package No. 18)"
                and s["source_url"] == "https://niphm.gov.in/IPMPackages/Tomato.pdf"
                and s["page_number"] not in {1, 2, 3, 7, 8, 94}
                for s in body["sources"]
            )
            assert q in captured_user_prompts[-1]
            assert "NIPHM_Tomato_AESA_IPM.pdf" not in captured_user_prompts[-1] or "Document Title:" in captured_user_prompts[-1]
    finally:
        chat_routes.groq_chat_service = orig


def test_crop_aware_validation_rejects_saffron_and_mismatched_crops_across_languages(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "dummy-test-value")
    captured_prompts = []

    class _TomatoOnlyStubRetriever:
        def search_knowledge(self, query: str, top_k: int = 4):
            return KnowledgeSearchResponse(
                success=True,
                query=query,
                top_k=top_k,
                total_results=1,
                embedding_model="intfloat/multilingual-e5-small",
                message="Retrieved 1 matching passage.",
                results=[
                    RetrievedKnowledgeChunk(
                        chunk_text="Solarization and pheromone traps help protect tomato crops.",
                        document_title="AESA based IPM - Tomato (Package No. 18)",
                        document_name="NIPHM_Tomato_AESA_IPM.pdf",
                        page_number=27,
                        chunk_index=28,
                        similarity_score=0.8211,
                        source_organization="NIPHM, DPPQ&S & ICAR-NCIPM",
                        source_url="https://niphm.gov.in/IPMPackages/Tomato.pdf",
                    )
                ],
            )

    class _RecordingCompletions:
        async def create(self, **kwargs):
            captured_prompts.append(kwargs["messages"][1]["content"])
            return SimpleNamespace(
                model="openai/gpt-oss-120b",
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content="Test response respecting KB status.")
                    )
                ],
            )

    orig = chat_routes.groq_chat_service
    try:
        # 1. Stub returning ONLY Tomato chunks for Saffron -> must reject as no_relevant_evidence
        chat_routes.groq_chat_service = GroqChatService(
            client_factory=lambda _k: SimpleNamespace(
                chat=SimpleNamespace(completions=_RecordingCompletions())
            ),
            retrieval_service=_TomatoOnlyStubRetriever(),
        )
        res_saffron_stub = client.post(
            "/api/chat/message",
            json={"message": "How do I cultivate saffron in Ladakh?"},
        )
        assert res_saffron_stub.status_code == 200
        b_saf = res_saffron_stub.json()
        assert b_saf["rag_grounded"] is False
        assert b_saf["knowledge_base_status"] == "no_relevant_evidence"
        assert b_saf["sources"] == []
        assert "saffron" in b_saf["evidence_notice"].lower()
        assert "NO_RELEVANT_EVIDENCE_FOUND" in captured_prompts[-1]

        # 2. Same service against live FAISS index (98 Tomato chunks):
        shared_retriever: KnowledgeRetrievalService = knowledge_routes.knowledge_retrieval_service
        chat_routes.groq_chat_service = GroqChatService(
            client_factory=lambda _k: SimpleNamespace(
                chat=SimpleNamespace(completions=_RecordingCompletions())
            ),
            retrieval_service=shared_retriever,
        )

        # 2a. English Saffron -> rejected even though Tomato raw cosine ~0.82
        res_saf_live = client.post(
            "/api/chat/message",
            json={"message": "How do I cultivate saffron in Ladakh?"},
        )
        assert res_saf_live.status_code == 200
        assert res_saf_live.json()["rag_grounded"] is False
        assert res_saf_live.json()["knowledge_base_status"] == "no_relevant_evidence"
        assert res_saf_live.json()["sources"] == []

        # 2b. Hindi missing crop (केसर / saffron) -> rejected
        res_hi_saf = client.post(
            "/api/chat/message",
            json={"message": "लद्दाख में केसर की खेती कैसे करें?"},
        )
        assert res_hi_saf.status_code == 200
        assert res_hi_saf.json()["rag_grounded"] is False
        assert res_hi_saf.json()["knowledge_base_status"] == "no_relevant_evidence"
        assert res_hi_saf.json()["sources"] == []

        # 2c. Telugu un-ingested crop (బార్లీ / barley) -> rejected
        res_te_barley = client.post(
            "/api/chat/message",
            json={"message": "బార్లీ పంటలో తెగుళ్లు ఎలా నియంత్రించాలి?"},
        )
        assert res_te_barley.status_code == 200
        assert res_te_barley.json()["rag_grounded"] is False
        assert res_te_barley.json()["knowledge_base_status"] == "no_relevant_evidence"
        assert res_te_barley.json()["sources"] == []

        # 2c-2. Telugu newly ingested Cotton crop (పత్తి / cotton) -> grounded in Cotton IPM
        res_te_cotton = client.post(
            "/api/chat/message",
            json={"message": "పత్తి పంటలో తెగుళ్లు ఎలా నియంత్రించాలి?"},
        )
        assert res_te_cotton.status_code == 200
        b_cotton = res_te_cotton.json()
        assert b_cotton["rag_grounded"] is True
        assert b_cotton["knowledge_base_status"] == "grounded"
        assert len(b_cotton["sources"]) >= 1
        assert all(
            s["document_title"] == "Integrated Pest Management Package for Cotton"
            for s in b_cotton["sources"]
        )

        # 2d. Telugu ingested crop (వరి / rice) -> grounded in Rice IPM document
        res_te_rice = client.post(
            "/api/chat/message",
            json={"message": "వరి పంటలో ప్రధానమైన పురుగులు ఏవి?"},
        )
        assert res_te_rice.status_code == 200
        b_rice = res_te_rice.json()
        assert b_rice["rag_grounded"] is True
        assert b_rice["knowledge_base_status"] == "grounded"
        assert len(b_rice["sources"]) >= 1
        assert all(
            s["document_title"] == "Integrated Pest Management Package for Rice"
            for s in b_rice["sources"]
        )

        # 2d. General agricultural question with NO explicit crop -> stays grounded!
        res_general = client.post(
            "/api/chat/message",
            json={"message": "What safety precautions should farmers follow while spraying pesticides?"},
        )
        assert res_general.status_code == 200
        b_gen = res_general.json()
        assert b_gen["rag_grounded"] is True
        assert b_gen["knowledge_base_status"] == "grounded"
        assert len(b_gen["sources"]) >= 1
    finally:
        chat_routes.groq_chat_service = orig
