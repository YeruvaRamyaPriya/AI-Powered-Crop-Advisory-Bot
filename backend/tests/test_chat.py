from types import SimpleNamespace

from fastapi.testclient import TestClient
from groq import APITimeoutError, AuthenticationError, RateLimitError
import httpx
import pytest

from app.main import app
from app.routes import chat_routes
from app.services.groq_service import GroqChatService, KRISHIMITRA_SYSTEM_PROMPT

client = TestClient(app)


def test_docs_health_and_chat_route_registered():
    assert client.get("/health").status_code == 200
    openapi = app.openapi()["paths"]
    assert "/api/chat/message" in openapi
    assert "/api/knowledge/search" not in openapi
    assert "/api/knowledge/ingest" not in openapi


def test_groq_config_loads_without_exposing_secret(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_dummy_secret_value_12345")
    monkeypatch.setenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    service = GroqChatService()
    assert service.is_configured() is True
    assert service.get_model_name() == "llama-3.3-70b-versatile"


def test_chat_rejects_empty_and_whitespace_messages():
    assert client.post("/api/chat/message", json={"message": ""}).status_code == 422
    assert client.post("/api/chat/message", json={"message": "   "}).status_code == 422


def test_chat_missing_api_key_returns_503_without_secrets(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    service = GroqChatService(env_path=httpx.URL.__class__ and __import__("pathlib").Path("missing.env"))
    orig = chat_routes.groq_chat_service
    chat_routes.groq_chat_service = service
    try:
        res = client.post("/api/chat/message", json={"message": "How to water tomato?"})
    finally:
        chat_routes.groq_chat_service = orig
    assert res.status_code == 503
    assert res.json()["error_code"] == "GROQ_API_KEY_MISSING"


def test_chat_handles_invalid_key_rate_limit_and_timeout_safely(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "dummy-key-never-leaked")
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    resp_401 = httpx.Response(401, request=req)
    resp_429 = httpx.Response(429, request=req)

    cases = [
        (AuthenticationError("bad dummy-key-never-leaked", response=resp_401, body=None), 502, "GROQ_INVALID_API_KEY"),
        (RateLimitError("slow down", response=resp_429, body=None), 429, "GROQ_RATE_LIMIT_EXCEEDED"),
        (APITimeoutError(request=req), 504, "GROQ_TIMEOUT"),
    ]
    for exc, expected_status, expected_code in cases:
        class _ErrCompletions:
            def __init__(self, e):
                self._e = e

            async def create(self, **_kwargs):
                raise self._e

        service = GroqChatService(
            client_factory=lambda _k, e=exc: SimpleNamespace(chat=SimpleNamespace(completions=_ErrCompletions(e)))
        )
        orig = chat_routes.groq_chat_service
        chat_routes.groq_chat_service = service
        try:
            res = client.post("/api/chat/message", json={"message": "Tomato watering advice"})
        finally:
            chat_routes.groq_chat_service = orig
        assert res.status_code == expected_status
        assert res.json()["error_code"] == expected_code
        assert "dummy-key-never-leaked" not in res.text


@pytest.mark.parametrize(
    "lang,message,expected_hint",
    [
        ("en", "How do I prevent leaf spots in tomato?", "simple, clear English"),
        ("hi", "टमाटर में पत्ती के धब्बे कैसे रोकें?", "Devanagari"),
        ("te", "టొమాటోలో ఆకు మచ్చలను ఎలా నివారించాలి?", "Telugu script"),
    ],
)
def test_chat_standalone_multilingual_concise_without_rag(monkeypatch, lang, message, expected_hint):
    monkeypatch.setenv("GROQ_API_KEY", "dummy-key-placeholder")
    captured = {}

    class _FakeCompletions:
        async def create(self, **kwargs):
            captured["messages"] = kwargs["messages"]
            return SimpleNamespace(
                model="llama-3.3-70b-versatile",
                choices=[SimpleNamespace(message=SimpleNamespace(content="Remove affected leaves and keep plants well spaced."))],
            )

    service = GroqChatService(
        client_factory=lambda _k: SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    )
    orig = chat_routes.groq_chat_service
    chat_routes.groq_chat_service = service
    try:
        res = client.post(
            "/api/chat/message",
            json={"message": message, "language": lang},
        )
    finally:
        chat_routes.groq_chat_service = orig

    assert res.status_code == 200
    body = res.json()
    assert body == {
        "success": True,
        "reply": "Remove affected leaves and keep plants well spaced.",
        "model": "llama-3.3-70b-versatile",
    }
    sys_msg = captured["messages"][0]["content"]
    user_msg = captured["messages"][1]["content"]
    assert "2-3 short sentences" in sys_msg
    assert "Never fabricate citations" in sys_msg
    assert expected_hint in user_msg
    assert message in user_msg
    assert KRISHIMITRA_SYSTEM_PROMPT == sys_msg
