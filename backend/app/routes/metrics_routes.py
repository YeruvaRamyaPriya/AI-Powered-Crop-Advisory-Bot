import base64
import binascii
import os
import secrets

from fastapi import APIRouter, Request, Response
from fastapi.responses import JSONResponse

from app.runtime_config import is_low_memory_mode
from app.services.metrics_service import metrics_registry

router = APIRouter(tags=["Monitoring"])

PROMETHEUS_CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"


def _unauthorized_response() -> JSONResponse:
    return JSONResponse(
        status_code=401,
        headers={"WWW-Authenticate": 'Basic realm="KrishiMitra Metrics"'},
        content={
            "success": False,
            "error": "metrics_unauthorized",
            "message": "Authentication required to access metrics.",
        },
    )


def _check_basic_auth(request: Request) -> JSONResponse | None:
    expected_user = os.getenv("METRICS_USERNAME", "").strip()
    expected_pass = os.getenv("METRICS_PASSWORD", "").strip()

    # Fail closed: never expose /metrics publicly if credentials are not configured.
    if not expected_user or not expected_pass:
        return JSONResponse(
            status_code=503,
            content={
                "success": False,
                "error": "metrics_not_configured",
                "message": "Metrics authentication credentials are not configured.",
            },
        )

    auth_header = request.headers.get("Authorization", "")
    if not auth_header.startswith("Basic "):
        return _unauthorized_response()

    encoded = auth_header[6:].strip()
    try:
        decoded = base64.b64decode(encoded, validate=True).decode("utf-8")
    except (binascii.Error, UnicodeDecodeError, ValueError):
        return _unauthorized_response()

    if ":" not in decoded:
        return _unauthorized_response()

    provided_user, provided_pass = decoded.split(":", 1)
    user_ok = secrets.compare_digest(provided_user.encode("utf-8"), expected_user.encode("utf-8"))
    pass_ok = secrets.compare_digest(provided_pass.encode("utf-8"), expected_pass.encode("utf-8"))
    if not (user_ok and pass_ok):
        return _unauthorized_response()

    return None


@router.get(
    "/metrics",
    include_in_schema=False,
)
def prometheus_metrics(request: Request) -> Response:
    auth_error = _check_basic_auth(request)
    if auth_error is not None:
        return auth_error

    payload = metrics_registry.render_prometheus(low_memory_mode=is_low_memory_mode())
    return Response(
        content=payload,
        media_type=PROMETHEUS_CONTENT_TYPE,
        headers={"Cache-Control": "no-store"},
    )
