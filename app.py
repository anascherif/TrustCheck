"""
TrustCheck API (FastAPI).

Media-forensics backend: detects AI-generated or manipulated images, audio and
video, checks claims, sources and geolocation, produces PDF certificates and
stores history in Supabase.

Endpoints
  GET  /health                 liveness probe
  GET  /status                 provider, storage and limit overview
  GET  /history                recent analyses (Supabase)
  GET  /analysis/{file_hash}   stored analysis by SHA-256
  POST /analyze/image          full multi-axis image analysis
  POST /analyze/voice          synthetic-voice detection
  POST /analyze/video          frame-by-frame video analysis
  POST /analyze/batch          authenticity (+ context) for several images
  POST /analyze/authenticity   axis A only
  POST /analyze/context        axis B.1 only
  POST /analyze/fact-check     axis B.2 only
  POST /analyze/geolocation    axis B.3 only
  POST /analyze/credibility    axis C only
  POST /analyze/heatmap        ELA heatmap only
  POST /report/certificate     full analysis as a PDF certificate

Run:  uvicorn app:app --port 8000
Configuration: environment variables, see config.py and .env.example.
"""

from __future__ import annotations

import asyncio
import base64
import contextvars
import ipaddress
import logging
import os
import re
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

from dotenv import load_dotenv

# Real environment variables win over .env (standard twelve-factor behaviour).
load_dotenv(override=False)

from fastapi import APIRouter, Depends, FastAPI, File, Form, Path, Query, Request, UploadFile  # noqa: E402
from fastapi.exceptions import RequestValidationError  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import JSONResponse, RedirectResponse, Response  # noqa: E402
from fastapi.security import APIKeyHeader  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from PIL import Image  # noqa: E402
from starlette.datastructures import Headers, MutableHeaders  # noqa: E402
from starlette.exceptions import HTTPException as StarletteHTTPException  # noqa: E402

import pipeline  # noqa: E402
import voice_analyzer  # noqa: E402
from certificate import generate_certificate  # noqa: E402
from config import Settings, get_settings  # noqa: E402
from database import get_analysis, get_recent_analyses, is_connected as db_connected  # noqa: E402
from llm_router import PROVIDERS, check_provider_status, close_session, get_fallback_logs  # noqa: E402
from ratelimit import TokenBucketLimiter  # noqa: E402
from schemas import (  # noqa: E402
    BatchResponse,
    ErrorResponse,
    HealthResponse,
    HistoryResponse,
    ImageAnalysisResponse,
    StatusResponse,
    StoredAnalysis,
    VideoAnalysisResponse,
    VoiceAnalysisResponse,
)
from scoring import risk_summary  # noqa: E402
from security import (  # noqa: E402
    UnsafeURLError,
    UnsupportedMediaError,
    api_key_matches,
    check_upload,
    content_disposition,
    safe_filename,
    validate_public_url,
)

VERSION = "2.1.0"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ─────────────────────────────────────────────────────────────
# Logging with request ids
# ─────────────────────────────────────────────────────────────

request_id_var: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="-")
_base_record_factory = logging.getLogRecordFactory()


def _record_factory(*args, **kwargs):
    record = _base_record_factory(*args, **kwargs)
    record.request_id = request_id_var.get()
    return record


logging.setLogRecordFactory(_record_factory)
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s [%(name)s] [rid=%(request_id)s] %(message)s"
)
logger = logging.getLogger("trustcheck.api")

# ─────────────────────────────────────────────────────────────
# Errors
# ─────────────────────────────────────────────────────────────

_STATUS_CODES = {
    400: "bad_request",
    401: "unauthorized",
    403: "forbidden",
    404: "not_found",
    405: "method_not_allowed",
    408: "request_timeout",
    413: "payload_too_large",
    415: "unsupported_media_type",
    422: "validation_error",
    429: "rate_limited",
    500: "internal_error",
    503: "service_unavailable",
    504: "timeout",
}


class APIError(Exception):
    def __init__(
        self, status: int, code: str, message: str, details: Any = None, headers: dict[str, str] | None = None
    ):
        super().__init__(message)
        self.status, self.code, self.message, self.details, self.headers = (
            status,
            code,
            message,
            details,
            headers,
        )


class PayloadTooLarge(StarletteHTTPException):
    def __init__(self, limit: int):
        super().__init__(413, f"Request body exceeds the {limit // (1024 * 1024)} MB limit.")


def error_body(code: str, message: str, details: Any = None) -> dict[str, Any]:
    body: dict[str, Any] = {"code": code, "message": message, "request_id": request_id_var.get()}
    if details is not None:
        body["details"] = details
    return {"error": body}


def error_response(
    status: int, code: str, message: str, details: Any = None, headers: dict[str, str] | None = None
) -> JSONResponse:
    return JSONResponse(status_code=status, content=error_body(code, message, details), headers=headers)


ERROR_RESPONSES: dict[int | str, dict[str, Any]] = {
    status: {"model": ErrorResponse, "description": code.replace("_", " ")}
    for status, code in _STATUS_CODES.items()
    if status in (400, 401, 413, 415, 422, 429, 500, 503, 504)
}

# ─────────────────────────────────────────────────────────────
# Middleware
# ─────────────────────────────────────────────────────────────

_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{8,64}$")


def _client_ip_from(headers: Headers, client: tuple[str, int] | None, settings: Settings) -> str:
    if settings.trust_proxy_headers:
        first = headers.get("x-forwarded-for", "").split(",")[0].strip()
        try:
            return str(ipaddress.ip_address(first))
        except ValueError:
            pass
    return client[0] if client else "unknown"


def client_ip(request: Request, settings: Settings) -> str:
    return _client_ip_from(request.headers, request.client, settings)


class BodySizeLimitMiddleware:
    """Reject request bodies above a hard cap, by Content-Length and while streaming."""

    def __init__(self, app, max_bytes: int):
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("method") in ("GET", "HEAD", "OPTIONS"):
            return await self.app(scope, receive, send)
        limit = self.max_bytes
        declared = Headers(scope=scope).get("content-length")
        if declared is not None:
            try:
                too_big = int(declared) > limit
            except ValueError:
                too_big = False
            if too_big:
                response = error_response(
                    413,
                    "payload_too_large",
                    f"Request body exceeds the {limit // (1024 * 1024)} MB limit.",
                    headers={"Connection": "close"},
                )
                return await response(scope, receive, send)
        received = 0

        async def limited_receive():
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > limit:
                    raise PayloadTooLarge(limit)
            return message

        return await self.app(scope, limited_receive, send)


class RateLimitMiddleware:
    """Per-client token bucket on the compute endpoints (POST /analyze*, /report*)."""

    def __init__(self, app, limiter: TokenBucketLimiter, settings: Settings):
        self.app = app
        self.limiter = limiter
        self.settings = settings

    async def __call__(self, scope, receive, send):
        if (
            scope["type"] == "http"
            and scope.get("method") == "POST"
            and scope.get("path", "").startswith(("/analyze", "/report"))
        ):
            key = _client_ip_from(Headers(scope=scope), scope.get("client"), self.settings)
            allowed, retry_after = self.limiter.acquire(key)
            if not allowed:
                response = error_response(
                    429,
                    "rate_limited",
                    "Too many requests. Please slow down.",
                    headers={"Retry-After": str(int(retry_after))},
                )
                return await response(scope, receive, send)
        return await self.app(scope, receive, send)


# Next.js puts content hashes in every file name under _next/static.
_IMMUTABLE_PREFIX = "/ui/_next/static/"
STATIC_CACHE_CONTROL = "public, max-age=31536000, immutable"


def apply_security_headers(headers: MutableHeaders, path: str, status: int = 200) -> None:
    """Hardening headers for every response, the static UI included."""
    headers.setdefault("X-Content-Type-Options", "nosniff")
    headers.setdefault("X-Frame-Options", "DENY")
    headers.setdefault("Referrer-Policy", "no-referrer")
    headers.setdefault("Cross-Origin-Opener-Policy", "same-origin")
    headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
    content_type = headers.get("content-type", "")
    if content_type.startswith("text/html"):
        # The UI ships its own <meta> CSP; frame-ancestors only works as a header.
        headers.setdefault("Content-Security-Policy", "frame-ancestors 'none'")
    if path.startswith(_IMMUTABLE_PREFIX) and status == 200:
        headers["Cache-Control"] = STATIC_CACHE_CONTROL
    elif path == "/ui" or path.startswith("/ui/"):
        # HTML and other unhashed files: always revalidate (ETag/Last-Modified).
        headers.setdefault("Cache-Control", "no-cache")
    else:
        headers.setdefault("Cache-Control", "no-store")


class RequestContextMiddleware:
    """Request id, access log, security headers and a JSON 500 for unhandled errors."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        incoming = Headers(scope=scope).get("x-request-id", "")
        rid = incoming if _REQUEST_ID_RE.match(incoming) else uuid.uuid4().hex
        token = request_id_var.set(rid)
        path = scope.get("path", "")
        state = {"status": 500, "started": False}
        start = time.perf_counter()

        async def send_wrapper(message):
            if message["type"] == "http.response.start":
                state["started"] = True
                state["status"] = message["status"]
                headers = MutableHeaders(scope=message)
                headers["X-Request-ID"] = rid
                apply_security_headers(headers, path, message["status"])
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        except Exception:
            logger.exception("Unhandled error on %s %s", scope.get("method"), path)
            if state["started"]:
                raise
            response = error_response(500, "internal_error", "An internal error occurred.")
            await response(scope, receive, send_wrapper)
        finally:
            logger.info(
                "%s %s -> %s (%.0f ms)",
                scope.get("method"),
                path,
                state["status"],
                (time.perf_counter() - start) * 1000,
            )
            request_id_var.reset(token)


def _install_middleware(app: FastAPI, settings: Settings, limiter: TokenBucketLimiter) -> None:
    # Added innermost first; the last one added runs first.
    app.add_middleware(RateLimitMiddleware, limiter=limiter, settings=settings)
    app.add_middleware(BodySizeLimitMiddleware, max_bytes=settings.max_request_bytes)
    app.add_middleware(RequestContextMiddleware)
    # Outermost, so even error responses carry CORS headers.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.allowed_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "X-API-Key", "Authorization", "X-Request-ID"],
        expose_headers=["X-Request-ID", "Retry-After", "Content-Disposition"],
        max_age=600,
    )


def _install_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(APIError)
    async def _api_error(_: Request, exc: APIError):
        return error_response(exc.status, exc.code, exc.message, exc.details, exc.headers)

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(_: Request, exc: StarletteHTTPException):
        code = _STATUS_CODES.get(exc.status_code, "http_error")
        message = exc.detail if isinstance(exc.detail, str) else code.replace("_", " ")
        return error_response(exc.status_code, code, message, headers=getattr(exc, "headers", None))

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_: Request, exc: RequestValidationError):
        details = [
            {"loc": list(err.get("loc", [])), "msg": err.get("msg", ""), "type": err.get("type", "")}
            for err in exc.errors()
        ][:20]
        return error_response(422, "validation_error", "Request validation failed.", details)

    @app.exception_handler(pipeline.ServerBusy)
    async def _busy(_: Request, __: pipeline.ServerBusy):
        return error_response(
            503,
            "server_busy",
            "The analysis queue is full. Please retry shortly.",
            headers={"Retry-After": "10"},
        )


# ─────────────────────────────────────────────────────────────
# Dependencies and input helpers
# ─────────────────────────────────────────────────────────────

_api_key_header = APIKeyHeader(
    name="X-API-Key", auto_error=False, description="Required when TRUSTCHECK_API_KEY is set"
)


def _provided_key(request: Request, header_key: str | None) -> str | None:
    if header_key:
        return header_key
    auth = request.headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return None


def require_write_key(request: Request, x_api_key: str | None = Depends(_api_key_header)) -> None:
    settings: Settings = request.app.state.settings
    if settings.auth_enabled and not api_key_matches(_provided_key(request, x_api_key), settings.api_key):
        raise APIError(
            401, "unauthorized", "A valid API key is required.", headers={"WWW-Authenticate": "Bearer"}
        )


def require_read_key(request: Request, x_api_key: str | None = Depends(_api_key_header)) -> None:
    settings: Settings = request.app.state.settings
    if settings.auth_enabled and settings.api_key_protect_reads:
        require_write_key(request, x_api_key)


def _rt(request: Request) -> pipeline.Runtime:
    return request.app.state.runtime


def _settings(request: Request) -> Settings:
    return request.app.state.settings


def check_text(name: str, value: str | None, max_chars: int, required: bool = False) -> str:
    text = (value or "").strip()
    if required and not text:
        raise APIError(400, "missing_field", f"'{name}' is required.")
    if len(text) > max_chars:
        raise APIError(422, "text_too_long", f"'{name}' must be at most {max_chars} characters.")
    if "\x00" in text:
        raise APIError(422, "invalid_text", f"'{name}' contains invalid characters.")
    return text


def check_source_url(value: str | None, settings: Settings) -> str:
    url = check_text("source_url", value, settings.max_url_chars)
    if not url:
        return ""
    try:
        return validate_public_url(url, resolve=False, max_chars=settings.max_url_chars).url
    except UnsafeURLError as exc:
        raise APIError(422, "invalid_url", f"'source_url' is not allowed: {exc}.") from None


_UPLOAD_LIMITS = {"image": "max_image_bytes", "audio": "max_audio_bytes", "video": "max_video_bytes"}


async def read_upload(upload: UploadFile, kind: str, settings: Settings, field: str) -> tuple[bytes, Any]:
    """Read an upload with a size cap, then validate it by content type and magic bytes."""
    limit = getattr(settings, _UPLOAD_LIMITS[kind])
    chunks, total = [], 0
    while True:
        chunk = await upload.read(1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > limit:
            raise APIError(
                413,
                "payload_too_large",
                f"'{field}' exceeds the {limit / (1024 * 1024):g} MB limit for {kind} files.",
            )
        chunks.append(chunk)
    data = b"".join(chunks)
    if not data:
        raise APIError(400, "empty_file", f"'{field}' is empty.")
    try:
        sniffed = check_upload(data, kind, upload.content_type)
    except UnsupportedMediaError as exc:
        raise APIError(415, "unsupported_media_type", f"'{field}': {exc}.") from None
    if kind == "image":
        _check_image_dimensions(data, settings, field)
    return data, sniffed


def _check_image_dimensions(data: bytes, settings: Settings, field: str) -> None:
    import io
    import warnings

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as img:
                width, height = img.size
    except Image.DecompressionBombError:
        raise APIError(413, "image_too_large", f"'{field}' has too many pixels.") from None
    except Exception:
        raise APIError(
            415, "unsupported_media_type", f"'{field}' could not be decoded as an image."
        ) from None
    if width <= 0 or height <= 0 or width * height > settings.max_image_pixels:
        raise APIError(
            413,
            "image_too_large",
            f"'{field}' is {width}x{height}; the limit is {settings.max_image_pixels:,} pixels.",
        )


async def _single_axis(request: Request, name: str, fn, *args, cache_key=None) -> dict[str, Any]:
    rt = _rt(request)
    async with await rt.slot():
        _, result, elapsed, error = await pipeline.run_axis(rt, name, fn, *args, cache_key=cache_key)
    if error == "timeout":
        raise APIError(504, "timeout", f"The {name} analysis timed out.")
    if error:
        raise APIError(500, "analysis_failed", f"The {name} analysis failed.")
    result["elapsed_seconds"] = elapsed
    return result


# ─────────────────────────────────────────────────────────────
# Routes: health, status, history
# ─────────────────────────────────────────────────────────────

router = APIRouter()


@router.get("/health", tags=["health"], response_model=HealthResponse, summary="Liveness probe")
async def health(request: Request):
    """Cheap liveness check: no external calls."""
    return {"status": "ok", "version": VERSION, "uptime_seconds": _rt(request).uptime}


@router.get("/status", tags=["health"], response_model=StatusResponse, summary="Service status")
def get_status(request: Request):
    """Which providers are configured, whether storage is reachable, and the active limits."""
    settings = _settings(request)
    configured = check_provider_status()
    providers = {
        pid: {"name": cfg["name"], "emoji": cfg.get("emoji", ""), "connected": configured.get(pid, False)}
        for pid, cfg in PROVIDERS.items()
    }
    return {
        "status": "operational",
        "version": VERSION,
        "providers": providers,
        "supabase_connected": db_connected(),
        "auth_required": settings.auth_enabled,
        "ui_available": bool(request.app.state.ui_dir),
        "limits": {
            "max_image_mb": settings.max_image_mb,
            "max_audio_mb": settings.max_audio_mb,
            "max_video_mb": settings.max_video_mb,
            "max_batch_files": settings.max_batch_files,
            "max_claim_chars": settings.max_claim_chars,
            "rate_limit_per_minute": settings.rate_limit_per_minute,
            "rate_limit_burst": settings.rate_limit_burst,
        },
        "cache": _rt(request).cache.stats(),
        "recent_logs": get_fallback_logs()[-10:],
    }


@router.get(
    "/history",
    tags=["history"],
    response_model=HistoryResponse,
    summary="Recent analyses",
    dependencies=[Depends(require_read_key)],
    responses=ERROR_RESPONSES,
)
def get_history(limit: int = Query(20, ge=1, le=100, description="Number of rows (1-100)")):
    rows = []
    for row in get_recent_analyses(limit):
        row = dict(row)
        if row.get("trust_score") is not None:
            try:
                row["trust_score"] = float(row["trust_score"])
            except (TypeError, ValueError):
                row["trust_score"] = None
        if row.get("id") is not None:
            row["id"] = str(row["id"])
        if row.get("created_at") is not None:
            row["created_at"] = str(row["created_at"])
        if row.get("file_hash"):
            rows.append(row)
    return {"analyses": rows, "limit": limit}


@router.get(
    "/analysis/{file_hash}",
    tags=["history"],
    response_model=StoredAnalysis,
    summary="Stored analysis by SHA-256",
    dependencies=[Depends(require_read_key)],
    responses=ERROR_RESPONSES,
)
def get_stored_analysis(
    file_hash: str = Path(
        ..., pattern=r"^[0-9a-fA-F]{64}$", description="SHA-256 of the file (64 hex characters)"
    ),
):
    result = get_analysis(file_hash.lower())
    if not result:
        raise APIError(404, "not_found", "No analysis found for this file hash.")
    result = dict(result)
    for key in ("id", "created_at"):
        if result.get(key) is not None:
            result[key] = str(result[key])
    if not isinstance(result.get("results"), dict):
        result["results"] = {}
    return result


# ─────────────────────────────────────────────────────────────
# Routes: single axes
# ─────────────────────────────────────────────────────────────

_write = [Depends(require_write_key)]


@router.post(
    "/analyze/authenticity",
    tags=["single-axis"],
    dependencies=_write,
    responses=ERROR_RESPONSES,
    summary="Axis A: AI-generation / manipulation detection",
)
async def endpoint_authenticity(request: Request, image: UploadFile = File(...)):
    settings = _settings(request)
    data, _ = await read_upload(image, "image", settings, "image")
    file_hash = pipeline.compute_file_hash(data)
    result = await _single_axis(
        request,
        "authenticity",
        pipeline.analyze_image_authenticity,
        data,
        cache_key=("authenticity", pipeline.PIPELINE_VERSION, file_hash),
    )
    result.update(filename=safe_filename(image.filename, "image"), sha256=file_hash)
    return pipeline.json_safe(result)


@router.post(
    "/analyze/context",
    tags=["single-axis"],
    dependencies=_write,
    responses=ERROR_RESPONSES,
    summary="Axis B.1: image vs. claim consistency",
)
async def endpoint_context(request: Request, image: UploadFile = File(...), claim: str = Form("")):
    settings = _settings(request)
    claim = check_text("claim", claim, settings.max_claim_chars, required=True)
    data, _ = await read_upload(image, "image", settings, "image")
    result = await _single_axis(request, "context", pipeline.analyze_context, data, claim)
    result["filename"] = safe_filename(image.filename, "image")
    return pipeline.json_safe(result)


@router.post(
    "/analyze/fact-check",
    tags=["single-axis"],
    dependencies=_write,
    responses=ERROR_RESPONSES,
    summary="Axis B.2: published fact-checks + LLM plausibility",
)
async def endpoint_fact_check(request: Request, claim: str = Form(...)):
    claim = check_text("claim", claim, _settings(request).max_claim_chars, required=True)
    return pipeline.json_safe(await _single_axis(request, "fact_check", pipeline.fact_check_claim, claim))


@router.post(
    "/analyze/geolocation",
    tags=["single-axis"],
    dependencies=_write,
    responses=ERROR_RESPONSES,
    summary="Axis B.3: EXIF forensics and GPS vs. claimed location",
)
async def endpoint_geolocation(
    request: Request, image: UploadFile = File(...), claimed_location: str = Form("")
):
    settings = _settings(request)
    claimed_location = check_text("claimed_location", claimed_location, settings.max_location_chars)
    data, _ = await read_upload(image, "image", settings, "image")
    result = await _single_axis(request, "geolocation", pipeline.analyze_geolocation, data, claimed_location)
    return pipeline.json_safe(result)


@router.post(
    "/analyze/credibility",
    tags=["single-axis"],
    dependencies=_write,
    responses=ERROR_RESPONSES,
    summary="Axis C: source credibility",
)
async def endpoint_credibility(
    request: Request, source_name: str = Form(""), claim_text: str = Form(""), source_url: str = Form("")
):
    settings = _settings(request)
    source_name = check_text("source_name", source_name, settings.max_source_name_chars)
    claim_text = check_text("claim_text", claim_text, settings.max_claim_chars)
    source_url = check_source_url(source_url, settings)
    if not any([source_name, claim_text, source_url]):
        raise APIError(
            400, "missing_field", "At least one of source_name, claim_text or source_url is required."
        )
    result = await _single_axis(
        request,
        "credibility",
        pipeline.analyze_credibility,
        source_name,
        claim_text,
        source_url,
        settings.source_fetch_enabled,
    )
    return pipeline.json_safe(result)


@router.post(
    "/analyze/heatmap",
    tags=["single-axis"],
    dependencies=_write,
    responses=ERROR_RESPONSES,
    summary="Error Level Analysis heatmap",
)
async def endpoint_heatmap(request: Request, image: UploadFile = File(...)):
    settings = _settings(request)
    data, _ = await read_upload(image, "image", settings, "image")
    file_hash = pipeline.compute_file_hash(data)
    result = await _single_axis(
        request,
        "heatmap",
        pipeline.generate_heatmap,
        data,
        cache_key=("heatmap", pipeline.PIPELINE_VERSION, file_hash),
    )
    heatmap_b64 = result.get("heatmap_image_base64") or ""
    if not heatmap_b64 and result.get("heatmap_image_bytes"):
        heatmap_b64 = base64.b64encode(result["heatmap_image_bytes"]).decode("ascii")
    return pipeline.json_safe(
        {
            "heatmap_image_base64": heatmap_b64,
            "grid_scores": result.get("grid_scores"),
            "overall_assessment": result.get("overall_assessment"),
            "hotspots": result.get("hotspots") or [],
            "ela_mean": result.get("ela_mean", 0.0),
            "ela_max": result.get("ela_max", 0.0),
            "method": result.get("method", "ela_local"),
        }
    )


# ─────────────────────────────────────────────────────────────
# Routes: full analyses
# ─────────────────────────────────────────────────────────────


async def _image_inputs(
    request: Request, image: UploadFile, claim: str, source_name: str, source_url: str, claimed_location: str
) -> dict[str, Any]:
    settings = _settings(request)
    inputs: dict[str, Any] = {
        "claim": check_text("claim", claim, settings.max_claim_chars),
        "source_name": check_text("source_name", source_name, settings.max_source_name_chars),
        "source_url": check_source_url(source_url, settings),
        "claimed_location": check_text("claimed_location", claimed_location, settings.max_location_chars),
    }
    data, _ = await read_upload(image, "image", settings, "image")
    inputs.update(
        image_bytes=data,
        file_hash=pipeline.compute_file_hash(data),
        filename=safe_filename(image.filename, "image"),
    )
    return inputs


@router.post(
    "/analyze/image",
    tags=["analysis"],
    dependencies=_write,
    responses={200: {"model": ImageAnalysisResponse}, **ERROR_RESPONSES},
    summary="Full multi-axis image analysis",
)
async def endpoint_full_image(
    request: Request,
    image: UploadFile = File(..., description="JPEG, PNG, WebP, GIF, BMP or TIFF"),
    claim: str = Form("", description="Caption or claim the image is said to support"),
    source_name: str = Form("", description="Publisher or account name"),
    source_url: str = Form("", description="Where the image was found (http/https)"),
    claimed_location: str = Form("", description="Where the image is said to be taken"),
    fast: bool = Form(False, description="Only run authenticity + ELA"),
):
    """
    Runs authenticity, ELA heatmap, EXIF/geolocation, context, fact-check and
    source credibility concurrently, then fuses them into one verdict.
    """
    inputs = await _image_inputs(request, image, claim, source_name, source_url, claimed_location)
    rt = _rt(request)
    async with await rt.slot():
        image_bytes = inputs.pop("image_bytes")
        return await pipeline.run_image_pipeline(rt, image_bytes, fast=fast, **inputs)


@router.post(
    "/analyze/voice",
    tags=["analysis"],
    dependencies=_write,
    responses={200: {"model": VoiceAnalysisResponse}, **ERROR_RESPONSES},
    summary="Synthetic voice detection",
)
async def endpoint_voice(
    request: Request, audio: UploadFile = File(..., description="WAV, MP3, FLAC, OGG, M4A or WebM")
):
    settings = _settings(request)
    data, sniffed = await read_upload(audio, "audio", settings, "audio")
    missing = voice_analyzer.missing_dependencies()
    if missing:
        raise _voice_unavailable(missing)
    file_hash = pipeline.compute_file_hash(data)
    filename = safe_filename(audio.filename, "audio")
    rt = _rt(request)
    cache_key = ("voice", pipeline.PIPELINE_VERSION, file_hash)
    result = rt.cache.get(cache_key)
    if result is None:
        async with await rt.slot():
            try:
                # The analyzer only sees a server-chosen name with the sniffed extension.
                result = await rt.run(
                    pipeline.analyze_voice,
                    data,
                    f"audio{sniffed.extension}",
                    timeout=settings.voice_timeout_s,
                )
            except pipeline.AxisTimeout:
                raise APIError(504, "timeout", "Voice analysis timed out.") from None
        if isinstance(result, dict) and result.get("error_code") == "feature_unavailable":
            raise _voice_unavailable(result.get("missing_dependencies") or ["librosa"])
        if not isinstance(result, dict) or result.get("verdict") == "error":
            logger.warning("Voice analysis could not process the file")
            raise APIError(422, "unprocessable_media", "The audio file could not be decoded or analyzed.")
        rt.cache.set(cache_key, result)
    result.update(filename=filename, sha256=file_hash, **risk_summary(result.get("ai_score")))
    result = pipeline.json_safe(result)
    rt.spawn_background(pipeline.save_analysis, file_hash, filename, "audio", result)
    return result


def _voice_unavailable(missing: list[str]) -> APIError:
    names = ", ".join(sorted({str(m) for m in missing}))
    return APIError(
        503,
        "feature_unavailable",
        f"Voice analysis is not available on this server (missing: {names}). "
        "Install the ML dependencies with: pip install -r requirements-ml.txt",
    )


@router.post(
    "/analyze/video",
    tags=["analysis"],
    dependencies=_write,
    responses={200: {"model": VideoAnalysisResponse}, **ERROR_RESPONSES},
    summary="Frame-by-frame video analysis",
)
async def endpoint_video(
    request: Request,
    video: UploadFile = File(..., description="MP4, MOV, WebM, AVI"),
    interval_sec: float = Form(2.0, description="Seconds between sampled frames (0.25-60)"),
):
    settings = _settings(request)
    if not (0.25 <= interval_sec <= 60.0) or interval_sec != interval_sec:
        raise APIError(422, "validation_error", "'interval_sec' must be between 0.25 and 60 seconds.")
    data, _ = await read_upload(video, "video", settings, "video")
    file_hash = pipeline.compute_file_hash(data)
    filename = safe_filename(video.filename, "video")
    rt = _rt(request)
    cache_key = ("video", pipeline.PIPELINE_VERSION, file_hash, round(interval_sec, 3))
    cached = rt.cache.get(cache_key)
    if cached is not None:
        cached.update(filename=filename, cached=True)
        rt.spawn_background(pipeline.save_analysis, file_hash, filename, "video", cached)
        return cached
    async with await rt.slot():
        try:
            result = await rt.run(
                pipeline.analyze_video, data, interval_sec, timeout=settings.video_timeout_s
            )
        except pipeline.AxisTimeout:
            raise APIError(504, "timeout", "Video analysis timed out.") from None
    if not isinstance(result, dict) or result.get("overall_verdict") == "error":
        raise APIError(422, "unprocessable_media", "No frames could be extracted from the video.")

    timeline_b64 = ""
    if result.get("timeline_image_bytes"):
        timeline_b64 = base64.b64encode(result["timeline_image_bytes"]).decode("ascii")
    suspicious = []
    for frame in result.get("suspicious_frames") or []:
        item = {k: v for k, v in frame.items() if k != "image_bytes"}
        if frame.get("image_bytes"):
            item["image_base64"] = base64.b64encode(frame["image_bytes"]).decode("ascii")
        suspicious.append(item)

    overall = result.get("overall_verdict")
    # The robust aggregate drives the risk; older analyzers only report the mean.
    ai_score = result.get("ai_score")
    if ai_score is None:
        ai_score = result.get("aggregate_ai_score")
    if ai_score is None:
        ai_score = result.get("average_ai_score")
    video_result = pipeline.json_safe(
        {
            "filename": filename,
            "sha256": file_hash,
            "verdict": result.get("verdict") or overall,
            "overall_verdict": overall,
            "ai_score": ai_score,
            "aggregate_ai_score": result.get("aggregate_ai_score"),
            "average_ai_score": result.get("average_ai_score"),
            **risk_summary(ai_score),
            "details": result.get("details"),
            "total_frames": result.get("total_frames"),
            "scored_frames": result.get("scored_frames"),
            "scene_cuts": result.get("scene_cuts"),
            "frame_detectors": result.get("frame_detectors"),
            "frame_scores": result.get("frame_scores") or [],
            "suspicious_segments": result.get("suspicious_segments") or [],
            "timeline_image_base64": timeline_b64,
            "suspicious_frames": suspicious,
            "cached": False,
        }
    )
    if video_result.get("scored_frames") != 0:
        rt.cache.set(cache_key, video_result)
    rt.spawn_background(pipeline.save_analysis, file_hash, filename, "video", video_result)
    return video_result


@router.post(
    "/analyze/batch",
    tags=["analysis"],
    dependencies=_write,
    responses={200: {"model": BatchResponse}, **ERROR_RESPONSES},
    summary="Authenticity (and context) for several images",
)
async def endpoint_batch(request: Request, images: list[UploadFile] = File(...), claim: str = Form("")):
    settings = _settings(request)
    rt = _rt(request)
    claim = check_text("claim", claim, settings.max_claim_chars)
    if len(images) > settings.max_batch_files:
        raise APIError(413, "too_many_files", f"At most {settings.max_batch_files} images per batch.")
    if len(images) > 1:
        # The middleware charged one token; charge the rest of the batch here.
        allowed, retry_after = request.app.state.limiter.acquire(
            client_ip(request, settings), len(images) - 1
        )
        if not allowed:
            raise APIError(
                429,
                "rate_limited",
                "Batch too large for the current rate limit.",
                headers={"Retry-After": str(int(retry_after))},
            )

    rejected: list[APIError] = []

    async def one(upload: UploadFile) -> dict[str, Any]:
        filename = safe_filename(upload.filename, "image")
        try:
            data, _ = await read_upload(upload, "image", settings, filename)
        except APIError as exc:
            rejected.append(exc)
            return {"filename": filename, "error": {"code": exc.code, "message": exc.message}}
        file_hash = pipeline.compute_file_hash(data)
        async with await rt.slot():
            jobs = [
                pipeline.run_axis(
                    rt,
                    "authenticity",
                    pipeline.analyze_image_authenticity,
                    data,
                    cache_key=("authenticity", pipeline.PIPELINE_VERSION, file_hash),
                )
            ]
            if claim:
                jobs.append(pipeline.run_axis(rt, "context", pipeline.analyze_context, data, claim))
            outcomes = await asyncio.gather(*jobs)
        item: dict[str, Any] = {
            "filename": filename,
            "sha256": file_hash,
            "authenticity": None,
            "context": None,
        }
        errors = {}
        for name, value, _, error in outcomes:
            item[name] = value
            if error:
                errors[name] = error
        if errors:
            item["task_errors"] = errors
        item = pipeline.json_safe(item)
        rt.spawn_background(pipeline.save_analysis, file_hash, filename, "batch", item)
        return item

    if not images:
        raise APIError(400, "missing_field", "'images' needs at least one file.")
    results = await asyncio.gather(*(one(img) for img in images))
    if rejected and len(rejected) == len(images):
        # Nothing could be analysed: answer with the error itself (413 wins
        # over 415 over the rest) instead of a 200 full of failures.
        worst = min(rejected, key=lambda e: {413: 0, 415: 1}.get(e.status, 2))
        details = [{**item["error"], "filename": item.get("filename")} for item in results]
        raise APIError(worst.status, worst.code, worst.message, details=details)
    return {"results": list(results), "total": len(results)}


@router.post(
    "/report/certificate",
    tags=["reports"],
    dependencies=_write,
    responses={
        200: {"content": {"application/pdf": {}}, "description": "PDF certificate"},
        **ERROR_RESPONSES,
    },
    response_class=Response,
    summary="Full analysis as a PDF certificate",
)
async def endpoint_certificate(
    request: Request,
    image: UploadFile = File(...),
    claim: str = Form(""),
    source_name: str = Form(""),
    source_url: str = Form(""),
    claimed_location: str = Form(""),
):
    """Runs the same pipeline as /analyze/image (cached results are reused) and renders a PDF."""
    settings = _settings(request)
    inputs = await _image_inputs(request, image, claim, source_name, source_url, claimed_location)
    rt = _rt(request)
    file_hash, filename = inputs["file_hash"], inputs["filename"]
    async with await rt.slot():
        image_bytes = inputs.pop("image_bytes")
        try:
            results = await pipeline.run_image_pipeline(rt, image_bytes, fast=False, **inputs)
        except (APIError, pipeline.ServerBusy):
            raise
        except Exception:
            logger.exception("Certificate analysis failed")
            raise APIError(500, "analysis_failed", "The analysis for the certificate failed.") from None
        synthesis = dict(results.get("synthesis") or {})
        synthesis.update(
            {
                k: results.get(k)
                for k in ("verdict", "trust_score", "risk_level", "risk_score", "confidence", "reasoning")
            }
        )
        verify_url = f"{settings.public_base_url}/analysis/{file_hash}" if settings.public_base_url else None
        try:
            pdf_bytes = await rt.run(
                generate_certificate,
                file_hash,
                filename,
                results.get("authenticity"),
                results.get("context"),
                results.get("fact_check"),
                results.get("geolocation"),
                results.get("credibility"),
                results.get("heatmap"),
                synthesis,
                verify_url,
                timeout=60.0,
            )
        except pipeline.AxisTimeout:
            raise APIError(504, "timeout", "Certificate rendering timed out.") from None
        except Exception:
            logger.exception("Certificate rendering failed")
            raise APIError(500, "certificate_failed", "The PDF certificate could not be generated.") from None
    if not isinstance(pdf_bytes, (bytes, bytearray)) or not bytes(pdf_bytes).startswith(b"%PDF"):
        logger.error("Certificate renderer returned no PDF")
        raise APIError(500, "certificate_failed", "The PDF certificate could not be generated.")
    rt.spawn_background(pipeline.save_report, file_hash, filename, pdf_bytes)
    return Response(
        content=bytes(pdf_bytes),
        media_type="application/pdf",
        headers={
            "Content-Disposition": content_disposition(f"TrustCheck_Report_{file_hash[:12]}.pdf"),
            "X-Trust-Score": str(results.get("trust_score", "")),
            "X-Risk-Level": str(results.get("risk_level", "")),
        },
    )


# ─────────────────────────────────────────────────────────────
# Frontend serving
# ─────────────────────────────────────────────────────────────


def find_ui_dir(base_dir: str = BASE_DIR) -> str | None:
    """The built Next.js static export (frontend/out), if present."""
    candidate = os.path.join(base_dir, "frontend", "out")
    if os.path.isfile(os.path.join(candidate, "index.html")):
        return candidate
    return None


# ─────────────────────────────────────────────────────────────
# Application factory
# ─────────────────────────────────────────────────────────────


# Modules with a ``preload_models()`` warm-up hook, each run as its own
# background job so a slow weight download cannot delay the others.
PRELOAD_MODULES = ("voice_analyzer", "latent_manifold_detector")


def _preload_module(name: str) -> None:
    import importlib

    try:
        module = importlib.import_module(name)
        preload = getattr(module, "preload_models", None)
        if callable(preload):
            preload()
    except Exception as exc:
        logger.info("Model preload in %s skipped (%s)", name, type(exc).__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings: Settings = app.state.settings
    rt: pipeline.Runtime = app.state.runtime
    configured = check_provider_status()
    logger.info(
        "TrustCheck %s starting; providers configured: %s; supabase: %s; auth: %s; ui: %s",
        VERSION,
        ", ".join(f"{k}={'yes' if v else 'no'}" for k, v in configured.items()),
        "yes" if os.environ.get("SUPABASE_URL") else "no",
        "on" if settings.auth_enabled else "off",
        app.state.ui_dir or "none",
    )
    preload_tasks: list[asyncio.Task] = []
    if settings.preload_models:
        # Warm heavy models in the background; the server accepts requests immediately.
        for name in PRELOAD_MODULES:
            task = asyncio.create_task(rt.run(_preload_module, name, timeout=600.0))
            task.add_done_callback(lambda t: t.cancelled() or t.exception())
            preload_tasks.append(task)
    app.state.preload_tasks = preload_tasks
    try:
        yield
    finally:
        for task in preload_tasks:
            task.cancel()
        await rt.drain(timeout=5.0)
        rt.shutdown()
        close_session()


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    logging.getLogger().setLevel(getattr(logging, settings.log_level, logging.INFO))
    Image.MAX_IMAGE_PIXELS = settings.max_image_pixels

    app = FastAPI(
        title="TrustCheck API",
        description="Media forensics and OSINT verification: authenticity, context and source credibility "
        "for images, audio and video.",
        version=VERSION,
        lifespan=lifespan,
        openapi_tags=[
            {"name": "analysis", "description": "Full analyses of images, audio, video and batches."},
            {"name": "single-axis", "description": "Run one verification axis on its own."},
            {"name": "reports", "description": "Downloadable PDF certificates."},
            {"name": "history", "description": "Stored analyses (requires Supabase)."},
            {"name": "health", "description": "Liveness and status."},
        ],
    )
    app.state.settings = settings
    app.state.runtime = pipeline.Runtime(settings)
    app.state.limiter = TokenBucketLimiter(settings.rate_limit_per_minute, settings.rate_limit_burst)
    app.state.ui_dir = find_ui_dir()

    _install_exception_handlers(app)
    _install_middleware(app, settings, app.state.limiter)
    app.include_router(router)

    if app.state.ui_dir:
        app.mount("/ui", StaticFiles(directory=app.state.ui_dir, html=True), name="frontend")

    @app.get("/", include_in_schema=False)
    def root_redirect():
        return RedirectResponse(url="/ui/" if app.state.ui_dir else "/docs")

    return app


app = create_app()


def _main() -> None:
    import uvicorn

    host = os.environ.get("HOST", "127.0.0.1").strip() or "127.0.0.1"
    try:
        port = int(os.environ.get("PORT", "8000"))
    except ValueError:
        port = 8000
    reload = os.environ.get("RELOAD", "").strip().lower() in ("1", "true", "yes", "on")
    uvicorn.run("app:app", host=host, port=port, reload=reload)


if __name__ == "__main__":
    _main()
