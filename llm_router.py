"""
Multi-provider LLM router.

Routes each request to the best available provider for the task type, with
fallback chains, bounded retries and a per-call deadline:

  fast text  -> Groq (llama-3.3-70b-versatile), then DeepSeek
  reasoning  -> DeepSeek (deepseek-chat), then Groq
  vision     -> OpenRouter primary vision model, then a second vision model

All providers expose the OpenAI-compatible /chat/completions contract and are
called through one pooled ``requests.Session``. Routing functions never raise:
on total failure they return a string starting with "[ERROR]" so callers can
degrade gracefully.

Model names and timeouts are configurable through environment variables
(GROQ_MODEL, DEEPSEEK_MODEL, OPENROUTER_VISION_MODEL,
OPENROUTER_VISION_FALLBACK_MODEL, LLM_TIMEOUT_SECONDS, LLM_MAX_RETRIES,
LLM_ROUTE_DEADLINE_SECONDS).
"""

from __future__ import annotations

import base64
import collections
import datetime
import io
import logging
import os
import random
import threading
import time
from typing import Any

import requests
from requests.adapters import HTTPAdapter

logger = logging.getLogger("trustcheck.router")

# ─────────────────────────────────────────────────────────────
# Provider configuration
# ─────────────────────────────────────────────────────────────

PROVIDERS: dict[str, dict[str, Any]] = {
    "groq": {
        "name": "Groq",
        "base_url": "https://api.groq.com/openai/v1/chat/completions",
        "env_key": "GROQ_API_KEY",
        "model": os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile"),
        "emoji": "⚡",
        "max_tokens": 2048,
        "json_mode": True,
    },
    "deepseek": {
        "name": "DeepSeek",
        "base_url": "https://api.deepseek.com/v1/chat/completions",
        "env_key": "DEEPSEEK_API_KEY",
        "model": os.environ.get("DEEPSEEK_MODEL", "deepseek-chat"),
        "emoji": "🧠",
        "max_tokens": 2048,
        "json_mode": True,
    },
    "openrouter": {
        "name": "OpenRouter",
        "base_url": "https://openrouter.ai/api/v1/chat/completions",
        "env_key": "OPENROUTER_API_KEY",
        "model": os.environ.get("OPENROUTER_VISION_MODEL", "meta-llama/llama-3.2-11b-vision-instruct"),
        # The fallback must also be a vision-capable model.
        "fallback_model": os.environ.get("OPENROUTER_VISION_FALLBACK_MODEL", "qwen/qwen2.5-vl-72b-instruct"),
        "emoji": "👁️",
        "max_tokens": 2048,
        "json_mode": False,
    },
    "huggingface": {
        "name": "HuggingFace",
        "base_url": "https://router.huggingface.co/hf-inference/models/",
        "env_key": "HF_API_KEY",
        "emoji": "🤗",
    },
}

RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}
OPENROUTER_REFERER = (os.environ.get("PUBLIC_BASE_URL") or "").strip() or "https://trustcheck.local"


def _env_float(name: str, default: float) -> float:
    try:
        value = float(os.environ.get(name, default))
        return value if value > 0 else default
    except (TypeError, ValueError):
        return default


def _timeouts() -> tuple[float, float]:
    read = _env_float("LLM_TIMEOUT_SECONDS", 30.0)
    return (min(5.0, read), read)


def _max_retries() -> int:
    try:
        return max(0, min(5, int(os.environ.get("LLM_MAX_RETRIES", "2"))))
    except ValueError:
        return 2


# ─────────────────────────────────────────────────────────────
# Shared HTTP session (connection pooling, thread-safe lazy init)
# ─────────────────────────────────────────────────────────────

_session: requests.Session | None = None
_session_lock = threading.Lock()


def get_session() -> requests.Session:
    """Process-wide pooled session for all outbound provider calls."""
    global _session
    if _session is None:
        with _session_lock:
            if _session is None:
                s = requests.Session()
                adapter = HTTPAdapter(pool_connections=8, pool_maxsize=32, max_retries=0)
                s.mount("https://", adapter)
                s.mount("http://", adapter)
                s.headers.update({"User-Agent": "TrustCheck/2.1"})
                _session = s
    return _session


def close_session() -> None:
    global _session
    with _session_lock:
        if _session is not None:
            _session.close()
            _session = None


# ─────────────────────────────────────────────────────────────
# API keys
# ─────────────────────────────────────────────────────────────


def get_api_key(provider_id: str) -> str | None:
    """API key for a provider, or None when unset or blank."""
    value = (os.environ.get(PROVIDERS[provider_id]["env_key"]) or "").strip()
    return value or None


def check_provider_status() -> dict[str, bool]:
    """provider_id -> whether an API key is configured (not whether it works)."""
    return {pid: get_api_key(pid) is not None for pid in PROVIDERS}


# ─────────────────────────────────────────────────────────────
# Low-level calls
# ─────────────────────────────────────────────────────────────


class ProviderError(RuntimeError):
    """A provider call failed; ``reason`` is short and safe to show."""

    def __init__(self, reason: str, status: int = 0, retry_after: float | None = None):
        super().__init__(reason)
        self.reason = reason
        self.status = status
        self.retry_after = retry_after


def _retry_after_seconds(resp: requests.Response) -> float | None:
    value = resp.headers.get("Retry-After")
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        return None


def _call_openai_compatible(
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict],
    max_tokens: int = 2048,
    temperature: float = 0.3,
    extra_headers: dict | None = None,
    json_mode: bool = False,
    timeout: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """POST one chat completion. Raises ProviderError with a sanitized reason."""
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    if extra_headers:
        headers.update(extra_headers)
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    try:
        resp = get_session().post(base_url, headers=headers, json=payload, timeout=timeout or _timeouts())
    except requests.exceptions.Timeout as exc:
        raise ProviderError("timeout") from exc
    except requests.exceptions.ConnectionError as exc:
        raise ProviderError("connection error") from exc
    except requests.exceptions.RequestException as exc:
        raise ProviderError(type(exc).__name__) from exc

    if resp.status_code >= 400:
        raise ProviderError(f"HTTP {resp.status_code}", resp.status_code, _retry_after_seconds(resp))
    try:
        return resp.json()
    except ValueError as exc:
        raise ProviderError("invalid JSON from provider", resp.status_code) from exc


def _extract_content(result: Any) -> str:
    try:
        content = result["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        raise ProviderError("unexpected response shape") from None
    if isinstance(content, list):  # some providers return content parts
        content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
    if not isinstance(content, str) or not content.strip():
        raise ProviderError("empty completion")
    return content


def _retry_with_backoff(
    fn, max_retries: int | None = None, base_delay: float = 1.0, deadline: float | None = None
):
    """
    Run ``fn`` with exponential backoff (plus jitter) on retryable failures:
    429, 5xx, connection errors and timeouts. Honors Retry-After (capped) and
    never sleeps past ``deadline`` (a time.monotonic() value).
    """
    retries = _max_retries() if max_retries is None else max_retries
    for attempt in range(retries + 1):
        try:
            return fn()
        except ProviderError as exc:
            retryable = exc.status == 0 or exc.status in RETRYABLE_STATUS
            if not retryable or attempt >= retries:
                raise
            wait = exc.retry_after if exc.retry_after is not None else base_delay * (2**attempt)
            wait = min(wait, 10.0) + random.uniform(0, 0.25)
            if deadline is not None and time.monotonic() + wait >= deadline:
                raise
            time.sleep(wait)
    raise ProviderError("retries exhausted")  # pragma: no cover


def _complete(
    provider_id: str,
    messages: list[dict],
    temperature: float,
    *,
    model: str | None = None,
    json_mode: bool = False,
    extra_headers: dict | None = None,
    deadline: float | None = None,
) -> str:
    cfg = PROVIDERS[provider_id]
    key = get_api_key(provider_id)
    if not key:
        raise ProviderError("not configured")
    use_json = bool(json_mode and cfg.get("json_mode", False))

    def attempt(json_flag: bool) -> str:
        result = _retry_with_backoff(
            lambda: _call_openai_compatible(
                cfg["base_url"],
                key,
                model or cfg["model"],
                messages,
                cfg["max_tokens"],
                temperature,
                extra_headers,
                json_flag,
            ),
            deadline=deadline,
        )
        return _extract_content(result)

    try:
        return attempt(use_json)
    except ProviderError as exc:
        # Some models reject response_format; retry once in plain mode.
        if use_json and exc.status in (400, 422):
            return attempt(False)
        raise


def _text_messages(prompt: str, system_prompt: str) -> list[dict]:
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    return messages


def _route_chain(
    chain: list[str], messages: list[dict], temperature: float, json_mode: bool, error_text: str
) -> str:
    deadline = time.monotonic() + _env_float("LLM_ROUTE_DEADLINE_SECONDS", 75.0)
    configured = [p for p in chain if get_api_key(p)]
    for idx, pid in enumerate(configured):
        try:
            return _complete(pid, messages, temperature, json_mode=json_mode, deadline=deadline)
        except ProviderError as exc:
            nxt = configured[idx + 1] if idx + 1 < len(configured) else "none"
            _log_fallback(pid, nxt, exc.reason)
        if time.monotonic() >= deadline:
            break
    return error_text


# ─────────────────────────────────────────────────────────────
# Routing functions
# ─────────────────────────────────────────────────────────────


def route_text(
    prompt: str, system_prompt: str = "", temperature: float = 0.3, json_mode: bool = False
) -> str:
    """Fast text route: Groq first, DeepSeek as fallback."""
    return _route_chain(
        ["groq", "deepseek"],
        _text_messages(prompt, system_prompt),
        temperature,
        json_mode,
        "[ERROR] No text LLM provider available. Please set GROQ_API_KEY or DEEPSEEK_API_KEY.",
    )


def route_reasoning(prompt: str, system_prompt: str = "", json_mode: bool = False) -> str:
    """Reasoning route: DeepSeek first, Groq as fallback."""
    return _route_chain(
        ["deepseek", "groq"],
        _text_messages(prompt, system_prompt),
        0.2,
        json_mode,
        "[ERROR] No reasoning LLM provider available. Please set DEEPSEEK_API_KEY or GROQ_API_KEY.",
    )


def _guess_mime_from_b64(image_b64: str) -> str:
    prefix = image_b64[:12]
    if prefix.startswith("iVBOR"):
        return "image/png"
    if prefix.startswith("R0lG"):
        return "image/gif"
    if prefix.startswith("UklGR"):
        return "image/webp"
    return "image/jpeg"


def route_vision(
    prompt: str,
    image_b64: str,
    system_prompt: str = "",
    temperature: float = 0.3,
    mime_type: str | None = None,
) -> str:
    """Vision route: OpenRouter primary vision model, then the fallback vision model."""
    if not get_api_key("openrouter"):
        return "[ERROR] No Vision LLM provider available. Please set OPENROUTER_API_KEY."

    mime = mime_type or _guess_mime_from_b64(image_b64)
    messages: list[dict] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append(
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{image_b64}"}},
            ],
        }
    )
    cfg = PROVIDERS["openrouter"]
    extra_headers = {"HTTP-Referer": OPENROUTER_REFERER, "X-Title": "TrustCheck"}
    deadline = time.monotonic() + _env_float("LLM_ROUTE_DEADLINE_SECONDS", 75.0)

    models = [cfg["model"]]
    if cfg.get("fallback_model") and cfg["fallback_model"] != cfg["model"]:
        models.append(cfg["fallback_model"])
    for idx, model in enumerate(models):
        try:
            return _complete(
                "openrouter",
                messages,
                temperature,
                model=model,
                extra_headers=extra_headers,
                deadline=deadline,
            )
        except ProviderError as exc:
            nxt = models[idx + 1] if idx + 1 < len(models) else "none"
            _log_fallback(f"openrouter:{model}", nxt, exc.reason)
        if time.monotonic() >= deadline:
            break
    return "[ERROR] All vision models failed. Please try again later."


# ─────────────────────────────────────────────────────────────
# Hugging Face inference helper
# ─────────────────────────────────────────────────────────────


def call_huggingface(model_id: str, image_bytes: bytes, task: str = "image-classification") -> Any:
    """
    Call the Hugging Face inference API for an image task.

    Waits (bounded) while the model is loading. Returns parsed JSON or an
    "[ERROR] ..." string.
    """
    hf_key = get_api_key("huggingface")
    if not hf_key:
        return "[ERROR] HuggingFace API key not set. Please set HF_API_KEY."
    url = f"{PROVIDERS['huggingface']['base_url']}{model_id}"
    headers = {"Authorization": f"Bearer {hf_key}"}
    deadline = time.monotonic() + 90.0
    for attempt in range(4):
        try:
            resp = get_session().post(url, headers=headers, data=image_bytes, timeout=(5.0, 60.0))
        except requests.exceptions.RequestException:
            if time.monotonic() + 3 >= deadline:
                break
            time.sleep(3)
            continue
        if resp.status_code == 503:
            try:
                wait_time = float(resp.json().get("estimated_time", 15))
            except Exception:
                wait_time = 15.0
            wait_time = max(1.0, min(wait_time, 30.0))
            if time.monotonic() + wait_time >= deadline:
                break
            logger.info(
                "HF model %s is loading, waiting %.0fs (attempt %d)", model_id, wait_time, attempt + 1
            )
            time.sleep(wait_time)
            continue
        if resp.status_code in (429, 500, 502, 504):
            time.sleep(min(3 * (attempt + 1), max(0.0, deadline - time.monotonic())))
            continue
        if resp.status_code >= 400:
            return f"[ERROR] HuggingFace API error (HTTP {resp.status_code})"
        try:
            return resp.json()
        except ValueError:
            return "[ERROR] HuggingFace returned invalid JSON"
    return f"[ERROR] HuggingFace model {model_id} did not respond in time."


# ─────────────────────────────────────────────────────────────
# Image helpers
# ─────────────────────────────────────────────────────────────


def encode_image_to_base64(image_bytes: bytes) -> str:
    """Encode raw image bytes to base64 for vision APIs."""
    return base64.b64encode(image_bytes).decode("ascii")


def prepare_image_for_vision(image_bytes: bytes, max_side: int = 1536, quality: int = 90) -> tuple[str, str]:
    """
    Downscale a large image before sending it to a vision model.

    Vision models resize inputs internally, so sending a 20 MP original only
    costs bandwidth and latency. Small images are passed through untouched.
    Returns (base64, mime_type).
    """
    try:
        from PIL import Image, ImageOps

        with Image.open(io.BytesIO(image_bytes)) as img:
            fmt = (img.format or "").upper()
            small = max(img.size) <= max_side and len(image_bytes) <= 4 * 1024 * 1024
            if small and fmt in ("JPEG", "PNG", "WEBP", "GIF"):
                return encode_image_to_base64(image_bytes), Image.MIME.get(fmt, "image/jpeg")
            work: Image.Image = ImageOps.exif_transpose(img)
            work.thumbnail((max_side, max_side))
            if work.mode not in ("RGB", "L"):
                work = work.convert("RGB")
            buf = io.BytesIO()
            work.save(buf, format="JPEG", quality=quality, optimize=True)
            return encode_image_to_base64(buf.getvalue()), "image/jpeg"
    except Exception:
        return encode_image_to_base64(image_bytes), "image/jpeg"


# ─────────────────────────────────────────────────────────────
# Fallback log (exposed on /status, so messages stay short and generic)
# ─────────────────────────────────────────────────────────────

_fallback_logs: collections.deque[str] = collections.deque(maxlen=100)
_fallback_lock = threading.Lock()


def _log_fallback(from_provider: str, to_provider: str, reason: str) -> None:
    reason = (reason or "error")[:80]
    stamp = datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    msg = f"{stamp} [{from_provider}] failed ({reason}) -> [{to_provider}]"
    logger.warning(msg)
    with _fallback_lock:
        _fallback_logs.append(msg)


def get_fallback_logs() -> list[str]:
    with _fallback_lock:
        return list(_fallback_logs)
