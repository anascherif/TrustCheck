"""
Typed, environment-driven settings for the TrustCheck API.

Every value can be overridden with an environment variable (or a line in
.env). Settings are read once and cached; tests build their own instance with
``Settings.from_env(overrides)`` or ``Settings(**fields)``.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from functools import lru_cache

_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off", ""}

DEFAULT_ORIGINS = (
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://localhost:8000",
    "http://127.0.0.1:8000",
)


def _get(env: Mapping[str, str], name: str) -> str | None:
    value = env.get(name)
    if value is None:
        return None
    value = value.strip()
    return value if value != "" else None


def _int(env, name, default, lo=None, hi=None) -> int:
    raw = _get(env, name)
    try:
        value = int(raw) if raw is not None else default
    except ValueError:
        value = default
    if lo is not None:
        value = max(lo, value)
    if hi is not None:
        value = min(hi, value)
    return value


def _float(env, name, default, lo=None, hi=None) -> float:
    raw = _get(env, name)
    try:
        value = float(raw) if raw is not None else default
    except ValueError:
        value = default
    if value != value:  # NaN
        value = default
    if lo is not None:
        value = max(lo, value)
    if hi is not None:
        value = min(hi, value)
    return value


def _bool(env, name, default: bool) -> bool:
    raw = env.get(name)
    if raw is None:
        return default
    raw = raw.strip().lower()
    if raw in _TRUE:
        return True
    if raw in _FALSE:
        return False
    return default


def _csv(env, name, default: tuple[str, ...]) -> tuple[str, ...]:
    raw = _get(env, name)
    if raw is None:
        return default
    return tuple(part.strip().rstrip("/") for part in raw.split(",") if part.strip())


@dataclass(frozen=True)
class Settings:
    # HTTP / CORS
    allowed_origins: tuple[str, ...] = DEFAULT_ORIGINS
    trust_proxy_headers: bool = False
    public_base_url: str | None = None

    # Upload limits (megabytes) and text limits (characters)
    max_image_mb: float = 15.0
    max_audio_mb: float = 25.0
    max_video_mb: float = 100.0
    max_batch_files: int = 10
    max_image_pixels: int = 50_000_000
    max_claim_chars: int = 2000
    max_source_name_chars: int = 200
    max_url_chars: int = 2048
    max_location_chars: int = 200

    # Timeouts (seconds)
    axis_timeout_s: float = 90.0
    synthesis_timeout_s: float = 30.0
    voice_timeout_s: float = 180.0
    video_timeout_s: float = 600.0
    llm_timeout_s: float = 30.0
    http_timeout_s: float = 10.0

    # Concurrency and caching
    executor_workers: int = 32
    max_concurrent_analyses: int = 4
    cache_ttl_s: float = 600.0
    cache_max_entries: int = 128

    # Abuse protection
    rate_limit_per_minute: float = 30.0
    rate_limit_burst: int = 10
    api_key: str | None = None
    api_key_protect_reads: bool = True

    # Optional features
    source_fetch_enabled: bool = False
    preload_models: bool = True
    log_level: str = "INFO"

    @property
    def max_image_bytes(self) -> int:
        return int(self.max_image_mb * 1024 * 1024)

    @property
    def max_audio_bytes(self) -> int:
        return int(self.max_audio_mb * 1024 * 1024)

    @property
    def max_video_bytes(self) -> int:
        return int(self.max_video_mb * 1024 * 1024)

    @property
    def max_request_bytes(self) -> int:
        """Hard cap on any request body (largest single upload + form overhead)."""
        largest = max(
            self.max_video_bytes,
            self.max_audio_bytes,
            self.max_image_bytes * max(1, self.max_batch_files),
        )
        return largest + 1024 * 1024

    @property
    def auth_enabled(self) -> bool:
        return bool(self.api_key)

    @property
    def rate_limit_enabled(self) -> bool:
        return self.rate_limit_per_minute > 0

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None, **overrides) -> Settings:
        env = os.environ if env is None else env
        base_url = _get(env, "PUBLIC_BASE_URL")
        settings = cls(
            allowed_origins=_csv(env, "ALLOWED_ORIGINS", DEFAULT_ORIGINS),
            trust_proxy_headers=_bool(env, "TRUST_PROXY_HEADERS", False),
            public_base_url=base_url.rstrip("/") if base_url else None,
            max_image_mb=_float(env, "MAX_IMAGE_MB", 15.0, lo=0.1, hi=200.0),
            max_audio_mb=_float(env, "MAX_AUDIO_MB", 25.0, lo=0.1, hi=500.0),
            max_video_mb=_float(env, "MAX_VIDEO_MB", 100.0, lo=0.1, hi=2000.0),
            max_batch_files=_int(env, "MAX_BATCH_FILES", 10, lo=1, hi=100),
            max_image_pixels=_int(env, "MAX_IMAGE_PIXELS", 50_000_000, lo=1_000_000),
            max_claim_chars=_int(env, "MAX_CLAIM_CHARS", 2000, lo=1, hi=20000),
            max_source_name_chars=_int(env, "MAX_SOURCE_NAME_CHARS", 200, lo=1, hi=2000),
            max_url_chars=_int(env, "MAX_URL_CHARS", 2048, lo=16, hi=8192),
            max_location_chars=_int(env, "MAX_LOCATION_CHARS", 200, lo=1, hi=2000),
            axis_timeout_s=_float(env, "AXIS_TIMEOUT_SECONDS", 90.0, lo=1.0),
            synthesis_timeout_s=_float(env, "SYNTHESIS_TIMEOUT_SECONDS", 30.0, lo=1.0),
            voice_timeout_s=_float(env, "VOICE_TIMEOUT_SECONDS", 180.0, lo=1.0),
            video_timeout_s=_float(env, "VIDEO_TIMEOUT_SECONDS", 600.0, lo=1.0),
            llm_timeout_s=_float(env, "LLM_TIMEOUT_SECONDS", 30.0, lo=1.0),
            http_timeout_s=_float(env, "HTTP_TIMEOUT_SECONDS", 10.0, lo=1.0),
            executor_workers=_int(env, "EXECUTOR_WORKERS", 32, lo=2, hi=256),
            max_concurrent_analyses=_int(env, "MAX_CONCURRENT_ANALYSES", 4, lo=1, hi=256),
            cache_ttl_s=_float(env, "CACHE_TTL_SECONDS", 600.0, lo=0.0),
            cache_max_entries=_int(env, "CACHE_MAX_ENTRIES", 128, lo=0, hi=100_000),
            rate_limit_per_minute=_float(env, "RATE_LIMIT_PER_MINUTE", 30.0, lo=0.0),
            rate_limit_burst=_int(env, "RATE_LIMIT_BURST", 10, lo=1),
            api_key=_get(env, "TRUSTCHECK_API_KEY"),
            api_key_protect_reads=_bool(env, "API_KEY_PROTECT_READS", True),
            source_fetch_enabled=_bool(env, "SOURCE_FETCH_ENABLED", False),
            preload_models=_bool(env, "PRELOAD_MODELS", True),
            log_level=(_get(env, "LOG_LEVEL") or "INFO").upper(),
        )
        return replace(settings, **overrides) if overrides else settings

    def public_dict(self) -> dict:
        """Settings safe to show to clients (no secrets)."""
        hidden = {"api_key"}
        out = {f.name: getattr(self, f.name) for f in fields(self) if f.name not in hidden}
        out["auth_enabled"] = self.auth_enabled
        return out


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings.from_env()
