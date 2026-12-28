"""
Pydantic models for the public API contract.

Small, stable responses (health, status, history, errors) are validated with
``response_model``. The large analysis payloads are documented with these
models in OpenAPI but returned as plain dicts, so new fields from the
analyzers never break a response.
"""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ErrorBody(BaseModel):
    code: str = Field(..., examples=["payload_too_large"])
    message: str = Field(..., examples=["Image exceeds the 15 MB limit."])
    request_id: str | None = None
    details: Any | None = None


class ErrorResponse(BaseModel):
    error: ErrorBody


class HealthResponse(BaseModel):
    status: str = "ok"
    version: str
    uptime_seconds: float


class ProviderInfo(BaseModel):
    name: str
    emoji: str = ""
    connected: bool


class StatusResponse(BaseModel):
    status: str
    version: str
    providers: dict[str, ProviderInfo]
    supabase_connected: bool
    auth_required: bool
    ui_available: bool
    limits: dict[str, Any]
    cache: dict[str, Any]
    recent_logs: list[str]


class HistoryItem(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str | None = None
    file_hash: str
    filename: str | None = None
    analysis_type: str | None = None
    created_at: str | None = None
    verdict: str | None = None
    risk_level: str | None = None
    trust_score: float | None = None


class HistoryResponse(BaseModel):
    analyses: list[HistoryItem]
    limit: int


class StoredAnalysis(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str | None = None
    file_hash: str
    filename: str | None = None
    analysis_type: str | None = None
    created_at: str | None = None
    results: dict[str, Any] = Field(default_factory=dict)


class ImageAnalysisResponse(BaseModel):
    """Top-level contract of POST /analyze/image (extra keys may appear)."""

    model_config = ConfigDict(extra="allow")

    filename: str
    sha256: str
    verdict: str = Field(
        ..., description="likely_authentic | inconclusive | likely_manipulated | likely_ai_generated"
    )
    risk_level: str = Field(..., description="LOW | MEDIUM | HIGH | CRITICAL")
    risk_score: float = Field(..., ge=0, le=1, description="0 = safe, 1 = almost certainly manipulated")
    trust_score: int = Field(..., ge=0, le=100, description="0-100, higher is more trustworthy")
    ai_score: float = Field(..., ge=0, le=1, description="Alias of risk_score kept for older clients")
    confidence: float | None = None
    reasoning: str
    interpretation: str
    fast: bool
    cached: bool = False
    synthesis: dict[str, Any]
    authenticity: dict[str, Any] | None = None
    heatmap: dict[str, Any]
    geolocation: dict[str, Any] | None = None
    context: dict[str, Any] | None = None
    fact_check: dict[str, Any] | None = None
    credibility: dict[str, Any] | None = None
    task_timings: dict[str, float]
    taskTimings: dict[str, float]
    task_errors: dict[str, str] = Field(default_factory=dict)
    timestamp: str


_RISK_LEVEL_DOC = "LOW | MEDIUM | HIGH | CRITICAL (same thresholds as images)"
_RISK_SCORE_DOC = "0-1; equals ai_score when present, else 0.5 (no evidence)"


class VoiceAnalysisResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    filename: str
    sha256: str
    verdict: str
    ai_score: float | None = Field(
        None, description="P(synthetic voice); null when there was too little speech"
    )
    risk_level: str = Field(..., description=_RISK_LEVEL_DOC)
    risk_score: float = Field(..., ge=0, le=1, description=_RISK_SCORE_DOC)
    trust_score: int = Field(..., ge=0, le=100)
    confidence: float | None = None
    details: str | None = None
    interpretation: str | None = None
    flags: list[Any] = Field(default_factory=list)
    features: dict[str, Any] = Field(default_factory=dict)


class VideoAnalysisResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    filename: str
    sha256: str
    verdict: str | None = None
    overall_verdict: str | None = Field(None, description="Same as verdict (kept for older clients)")
    ai_score: float | None = Field(None, description="Robust temporal aggregate of the frame scores")
    aggregate_ai_score: float | None = None
    average_ai_score: float | None = None
    risk_level: str = Field(..., description=_RISK_LEVEL_DOC)
    risk_score: float = Field(..., ge=0, le=1, description=_RISK_SCORE_DOC)
    trust_score: int = Field(..., ge=0, le=100)
    details: str | None = None
    total_frames: int | None = None
    scored_frames: int | None = None
    scene_cuts: int | None = None
    frame_detectors: str | None = Field(None, description='"math" by default, "math+llm" when opted in')
    frame_scores: list[Any] = Field(default_factory=list)
    suspicious_segments: list[dict[str, Any]] = Field(default_factory=list)
    timeline_image_base64: str = ""
    suspicious_frames: list[dict[str, Any]] = Field(default_factory=list)
    cached: bool = False


class BatchItem(BaseModel):
    model_config = ConfigDict(extra="allow")

    filename: str
    sha256: str | None = None
    authenticity: dict[str, Any] | None = None
    context: dict[str, Any] | None = None
    error: ErrorBody | None = None


class BatchResponse(BaseModel):
    results: list[BatchItem]
    total: int
