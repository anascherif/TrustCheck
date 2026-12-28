"""
Analysis orchestration shared by the API endpoints.

``Runtime`` owns the process-wide resources (thread pool, result cache,
concurrency limit, background persistence tasks). ``run_image_pipeline`` runs
every image axis concurrently with per-axis timeouts and caching, fuses them
with the scoring engine and flattens the verdict for clients. It is used by
both POST /analyze/image and POST /report/certificate, so the certificate
always reflects exactly the same analysis.

Blocking analyzer functions run in the thread pool with the caller's
contextvars (request id) copied in. A timed-out thread cannot be killed in
Python, so timeouts return a fallback result immediately, queued work is
cancelled, and the concurrency semaphore stops abandoned work from piling up.
"""

from __future__ import annotations

import asyncio
import base64
import contextvars
import datetime
import hashlib
import logging
import math
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import scoring
from authenticity import analyze_image_authenticity
from cache import TTLCache
from config import Settings
from context import analyze_context
from credibility import analyze_credibility
from database import save_analysis, save_report
from fact_check import fact_check_claim
from geolocation import analyze_geolocation
from heatmap import generate_heatmap
from scoring import score_to_risk_level, synthesize_results
from video_analyzer import analyze_video
from voice_analyzer import analyze_voice

logger = logging.getLogger("trustcheck.pipeline")

# Part of every cache key: bump whenever analyzer output or fusion changes.
PIPELINE_VERSION = "2.2"


class AxisTimeout(Exception):
    pass


class ServerBusy(Exception):
    pass


def compute_file_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _text_key(*parts: str) -> str:
    """Short stable digest of text inputs for cache keys."""
    h = hashlib.sha256()
    for part in parts:
        h.update((part or "").encode("utf-8", "replace"))
        h.update(b"\x00")
    return h.hexdigest()[:32]


class Runtime:
    """Process-wide execution resources; one per FastAPI app."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.cache = TTLCache(settings.cache_max_entries, settings.cache_ttl_s)
        self._executor: ThreadPoolExecutor | None = None
        self._semaphore: asyncio.Semaphore | None = None
        self._semaphore_loop: asyncio.AbstractEventLoop | None = None
        self._background: set = set()
        self.started_at = time.monotonic()

    # ── executor ──────────────────────────────────────────────
    @property
    def executor(self) -> ThreadPoolExecutor:
        if self._executor is None:
            self._executor = ThreadPoolExecutor(
                max_workers=self.settings.executor_workers, thread_name_prefix="trustcheck"
            )
        return self._executor

    def shutdown(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)
            self._executor = None

    async def run(self, fn: Callable, *args, timeout: float | None = None, **kwargs) -> Any:
        """Run a blocking callable in the pool with a timeout and copied contextvars."""
        ctx = contextvars.copy_context()
        cf = self.executor.submit(ctx.run, fn, *args, **kwargs)
        fut = asyncio.wrap_future(cf)
        try:
            if timeout is None:
                return await fut
            return await asyncio.wait_for(asyncio.shield(fut), timeout)
        except TimeoutError:
            cf.cancel()  # only succeeds if it never started
            # The thread keeps running; consume its eventual outcome quietly.
            fut.add_done_callback(lambda f: f.cancelled() or f.exception())
            raise AxisTimeout(getattr(fn, "__name__", "task")) from None
        except asyncio.CancelledError:
            cf.cancel()
            raise

    # ── concurrency limit ─────────────────────────────────────
    def _get_semaphore(self) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        if self._semaphore is None or self._semaphore_loop is not loop:
            self._semaphore = asyncio.Semaphore(self.settings.max_concurrent_analyses)
            self._semaphore_loop = loop
        return self._semaphore

    async def slot(self, wait_timeout: float | None = None):
        """Acquire an analysis slot; raises ServerBusy if none frees up in time."""
        sem = self._get_semaphore()
        wait = self.settings.axis_timeout_s if wait_timeout is None else wait_timeout
        try:
            await asyncio.wait_for(sem.acquire(), wait)
        except TimeoutError:
            raise ServerBusy() from None
        return _SlotRelease(sem)

    # ── background persistence ────────────────────────────────
    def spawn_background(self, fn: Callable, *args) -> asyncio.Task | None:
        """Fire-and-forget blocking work, keeping a strong reference to the task."""

        async def runner():
            try:
                await self.run(fn, *args, timeout=60.0)
            except Exception as exc:
                logger.warning(
                    "Background task %s failed (%s)", getattr(fn, "__name__", "task"), type(exc).__name__
                )

        try:
            task = asyncio.get_running_loop().create_task(runner())
        except RuntimeError:
            return None
        self._background.add(task)
        task.add_done_callback(self._background.discard)
        return task

    async def drain(self, timeout: float = 5.0) -> None:
        pending = [t for t in self._background if not t.done()]
        if pending:
            await asyncio.wait(pending, timeout=timeout)

    @property
    def uptime(self) -> float:
        return round(time.monotonic() - self.started_at, 1)


class _SlotRelease:
    def __init__(self, sem: asyncio.Semaphore):
        self._sem = sem

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        self._sem.release()
        return False


# ─────────────────────────────────────────────────────────────
# Per-axis execution
# ─────────────────────────────────────────────────────────────


LLM_AXES = {"context", "fact_check", "credibility"}


def _is_cacheable(name: str, result: Any) -> bool:
    """Cache real results only; an LLM axis answered without its model is retried next time."""
    if not isinstance(result, dict):
        return False
    if result.get("verdict") == "error" or result.get("model_used") == "none":
        return False
    return not (name in LLM_AXES and result.get("llm_available") is False)


AXIS_FALLBACKS: dict[str, Callable[[str], dict[str, Any]]] = {
    "authenticity": lambda why: {
        "verdict": "inconclusive",
        "confidence": 0.0,
        "model_used": "none",
        "details": f"Authenticity analysis unavailable ({why}).",
    },
    "heatmap": lambda why: {
        "heatmap_image_bytes": None,
        "grid_scores": None,
        "hotspots": [],
        "ela_mean": 0.0,
        "ela_max": 0.0,
        "method": "ela_failed",
        "overall_assessment": f"ELA analysis unavailable ({why}).",
    },
    "geolocation": lambda why: {
        "has_gps": False,
        "verdict": "unavailable",
        "camera_info": {},
        "forensic_signals": [],
        "details": f"EXIF/geolocation analysis unavailable ({why}).",
    },
    "context": lambda why: {
        "match_score": 0.5,
        "verdict": "uncertain",
        "llm_available": False,
        "analysis": f"Context analysis unavailable ({why}).",
    },
    "fact_check": lambda why: {
        "verdict": "unverifiable",
        "score": 0.5,
        "source": "none",
        "google_results": [],
        "llm_analysis": None,
        "details": f"Fact check unavailable ({why}).",
    },
    "credibility": lambda why: {
        "credibility_score": 0.5,
        "verdict": "unknown",
        "llm_available": False,
        "risk_indicators": [],
        "analysis": f"Credibility analysis unavailable ({why}).",
    },
}


async def run_axis(
    rt: Runtime, name: str, fn: Callable, *args, cache_key: tuple | None = None, timeout: float | None = None
) -> tuple[str, dict[str, Any], float, str | None]:
    """Run one axis. Returns (name, result, seconds, error_code_or_None)."""
    t0 = time.perf_counter()
    if cache_key is not None:
        cached = rt.cache.get(cache_key)
        if cached is not None:
            return name, cached, round(time.perf_counter() - t0, 3), None
    try:
        result = await rt.run(fn, *args, timeout=timeout or rt.settings.axis_timeout_s)
        if not isinstance(result, dict):
            raise TypeError("axis returned a non-dict result")
    except AxisTimeout:
        logger.warning("Axis %s timed out", name)
        return name, AXIS_FALLBACKS[name]("timeout"), round(time.perf_counter() - t0, 3), "timeout"
    except Exception:
        logger.exception("Axis %s failed", name)
        return name, AXIS_FALLBACKS[name]("internal error"), round(time.perf_counter() - t0, 3), "failed"
    if cache_key is not None and _is_cacheable(name, result):
        rt.cache.set(cache_key, result)
    return name, result, round(time.perf_counter() - t0, 3), None


# ─────────────────────────────────────────────────────────────
# Verdict flattening
# ─────────────────────────────────────────────────────────────


def _finite(value: Any, default: float | None = None) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def score_to_verdict(score: float) -> str:
    """Fallback verdict (same vocabulary as scoring.py) when synthesis has none."""
    if score >= scoring.MANIPULATED_RISK:
        return "likely_manipulated"
    if score <= scoring.AUTHENTIC_RISK:
        return "likely_authentic"
    return "inconclusive"


def flatten_verdict(synthesis: dict[str, Any]) -> dict[str, Any]:
    """Top-level verdict fields, taken from the synthesis with safe fallbacks."""
    synthesis = synthesis or {}
    risk_score = _finite(synthesis.get("risk_score"))
    trust = _finite(synthesis.get("trust_score"))
    if risk_score is None and trust is not None:
        risk_score = 1.0 - max(0.0, min(100.0, trust)) / 100.0
    if risk_score is None:
        risk_score = 0.5
    risk_score = round(max(0.0, min(1.0, risk_score)), 4)
    trust_score = round(max(0.0, min(100.0, trust if trust is not None else (1.0 - risk_score) * 100.0)))

    risk_level = synthesis.get("risk_level")
    if not isinstance(risk_level, str) or not risk_level:
        risk_level = score_to_risk_level(risk_score)
    verdict = synthesis.get("verdict")
    if not isinstance(verdict, str) or not verdict:
        verdict = score_to_verdict(risk_score)
    confidence = _finite(synthesis.get("confidence"))
    if confidence is not None:
        confidence = round(max(0.0, min(1.0, confidence)), 4)

    reasoning = synthesis.get("narrative") or synthesis.get("reasoning")
    if not isinstance(reasoning, str) or not reasoning.strip() or reasoning.startswith("[ERROR]"):
        decisive = synthesis.get("decisive_factor")
        reasoning = f"Risk level {risk_level} ({risk_score:.0%})." + (
            f" Decisive signal: {decisive}." if decisive and decisive != "unknown" else ""
        )
        synthesis["narrative"] = reasoning
    return {
        "verdict": verdict,
        "risk_level": risk_level,
        "risk_score": risk_score,
        "trust_score": trust_score,
        "ai_score": risk_score,
        "confidence": confidence,
        "reasoning": reasoning,
        "interpretation": reasoning,
    }


def _formula_synthesis(auth: dict[str, Any], heatmap: dict[str, Any], why: str) -> dict[str, Any]:
    """Last-resort fixed formula: never claims authenticity in degraded mode."""
    risk = _finite(auth.get("fused_risk_score"))
    if risk is None:
        conf = _finite(auth.get("confidence"), 0.5) or 0.0
        verdict = auth.get("verdict")
        risk = (
            conf
            if verdict == "likely_ai_generated"
            else (1 - conf) * 0.5
            if verdict == "likely_authentic"
            else 0.5
        )
    ela = _finite(heatmap.get("ela_mean"), 0.0) or 0.0
    risk = round(max(0.0, min(1.0, 0.8 * risk + 0.2 * min(1.0, ela * 8))), 4)
    if auth.get("verdict") == "likely_ai_generated":
        verdict = "likely_ai_generated"
    elif risk >= scoring.MANIPULATED_RISK:
        verdict = "likely_manipulated"
    else:
        verdict = "inconclusive"
    return {
        "verdict": verdict,
        "risk_level": score_to_risk_level(risk),
        "risk_score": risk,
        "trust_score": round((1.0 - risk) * 100),
        "decisive_factor": "partial analysis (scoring engine unavailable)",
        "narrative": "",
        "degraded": why,
    }


def _fallback_synthesis(
    auth: dict[str, Any],
    heatmap: dict[str, Any],
    why: str,
    context: dict[str, Any] | None = None,
    fact_check: dict[str, Any] | None = None,
    credibility: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Synthesis used when the scoring engine failed or timed out: the real
    engine without its narrative LLM first (deterministic and fast), then a
    fixed formula if even that fails.
    """
    try:
        synthesis = scoring.synthesize_results(
            auth or {}, context, fact_check, credibility, heatmap or {}, use_llm=False
        )
        if not isinstance(synthesis, dict):
            raise TypeError("synthesis returned a non-dict result")
    except Exception:
        logger.exception("Deterministic synthesis failed; using the fixed formula")
        return _formula_synthesis(auth or {}, heatmap or {}, why)
    synthesis["degraded"] = why
    return synthesis


def _unpack_heatmap(hm: dict[str, Any]) -> dict[str, Any]:
    heatmap_b64 = hm.get("heatmap_image_base64") or ""
    if not heatmap_b64 and hm.get("heatmap_image_bytes"):
        heatmap_b64 = base64.b64encode(hm["heatmap_image_bytes"]).decode("ascii")
    return {
        "heatmap_image_base64": heatmap_b64,
        "grid_scores": hm.get("grid_scores"),
        "overall_assessment": hm.get("overall_assessment"),
        "hotspots": hm.get("hotspots") or [],
        "ela_mean": hm.get("ela_mean", 0.0),
        "ela_max": hm.get("ela_max", 0.0),
        "method": hm.get("method", "ela_local"),
    }


def json_safe(value: Any) -> Any:
    """Recursively replace NaN/Infinity, bytes and numpy scalars with JSON-safe values."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(v) for v in value]
    if isinstance(value, (bytes, bytearray)):
        return base64.b64encode(bytes(value)).decode("ascii")
    if value is None or isinstance(value, (str, int, bool)):
        return value
    item = getattr(value, "item", None)
    if callable(item):
        try:
            return json_safe(item())
        except (TypeError, ValueError):
            pass
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        return json_safe(tolist())
    return str(value)


async def _degraded_synthesis(
    rt: Runtime, evidence: dict[str, Any], heatmap: dict[str, Any], why: str
) -> dict[str, Any]:
    auth = evidence.get("authenticity") or {}
    try:
        return await rt.run(
            _fallback_synthesis,
            auth,
            heatmap,
            why,
            evidence.get("context"),
            evidence.get("fact_check"),
            evidence.get("credibility"),
            timeout=10.0,
        )
    except Exception:
        return _formula_synthesis(auth, heatmap or {}, why)


# ─────────────────────────────────────────────────────────────
# Image pipeline
# ─────────────────────────────────────────────────────────────


async def run_image_pipeline(
    rt: Runtime,
    image_bytes: bytes,
    *,
    file_hash: str,
    filename: str,
    claim: str = "",
    source_name: str = "",
    source_url: str = "",
    claimed_location: str = "",
    fast: bool = False,
    persist: bool = True,
) -> dict[str, Any]:
    """Run all image axes concurrently and return the full API result."""
    settings = rt.settings
    v = PIPELINE_VERSION
    full_key = ("image", v, file_hash, _text_key(claim, source_name, source_url, claimed_location), fast)
    cached = rt.cache.get(full_key)
    if cached is not None:
        cached["filename"] = filename
        cached["cached"] = True
        if persist:
            rt.spawn_background(save_analysis, file_hash, filename, "image", cached)
        return cached

    claim_key = _text_key(claim)
    jobs = [
        run_axis(
            rt,
            "authenticity",
            analyze_image_authenticity,
            image_bytes,
            cache_key=("authenticity", v, file_hash),
        ),
        run_axis(rt, "heatmap", generate_heatmap, image_bytes, cache_key=("heatmap", v, file_hash)),
    ]
    if not fast:
        jobs.append(
            run_axis(
                rt,
                "geolocation",
                analyze_geolocation,
                image_bytes,
                claimed_location,
                cache_key=("geolocation", v, file_hash, _text_key(claimed_location)),
            )
        )
        if claim:
            jobs.append(
                run_axis(
                    rt,
                    "context",
                    analyze_context,
                    image_bytes,
                    claim,
                    cache_key=("context", v, file_hash, claim_key),
                )
            )
            jobs.append(
                run_axis(rt, "fact_check", fact_check_claim, claim, cache_key=("fact_check", v, claim_key))
            )
        if claim or source_name or source_url:
            jobs.append(
                run_axis(
                    rt,
                    "credibility",
                    analyze_credibility,
                    source_name,
                    claim,
                    source_url,
                    settings.source_fetch_enabled,
                    cache_key=("credibility", v, _text_key(source_name, claim, source_url)),
                )
            )

    logger.info("Running %d analysis axes (fast=%s)", len(jobs), fast)
    outcomes = await asyncio.gather(*jobs)

    axis: dict[str, Any] = {"geolocation": None, "context": None, "fact_check": None, "credibility": None}
    timings: dict[str, float] = {}
    errors: dict[str, str] = {}
    for name, value, elapsed, error in outcomes:
        axis[name] = value
        timings[name] = elapsed
        if error:
            errors[name] = error

    hm_raw = axis.pop("heatmap") or {}
    # Axes that failed or timed out are missing evidence, not neutral evidence.
    evidence = {
        k: (None if k in errors else axis.get(k))
        for k in ("authenticity", "context", "fact_check", "credibility")
    }

    hm_for_scoring = {} if "heatmap" in errors else hm_raw
    t0 = time.perf_counter()
    try:
        synthesis = await rt.run(
            synthesize_results,
            evidence["authenticity"] or {},
            evidence["context"],
            evidence["fact_check"],
            evidence["credibility"],
            hm_for_scoring,
            timeout=settings.synthesis_timeout_s,
        )
        if not isinstance(synthesis, dict):
            raise TypeError("synthesis returned a non-dict result")
    except AxisTimeout:
        # Usually the narrative LLM is slow: fall back to the deterministic engine.
        logger.warning("Synthesis timed out; retrying without the narrative model")
        errors["synthesis"] = "timeout"
        synthesis = await _degraded_synthesis(rt, evidence, hm_for_scoring, "timeout")
    except Exception:
        logger.exception("Synthesis failed")
        errors["synthesis"] = "failed"
        synthesis = await _degraded_synthesis(rt, evidence, hm_for_scoring, "failed")
    timings["synthesis"] = round(time.perf_counter() - t0, 3)

    top = flatten_verdict(synthesis)
    results: dict[str, Any] = {
        "filename": filename,
        "sha256": file_hash,
        **top,
        "fast": fast,
        "cached": False,
        "synthesis": synthesis,
        "authenticity": axis.get("authenticity"),
        "heatmap": _unpack_heatmap(hm_raw),
        "geolocation": axis.get("geolocation"),
        "context": axis.get("context"),
        "fact_check": axis.get("fact_check"),
        "credibility": axis.get("credibility"),
        "task_timings": timings,
        "taskTimings": timings,
        "task_errors": errors,
        "timestamp": datetime.datetime.now(datetime.UTC).isoformat(),
    }
    results = json_safe(results)
    if not errors:
        rt.cache.set(full_key, results)
    if persist:
        rt.spawn_background(save_analysis, file_hash, filename, "image", results)
    return results


__all__ = [
    "AxisTimeout",
    "Runtime",
    "ServerBusy",
    "analyze_context",
    "analyze_credibility",
    "analyze_geolocation",
    "analyze_image_authenticity",
    "analyze_video",
    "analyze_voice",
    "compute_file_hash",
    "fact_check_claim",
    "flatten_verdict",
    "generate_heatmap",
    "json_safe",
    "run_axis",
    "run_image_pipeline",
    "save_analysis",
    "save_report",
    "score_to_risk_level",
    "synthesize_results",
]
