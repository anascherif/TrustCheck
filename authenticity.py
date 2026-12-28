"""
Axis A: content authenticity (is this image AI-generated?).

Three detectors are combined:

  * a vision LLM given a forensic checklist (generalist, often over-confident)
  * a Hugging Face real-vs-AI classifier            (see latent_manifold_detector)
  * an autoencoder reconstruction-distance test     (see latent_manifold_detector)

Each one yields P(AI) or nothing. They are fused by weighted log-odds
averaging,

    P = sigmoid( sum_i w_i * logit(p_i) / sum_i w_i ),   over available i,

so a detector that is down or inconclusive simply drops out. The LLM's
probability is clipped to [1 - LLM_MAX_PROB, LLM_MAX_PROB] before fusion,
because a general-purpose model's self-reported confidence is not a
calibrated probability; a confident specialist classifier therefore wins
over an unsure LLM without any special-case branches.

Prompt-injection guard: the vision LLM reads any text drawn into the image,
so it is the one detector an attacker can talk to. It can raise the risk on
its own, but an authentic-leaning LLM vote only counts when at least one
non-LLM detector (HF classifier or VAE) is available and does not point to
AI; otherwise it is fused as neutral and the verdict is at most
"inconclusive" (``authentic_guard`` is then true).

Returned keys (all callers rely on these): verdict, confidence, details,
model_used, sha256, indicators, math_analysis, llm_risk_score,
math_risk_score, fused_risk_score. Added: ai_probability, signals,
authentic_guard.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import re
from typing import Any

from forensics_math import (
    Signal,
    env_float,
    finite_or_none,
    fuse_log_odds,
    prob_to_verdict,
    shrink_prob,
    verdict_to_prob,
)
from llm_router import encode_image_to_base64, route_vision

logger = logging.getLogger("trustcheck.authenticity")

VALID_VERDICTS = ("likely_authentic", "likely_ai_generated", "inconclusive")
LLM_SIGNAL = "vision_llm"


def _try_vae_analysis(image_bytes: bytes) -> dict[str, Any] | None:
    """Run the math detectors; None if torch/diffusers are not installed."""
    try:
        from latent_manifold_detector import analyze_math_combined
    except ImportError as exc:
        logger.warning("Math detector unavailable: %s", exc)
        return None
    try:
        return analyze_math_combined(image_bytes)
    except Exception as exc:
        logger.warning("Math detector failed: %s", exc)
        return None


def compute_file_hash(file_bytes: bytes) -> str:
    """SHA-256 of the uploaded file, used as the cache / integrity key."""
    return hashlib.sha256(file_bytes or b"").hexdigest()


FORENSIC_PROMPT = """You are a Lead Digital Forensics Investigator at a top OSINT agency.
Your objective is to identify AI generation (Diffusion models, GANs) or digital manipulation.

### FORENSIC CHECKLIST (Analyze carefully):
1. **Micro-Texture Analysis**: Look for "AI-smoothness" - regions with suspiciously uniform noise or lack of natural film grain.
2. **Frequency Artifacts**: Check for any checkerboard patterns or strange tiling (common in early GANs).
3. **Anatomical/Structural Coherence**:
   - Hands: finger count, joints, merged skin.
   - Eyes: mismatched pupil shapes, asymmetric reflections.
   - Ears: geometry inconsistencies.
   - Background: impossible connections (e.g., a chair leg that doesn't reach the floor).
4. **Lighting & Global Consistency**:
   - Does every shadow align with a coherent light source?
   - Is the Depth of Field (DoF) natural, or are there abrupt sharp-to-blur transitions that make no sense?
   - Reflections: Do they show the correct objects in the scene?
5. **Semantic Logic**: Are there "impossible" objects (e.g., a hand coming out of a wall)?

### RESPONSE PROTOCOL:
1. First, perform a brief internal thought process on each point.
2. Then, provide the final forensic verdict in JSON format.

Output MUST be EXACTLY this JSON:
{
  "verdict": "likely_authentic" | "likely_ai_generated" | "inconclusive",
  "confidence": 0.0 to 1.0,
  "details": "A technical explanation focusing on specific forensic anomalies found.",
  "indicators_found": ["list", "of", "specific", "technical", "indicators"]
}"""


def _weights() -> dict[str, float]:
    return {
        "llm": env_float("TRUSTCHECK_W_LLM", 0.30),
        "math": env_float("TRUSTCHECK_W_MATH", 0.70),
        "llm_max_prob": env_float("TRUSTCHECK_LLM_MAX_PROB", 0.90),
    }


# ---------------------------------------------------------------------------
# Vision LLM
# ---------------------------------------------------------------------------


def _prepare_llm_image(image_bytes: bytes) -> bytes:
    """
    The router labels every image as JPEG and vision endpoints reject huge
    payloads, so anything that is not a reasonably sized JPEG/PNG/WebP is
    re-encoded (max side 2048, JPEG q95). Vision models downscale to about
    1-1.5 megapixels internally, so nothing useful is lost.
    """
    try:
        from PIL import Image

        with Image.open(io.BytesIO(image_bytes)) as probe:
            fmt = probe.format
            w, h = probe.size
        if fmt in ("JPEG", "PNG", "WEBP") and max(w, h) <= 2048 and len(image_bytes) <= 4_000_000:
            return image_bytes
        from forensics_math import decode_image

        img = decode_image(image_bytes).rgb.copy()
        img.thumbnail((2048, 2048))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=95)
        return buf.getvalue()
    except Exception:
        return image_bytes


def _run_vision_llm(image_bytes: bytes, sha256: str) -> dict[str, Any] | None:
    try:
        raw = route_vision(FORENSIC_PROMPT, encode_image_to_base64(_prepare_llm_image(image_bytes)))
    except Exception as exc:
        logger.warning("Vision LLM call failed: %s", exc)
        return None
    if not raw or (isinstance(raw, str) and raw.lstrip().startswith("[ERROR]")):
        return None
    return _parse_vision_response(raw, sha256)


def analyze_image_authenticity(image_bytes: bytes) -> dict[str, Any]:
    """
    Run the vision LLM and the math detectors and fuse them.

    The math detectors (HF API + local VAE) run while the LLM request is in
    flight, so wall time is roughly max(LLM, math) rather than the sum.
    """
    sha256 = compute_file_hash(image_bytes)
    if not image_bytes:
        return _empty_result(sha256, "Empty file.")
    try:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="auth-llm") as pool:
            llm_future = pool.submit(_run_vision_llm, image_bytes, sha256)
            math_result = _try_vae_analysis(image_bytes)
            llm_result = llm_future.result()

        if llm_result is None:
            llm_result = {
                "verdict": "inconclusive",
                "confidence": 0.0,
                "details": "Vision LLM unavailable; result based on the math detectors only.",
                "model_used": "none",
                "sha256": sha256,
                "available": False,
            }
        return _fuse_results(llm_result, math_result, sha256)
    except Exception as exc:
        logger.exception("Authenticity pipeline crashed")
        return _empty_result(sha256, f"Forensic engine internal error: {exc}")


def analyze_image_math_only(image_bytes: bytes) -> dict[str, Any]:
    """
    Same contract as analyze_image_authenticity, but only the non-LLM
    detectors (HF classifier + VAE) run. Used per video frame, where a vision
    LLM call for every frame would be slow and costly.
    """
    sha256 = compute_file_hash(image_bytes)
    if not image_bytes:
        return _empty_result(sha256, "Empty file.")
    no_llm = {
        "verdict": "inconclusive",
        "confidence": 0.0,
        "details": "Vision LLM not used for this frame.",
        "model_used": "none",
        "sha256": sha256,
        "available": False,
    }
    try:
        return _fuse_results(no_llm, _try_vae_analysis(image_bytes), sha256)
    except Exception as exc:
        logger.exception("Math-only authenticity crashed")
        return _empty_result(sha256, f"Forensic engine internal error: {exc}")


def _empty_result(sha256: str, details: str) -> dict[str, Any]:
    return {
        "verdict": "inconclusive",
        "confidence": 0.0,
        "details": details,
        "model_used": "none",
        "sha256": sha256,
        "indicators": [],
        "math_analysis": {"status": "unavailable"},
        "llm_risk_score": None,
        "math_risk_score": None,
        "fused_risk_score": None,
        "ai_probability": None,
        "signals": [],
    }


def _verdict_to_risk(verdict: str | None, confidence: Any) -> float | None:
    """
    Verdict + confidence -> P(AI). Confidence is read as P(verdict correct);
    values below 0.5 carry no direction and count as 0.5. Inconclusive
    verdicts return None, i.e. no evidence (they used to return 0.5, which
    silently dragged every fusion towards the middle).
    """
    return verdict_to_prob(verdict, confidence)


def _fuse_results(
    llm: dict[str, Any],
    vae: dict[str, Any] | None,
    sha256: str,
) -> dict[str, Any]:
    """
    Weighted log-odds fusion of the LLM and the math detectors.

    The math block contributes its individual signals (HF classifier, VAE)
    with weights w_math * w_k / sum_k w_k, so the overall weight split is
    LLM 30% / math 70% when everything is available (configurable via
    TRUSTCHECK_W_LLM / TRUSTCHECK_W_MATH) and renormalises otherwise.
    """
    w = _weights()
    llm_available = llm.get("available", True) and llm.get("verdict") in VALID_VERDICTS
    llm_p = _verdict_to_risk(llm.get("verdict"), llm.get("confidence")) if llm_available else None
    if llm_p is not None:
        llm_p = shrink_prob(llm_p, w["llm_max_prob"])

    signals: list[Signal] = [Signal(LLM_SIGNAL, llm_p, w["llm"])]

    math_p = None
    if vae:
        raw_signals = vae.get("signals")
        if isinstance(raw_signals, list) and raw_signals:
            avail = [
                s
                for s in raw_signals
                if finite_or_none(s.get("probability")) is not None
                and (finite_or_none(s.get("weight")) or 0) > 0
            ]
            wsum = sum(float(s["weight"]) for s in avail)
            for s in avail:
                signals.append(
                    Signal(str(s.get("name")), float(s["probability"]), w["math"] * float(s["weight"]) / wsum)
                )
        else:
            # older/foreign math result: use its fused verdict only
            p = finite_or_none(vae.get("fused_ai_probability"))
            if p is None:
                p = _verdict_to_risk(
                    vae.get("fused_verdict") or vae.get("vae_verdict"),
                    vae.get("fused_confidence") or vae.get("vae_confidence"),
                )
            signals.append(Signal("math_detector", p, w["math"]))
        math_p = finite_or_none(vae.get("fused_ai_probability"))
        if math_p is None:
            math_p = finite_or_none(vae.get("fused_risk_score"))

    # Prompt-injection guard: the vision LLM sees any text rendered in the
    # image, so on its own it may raise the risk but never lower it. Unless a
    # non-LLM detector is available and does not point to AI, an
    # authentic-leaning LLM vote is fused as neutral (0.5) and the verdict
    # can be at most "inconclusive" towards authentic.
    independent_clear = any(
        s.available and s.name != LLM_SIGNAL and (s.probability or 0.0) < 0.5 for s in signals
    )
    authentic_guard = False
    if not independent_clear and llm_p is not None and llm_p < 0.5:
        signals[0] = Signal(LLM_SIGNAL, 0.5, signals[0].weight)
        authentic_guard = True

    fused, _ = fuse_log_odds(signals)
    final_verdict, final_confidence = prob_to_verdict(fused)
    if final_verdict == "likely_authentic" and not independent_clear:
        final_verdict, final_confidence = prob_to_verdict(0.5)
        authentic_guard = True

    used = [s for s in signals if s.available]
    if used:
        wsum = sum(s.weight for s in used)
        method_note = " + ".join(f"{s.name}({s.weight / wsum:.0%})" for s in used)
    else:
        method_note = "no detector available"

    llm_details = llm.get("details", "") or ""
    if vae:
        math_details = (
            f" | Math: HF={vae.get('hf_ai_score')} robust_PSNR={vae.get('robust_psnr_db')} dB"
            f" -> {vae.get('fused_verdict')}"
        )
    else:
        math_details = " | Math Detector: unavailable"
    if authentic_guard:
        math_details += (
            " | No independent (non-LLM) detector supports an authentic verdict, "
            "so the vision model alone cannot lower the risk."
        )

    return {
        "verdict": final_verdict,
        "confidence": final_confidence,
        "details": llm_details + math_details,
        "model_used": method_note,
        "sha256": sha256,
        "indicators": llm.get("indicators", []) or [],
        "math_analysis": vae if vae else {"status": "unavailable"},
        "llm_risk_score": round(llm_p, 3) if llm_p is not None else None,
        "math_risk_score": round(math_p, 3) if math_p is not None else None,
        "fused_risk_score": round(fused, 3) if fused is not None else None,
        "ai_probability": round(fused, 4) if fused is not None else None,
        "signals": [
            {
                "name": s.name,
                "probability": None if s.probability is None else round(float(s.probability), 4),
                "weight": round(s.weight, 4),
                "available": s.available,
            }
            for s in signals
        ],
        "authentic_guard": authentic_guard,
    }


# ---------------------------------------------------------------------------
# LLM response parsing
# ---------------------------------------------------------------------------


def _iter_json_objects(text: str):
    """Yield every top-level JSON object embedded in free text."""
    decoder = json.JSONDecoder()
    i = text.find("{")
    while i != -1:
        try:
            obj, end = decoder.raw_decode(text, i)
        except ValueError:
            i = text.find("{", i + 1)
            continue
        if isinstance(obj, dict):
            yield obj
        i = text.find("{", end)


def _normalise_verdict(value: Any) -> str:
    v = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    if v in VALID_VERDICTS:
        return v
    if any(neg in v for neg in ("not_ai", "no_ai", "not_generated", "not_fake", "non_ai")):
        return "likely_authentic"
    if "authentic" in v or "real" in v or "genuine" in v:
        return "likely_authentic"
    if "ai" in v.split("_") or "generated" in v or "fake" in v or "synthetic" in v:
        return "likely_ai_generated"
    return "inconclusive"


def _parse_confidence(value: Any) -> float:
    if isinstance(value, str):
        m = re.search(r"-?\d+(?:\.\d+)?", value)
        is_percent = "%" in value
        value = float(m.group()) if m else None
        if value is not None and is_percent:
            value /= 100.0
    c = finite_or_none(value)
    if c is None:
        return 0.5
    if 1.0 < c <= 100.0:
        c /= 100.0
    return max(0.0, min(1.0, c))


_NEGATED_AI = re.compile(
    r"\b(not|no|isn'?t|is not|without|neither|nor|never|unlikely to be)\b[^.]{0,40}"
    r"\b(ai[- ]generated|artificial|synthetic|generated)\b"
)
_AI_PHRASES = re.compile(
    r"\b(ai[- ]generated|artificially generated|synthetic image|generated\s+(?:by|with)\s+an?\s+(?:ai|model|diffusion))\b"
)
_AUTH_PHRASES = re.compile(r"\b(authentic|genuine|real photograph|real photo|not ai)\b")
_NEGATED_AUTH = re.compile(r"\b(not|isn'?t|is not|no longer)\b[^.]{0,20}\b(authentic|genuine|real)\b")


def _parse_vision_response(response: Any, sha256: str) -> dict[str, Any] | None:
    """Parse the vision LLM reply into a verdict dict."""
    text = response if isinstance(response, str) else str(response)
    text = re.sub(r"```(?:json)?", "", text)

    candidates = [o for o in _iter_json_objects(text) if "verdict" in o]
    if candidates:
        data = candidates[-1]  # the final answer comes after any reasoning
        indicators = data.get("indicators_found", data.get("indicators", []))
        if not isinstance(indicators, list):
            indicators = [str(indicators)]
        return {
            "verdict": _normalise_verdict(data.get("verdict")),
            "confidence": _parse_confidence(data.get("confidence")),
            "details": str(data.get("details") or "Analysis completed."),
            "model_used": "vision_llm",
            "sha256": sha256,
            "indicators": [str(i) for i in indicators][:20],
        }

    # Free text: only trust clear statements, and respect negation
    # ("this is not AI-generated" must not count as an AI verdict).
    low = text.lower()
    ai_hit = bool(_AI_PHRASES.search(low)) and not _NEGATED_AI.search(low)
    auth_hit = (bool(_AUTH_PHRASES.search(low)) and not _NEGATED_AUTH.search(low)) or bool(
        _NEGATED_AI.search(low)
    )
    if ai_hit and not auth_hit:
        verdict, conf = "likely_ai_generated", 0.6
    elif auth_hit and not ai_hit:
        verdict, conf = "likely_authentic", 0.6
    else:
        verdict, conf = "inconclusive", 0.5
    return {
        "verdict": verdict,
        "confidence": conf,
        "details": text[:500] if text else "Analysis returned no structured result.",
        "model_used": "vision_llm",
        "sha256": sha256,
        "indicators": [],
    }


def get_verdict_emoji(verdict: str) -> str:
    """Map verdict strings to display emojis."""
    return {
        "likely_authentic": "✅",
        "likely_ai_generated": "🤖",
        "inconclusive": "⚠️",
    }.get(verdict, "❓")


def get_verdict_color(verdict: str) -> str:
    """Map verdict strings to hex colors for UI theming."""
    return {
        "likely_authentic": "#00C853",
        "likely_ai_generated": "#FF1744",
        "inconclusive": "#FF9100",
    }.get(verdict, "#9E9E9E")
