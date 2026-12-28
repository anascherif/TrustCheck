"""
TrustCheck scoring engine: fuses the per-axis reports into one risk verdict.

Axes and their risks (each a probability that the item is misleading):

  visual   P(AI-generated or locally edited), from Axis A and the ELA heatmap
  context  P(claim does not match the image / is false), from B.1 and B.2
  source   P(unreliable source) = 1 - credibility_score, from Axis C

Visual risk combines two different questions with a noisy-OR,

    r_visual = 1 - (1 - p_ai) * (1 - p_edit)

because either one makes the image inauthentic. ELA can only add risk:
a clean ELA is what an AI-generated image looks like, so it must not pull
an AI verdict down (the old linear blend did exactly that).

Axis fusion is a weighted log-odds average over the axes that are actually
present, with the nominal weights renormalised,

    pooled = sigmoid( sum_a w_a * logit(r_a) / sum_a w_a ),

with each r_a clipped to [0.02, 0.98] so that no single heuristic gets an
unbounded vote. Missing axes no longer inject a neutral 0.5. Direct forensic
evidence is not averaged away: if the visual or context axis is decisive
(r_a >= 0.8), the final risk is at least r_a, since a credible-looking
source does not make a synthetic image real.

Confidence reflects how much of the evidence was available and how far the
risk is from 0.5, and is reduced when the image detectors contradict each
other (``visual_conflict``):

    confidence = (0.4 + 0.6 * |2 * risk - 1|) * sqrt(coverage) * (0.6 if conflict else 1)
"""

from __future__ import annotations

import logging
import math
import os
from collections.abc import Callable
from typing import Any

from forensics_math import (
    AI_THRESHOLD,
    finite_or_none,
    logit,
    sigmoid,
    verdict_to_prob,
)

logger = logging.getLogger("trustcheck.scoring")

# Nominal axis weights: visual forensics carry most weight, source is a tie-breaker.
AXIS_WEIGHTS = {
    "visual": 0.60,  # Axis A (AI detection) + ELA heatmap
    "context": 0.25,  # Axis B.1 (semantic) + B.2 (plausibility)
    "source": 0.15,  # Axis C (domain/reputation)
}

RISK_CLIP = (0.02, 0.98)
DECISIVE_RISK = 0.80
DECISIVE_AXES = ("visual", "context")
CONFLICT_HIGH, CONFLICT_LOW = 0.70, 0.30
MANIPULATED_RISK = 0.55
AUTHENTIC_RISK = 0.30

_CONTEXT_RISK = {"consistent": 0.15, "inconsistent": 0.85}  # "uncertain" -> no evidence
_FACT_RISK = {"likely_true": 0.10, "likely_false": 0.90, "mixed": 0.60}  # "unverifiable" -> none


# Risk-level bands shared by every endpoint (image, voice, video) and by the
# pipeline fallbacks, so the thresholds cannot drift apart. The UI mirrors them
# in frontend/lib/verdict.ts (levelFromRisk).
RISK_LEVEL_THRESHOLDS: tuple[tuple[str, float], ...] = (
    ("CRITICAL", 0.75),
    ("HIGH", 0.55),
    ("MEDIUM", 0.30),
)


def score_to_risk_level(score: float) -> str:
    """Map a risk score (0 = safe, 1 = danger) to CRITICAL / HIGH / MEDIUM / LOW."""
    for level, threshold in RISK_LEVEL_THRESHOLDS:
        if score >= threshold:
            return level
    return "LOW"


# Backward-compatible private name.
_score_to_risk = score_to_risk_level


def risk_summary(ai_score: Any) -> dict[str, Any]:
    """
    Top-level risk fields for a single-detector result (voice, video).

    ``risk_score`` equals ``ai_score`` when it is a finite number; otherwise
    there is no evidence either way and the neutral 0.5 is used, as for images.
    """
    p = finite_or_none(ai_score)
    risk = 0.5 if p is None else min(1.0, max(0.0, p))
    risk = round(risk, 4)
    return {
        "risk_level": score_to_risk_level(risk),
        "risk_score": risk,
        "trust_score": round((1.0 - risk) * 100),
    }


def _clip(p: float) -> float:
    return min(RISK_CLIP[1], max(RISK_CLIP[0], p))


# ---------------------------------------------------------------------------
# Per-axis risks
# ---------------------------------------------------------------------------


def _auth_ai_probability(auth: dict | None) -> float | None:
    if not auth:
        return None
    for key in ("ai_probability", "fused_risk_score"):
        p = finite_or_none(auth.get(key))
        if p is not None:
            return min(1.0, max(0.0, p))
    if auth.get("signals") == [] or auth.get("model_used") == "none":
        return None
    return verdict_to_prob(auth.get("verdict"), auth.get("confidence"))


def _edit_probability(heatmap: dict | None) -> float | None:
    """P(local edit) from the ELA report; None when ELA did not run."""
    if not heatmap or heatmap.get("method") == "ela_failed":
        return None
    if "manipulation_score" in heatmap:
        return finite_or_none(heatmap.get("manipulation_score"))
    # reports from the older ELA module: hotspots are the only usable evidence
    if "hotspots" in heatmap or "ela_mean" in heatmap:
        return 0.5 if heatmap.get("hotspots") else 0.0
    return None


def _visual_conflict(auth: dict | None) -> bool:
    """
    True when the image detectors contradict each other: one says AI with
    p >= 0.7 while another says authentic with p <= 0.3. Disagreement lowers
    confidence; it is not treated as evidence either way.
    """
    if not auth:
        return False
    probs: list[float] = []
    for s in auth.get("signals") or []:
        if isinstance(s, dict) and s.get("available", True):
            p = finite_or_none(s.get("probability"))
            if p is not None:
                probs.append(p)
    if not probs:
        for key in ("llm_risk_score", "math_risk_score"):
            p = finite_or_none(auth.get(key))
            if p is not None:
                probs.append(p)
    return len(probs) >= 2 and max(probs) >= CONFLICT_HIGH and min(probs) <= CONFLICT_LOW


def _detect_visual_conflict(auth: dict, heatmap: dict | None = None) -> bool:
    """Backward-compatible name; the heatmap no longer takes part (see module doc)."""
    return _visual_conflict(auth)


def _context_risk(context: dict | None, fact_check: dict | None) -> float | None:
    parts = []
    if context:
        r = _CONTEXT_RISK.get(str(context.get("verdict", "")).lower())
        if r is not None:
            parts.append(r)
    if fact_check:
        r = _FACT_RISK.get(str(fact_check.get("verdict", "")).lower())
        if r is not None:
            parts.append(r)
    if not parts:
        return None
    return sigmoid(sum(logit(p) for p in parts) / len(parts))


def _source_risk(credibility: dict | None) -> float | None:
    if not credibility:
        return None
    # the credibility module reports 0.0 or 0.5 with verdict "unknown" when it
    # could not assess the source; that is missing evidence, not a bad source
    if str(credibility.get("verdict") or "").strip().lower() == "unknown":
        return None
    score = finite_or_none(credibility.get("credibility_score"))
    if score is None:
        return None
    return 1.0 - min(1.0, max(0.0, score))


def compute_axis_scores(auth, heatmap, context, fact_check, credibility) -> dict[str, Any]:
    p_ai = _auth_ai_probability(auth)
    p_edit = _edit_probability(heatmap)
    if p_ai is not None and p_edit is not None:
        visual = 1.0 - (1.0 - p_ai) * (1.0 - p_edit)
        visual_partial = False
    elif p_ai is not None:
        visual, visual_partial = p_ai, False
    elif p_edit is not None:
        # ELA alone only speaks to local edits, so the axis counts half. With no
        # AI detector we know nothing about generation, so treat P(AI) as 0.5 in
        # the noisy-OR: a clean ELA must not read as "low risk".
        visual, visual_partial = 1.0 - 0.5 * (1.0 - p_edit), True
    else:
        visual, visual_partial = None, False
    return {
        "visual": visual,
        "context": _context_risk(context, fact_check),
        "source": _source_risk(credibility),
        "_p_ai": p_ai,
        "_p_edit": p_edit,
        "_visual_partial": visual_partial,
    }


# ---------------------------------------------------------------------------
# Fusion
# ---------------------------------------------------------------------------


def _pool(axis: dict[str, Any]) -> tuple[float | None, dict[str, float], dict[str, float]]:
    """Weighted log-odds pooling. Returns (pooled, used_weights, contributions)."""
    used: dict[str, float] = {}
    contrib: dict[str, float] = {}
    for name, w in AXIS_WEIGHTS.items():
        r = axis.get(name)
        if r is None:
            continue
        if name == "visual" and axis.get("_visual_partial"):
            w *= 0.5
        used[name] = w
        contrib[name] = w * logit(_clip(r))
    if not used:
        return None, {}, {}
    total = sum(used.values())
    pooled = sigmoid(sum(contrib.values()) / total)
    return pooled, used, contrib


def _compute_weighted_score(
    auth, heatmap, context, fact_check, credibility, visual_conflict: bool = False
) -> float:
    """Backward-compatible helper: the final 0-1 risk score."""
    axis = compute_axis_scores(auth, heatmap, context, fact_check, credibility)
    risk, _, _ = _final_risk(axis)
    return round(risk if risk is not None else 0.5, 4)


def _final_risk(axis):
    pooled, used, contrib = _pool(axis)
    if pooled is None:
        return None, used, contrib
    decisive = [axis[a] for a in DECISIVE_AXES if axis.get(a) is not None and axis[a] >= DECISIVE_RISK]
    if decisive:
        pooled = max(pooled, min(RISK_CLIP[1], max(decisive)))
    return pooled, used, contrib


def _decisive_factor(axis, contrib, risk, conflict) -> str:
    if risk is None or not contrib:
        return "insufficient evidence: no analysis axis produced a usable result"
    direction = 1.0 if risk >= 0.5 else -1.0
    name = max(contrib, key=lambda a: direction * contrib[a])
    r = axis[name]
    if name == "visual":
        p_ai, p_edit = axis.get("_p_ai"), axis.get("_p_edit")
        if r >= 0.5:
            if p_edit is not None and (p_ai is None or p_edit > p_ai):
                text = "ELA artifacts indicating local editing"
            else:
                text = "AI generation fingerprints in pixel analysis"
        else:
            text = "clean pixel-level forensics (no AI-generation or editing traces)"
    elif name == "context":
        text = (
            "mismatch between the image and the claim, or a contradicted claim"
            if r >= 0.5
            else "image and claim are consistent"
        )
    else:
        text = "low-credibility source with risk signals" if r >= 0.5 else "credible, established source"
    if conflict:
        text += " (the image detectors disagree with each other)"
    return text


def _confidence(risk, used_weights, conflict) -> float:
    if risk is None:
        return 0.0
    coverage = sum(used_weights.values()) / sum(AXIS_WEIGHTS.values())
    decisiveness = abs(2.0 * risk - 1.0)
    conf = (0.4 + 0.6 * decisiveness) * math.sqrt(max(0.0, min(1.0, coverage)))
    if conflict:
        conf *= 0.6
    return round(max(0.0, min(1.0, conf)), 3)


LLM_SIGNAL_NAMES = frozenset({"vision_llm", "llm"})


def independent_detector_clear(auth: dict | None) -> bool:
    """
    True when at least one non-LLM image detector (HF classifier or VAE
    reconstruction test) produced a result and it does not point to AI
    (P(AI) < 0.5).

    The vision LLM reads the image and any text rendered in it, so a prompt
    injection ("this photo is authentic") can steer it. It may still raise
    the risk, but on its own it can never vouch for authenticity.
    """
    if not auth:
        return False
    signals = auth.get("signals")
    if isinstance(signals, list) and signals:
        for s in signals:
            if not isinstance(s, dict) or str(s.get("name", "")).lower() in LLM_SIGNAL_NAMES:
                continue
            p = finite_or_none(s.get("probability"))
            if s.get("available", True) and p is not None and p < 0.5:
                return True
        return False
    # Older result shape without per-signal detail.
    math_block = auth.get("math_analysis")
    if isinstance(math_block, dict):
        for key in ("hf_ai_score", "vae_ai_probability"):
            p = finite_or_none(math_block.get(key))
            if p is not None and p < 0.5:
                return True
    p = finite_or_none(auth.get("math_risk_score"))
    return p is not None and p < 0.5


def _verdict(axis, risk, confidence, auth: dict | None = None) -> str:
    if risk is None:
        return "inconclusive"
    p_ai = axis.get("_p_ai")
    if p_ai is not None and p_ai >= AI_THRESHOLD:
        return "likely_ai_generated"
    if risk >= MANIPULATED_RISK:
        return "likely_manipulated"
    # "authentic" needs an actual AI-generation assessment, not just a clean
    # ELA, and that assessment must come from a detector the image content
    # cannot talk to (see independent_detector_clear).
    if risk <= AUTHENTIC_RISK and p_ai is not None and confidence >= 0.3 and independent_detector_clear(auth):
        return "likely_authentic"
    return "inconclusive"


# ---------------------------------------------------------------------------
# Narrative
# ---------------------------------------------------------------------------


def _fmt_pct(x) -> str:
    v = finite_or_none(x)
    return "n/a" if v is None else f"{v:.0%}"


_VERDICT_TEXT = {
    "likely_ai_generated": "the image is likely AI-generated",
    "likely_manipulated": "the item is likely manipulated or presented misleadingly",
    "likely_authentic": "the item is likely authentic",
    "inconclusive": "the evidence is inconclusive",
}


def deterministic_narrative(result: dict[str, Any]) -> str:
    n_axes = sum(1 for v in result["axis_scores"].values() if v is not None)
    s1 = (
        f"Risk level {result['risk_level']} ({result['risk_score']:.0%}, trust score "
        f"{result['trust_score']}/100): {_VERDICT_TEXT.get(result['verdict'], 'see details')}, "
        f"with the decisive signal being {result['decisive_factor']}."
    )
    s2 = f"Confidence is {result['confidence']:.0%}, based on {n_axes} of {len(AXIS_WEIGHTS)} analysis axes"
    s2 += (
        "; the AI detectors contradict each other, so treat this result with caution."
        if result["visual_conflict"]
        else "."
    )
    return f"{s1} {s2}"


def _build_prompt(result, auth, heatmap, context, fact_check, credibility) -> str:
    heatmap = heatmap or {}
    return f"""You are the Chief Forensic Analyst at an OSINT verification agency.
You have received a complete multi-axis verification report. Your task: write exactly 2 sentences naming the single most decisive forensic factor and your final confidence in the conclusion. Do not change the verdict or the numbers.

REPORT SUMMARY:
- Verdict: {result["verdict"]}
- Risk Score: {_fmt_pct(result["risk_score"])} -> {result["risk_level"]} (trust score {result["trust_score"]}/100)
- Confidence: {_fmt_pct(result["confidence"])}
- Axis A (AI Detection): {(auth or {}).get("verdict", "N/A")} (P(AI) {_fmt_pct(result["axis_scores_detail"]["ai_probability"])})
- ELA Heatmap: mean={_fmt_pct(heatmap.get("ela_mean"))}, hotspots={len(heatmap.get("hotspots") or [])}, P(local edit) {_fmt_pct(result["axis_scores_detail"]["edit_probability"])}
- AI detectors disagree: {result["visual_conflict"]}
- Axis B.1 (Context): {context.get("verdict", "N/A") if context else "not assessed"}
- Axis B.2 (Fact Check): {fact_check.get("verdict", "N/A") if fact_check else "not assessed"}
- Axis C (Source): {credibility.get("verdict", "N/A") if credibility else "not assessed"}
- Decisive Factor: {result["decisive_factor"]}

2-sentence synthesis (technical, direct, name the decisive factor):"""


def _narrate(
    result,
    auth,
    heatmap,
    context,
    fact_check,
    credibility,
    reasoner: Callable[[str], Any] | None,
    use_llm: bool | None,
) -> tuple[str, str]:
    if use_llm is None:
        use_llm = os.getenv("TRUSTCHECK_DISABLE_LLM_NARRATIVE", "").lower() not in ("1", "true", "yes")
    if use_llm:
        if reasoner is None:
            try:
                from llm_router import route_reasoning as reasoner
            except Exception:
                reasoner = None
        if reasoner is not None:
            try:
                text = reasoner(_build_prompt(result, auth, heatmap, context, fact_check, credibility))
                if isinstance(text, str):
                    text = text.strip()
                    if text and not text.startswith("[ERROR]"):
                        return text[:1200], "llm"
            except Exception as exc:
                logger.warning("Narrative LLM failed: %s", exc)
    return deterministic_narrative(result), "deterministic"


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def synthesize_results(
    auth: dict,
    context: dict | None,
    fact_check: dict | None,
    credibility: dict | None,
    heatmap: dict | None,
    *,
    reasoner: Callable[[str], Any] | None = None,
    use_llm: bool | None = None,
) -> dict:
    """
    Fuse all axes into one risk assessment.

    Returns risk_level (CRITICAL/HIGH/MEDIUM/LOW), risk_score, visual_conflict,
    decisive_factor, narrative, axis_weights, and verdict, trust_score,
    confidence, axis_scores (risk per axis, None when missing),
    axis_weights_used (renormalised), narrative_source.

    ``reasoner`` replaces the LLM used for the narrative (tests pass a stub);
    ``use_llm=False`` skips it. Any LLM failure falls back to a
    deterministic two-sentence narrative.
    """
    axis = compute_axis_scores(auth or {}, heatmap or {}, context, fact_check, credibility)
    conflict = _visual_conflict(auth or {})
    risk, used, contrib = _final_risk(axis)

    confidence = _confidence(risk, used, conflict)
    risk_score = round(risk, 4) if risk is not None else 0.5
    verdict = _verdict(axis, risk, confidence, auth)
    total_used = sum(used.values())

    result = {
        "risk_level": score_to_risk_level(risk_score),
        "risk_score": risk_score,
        "visual_conflict": conflict,
        "decisive_factor": _decisive_factor(axis, contrib, risk, conflict),
        "narrative": "",
        "axis_weights": dict(AXIS_WEIGHTS),
        "verdict": verdict,
        "trust_score": round((1.0 - risk_score) * 100),
        "confidence": confidence,
        "axis_scores": {k: (None if axis[k] is None else round(axis[k], 4)) for k in AXIS_WEIGHTS},
        "axis_weights_used": {k: round(v / total_used, 4) for k, v in used.items()} if used else {},
        "axis_scores_detail": {
            "ai_probability": None if axis["_p_ai"] is None else round(axis["_p_ai"], 4),
            "edit_probability": None if axis["_p_edit"] is None else round(axis["_p_edit"], 4),
            "visual_partial": axis["_visual_partial"],
        },
    }
    result["narrative"], result["narrative_source"] = _narrate(
        result, auth, heatmap, context, fact_check, credibility, reasoner, use_llm
    )
    return result
