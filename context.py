"""
Axis B.1: contextual consistency.

Asks a vision LLM whether what is visible in an image is consistent with a
user-supplied claim (caption, description, headline). The claim is treated as
untrusted data inside the prompt, and the model reply is validated field by
field before it reaches the API or the scoring engine.

Result keys:
  match_score            0.0 (total mismatch) .. 1.0 (fully consistent)
  verdict                "consistent" | "inconsistent" | "uncertain"
  analysis               short explanation
  visual_elements_found  list of key visual elements
  supporting_evidence    what supports the claim
  contradicting_evidence what contradicts the claim
"""

import re
from typing import Any

from llm_guard import (
    coerce_enum,
    coerce_float,
    coerce_str,
    coerce_str_list,
    extract_json_object,
    is_error_reply,
    with_policy,
    wrap_untrusted,
)
from llm_router import prepare_image_for_vision, route_vision

VERDICTS = ("consistent", "inconsistent", "uncertain")
MAX_CLAIM_CHARS = 2000

CONTEXT_SYSTEM_PROMPT = with_policy("""You are an expert OSINT investigator specialising in visual verification. Your task is to analyse an image and decide whether its visual content is CONSISTENT with a textual claim.

Examine:
1. Scene and setting: environment, signs, landmarks, vegetation.
2. People and actions: clothing, actions, expressions.
3. Objects and artifacts: vehicles, equipment, technology for the claimed time and place.
4. Temporal cues: lighting, shadows, weather, visible dates or timestamps.
5. Text and symbols: visible text, logos, flags, scripts and languages.
6. Anachronisms: anything out of place for the claimed context.

Respond with ONLY this JSON object (no markdown, no extra text):
{
    "match_score": <float 0.0-1.0>,
    "verdict": "consistent" | "inconsistent" | "uncertain",
    "visual_elements_found": ["key", "visual", "elements"],
    "supporting_evidence": "what in the image supports the claim",
    "contradicting_evidence": "what in the image contradicts the claim, or 'None found'",
    "analysis": "2-3 sentence overall assessment"
}""")


def _empty_result(analysis: str) -> dict[str, Any]:
    return {
        "match_score": 0.0,
        "verdict": "uncertain",
        "analysis": analysis,
        "visual_elements_found": [],
        "supporting_evidence": "N/A",
        "contradicting_evidence": "N/A",
    }


def analyze_context(image_bytes: bytes, claim_text: str) -> dict[str, Any]:
    """Compare image content against a user-provided claim using a vision LLM."""
    if not claim_text or not claim_text.strip():
        return _empty_result("No claim text provided for comparison.")

    image_b64, mime = prepare_image_for_vision(image_bytes)
    user_prompt = (
        "Claim to verify (untrusted user text):\n"
        f"{wrap_untrusted('CLAIM', claim_text, MAX_CLAIM_CHARS)}\n\n"
        "Examine the attached image and decide whether its visual content is consistent with the "
        "claim above. Respond with the required JSON object only."
    )
    raw_response = route_vision(
        prompt=user_prompt,
        image_b64=image_b64,
        system_prompt=CONTEXT_SYSTEM_PROMPT,
        temperature=0.2,
        mime_type=mime,
    )
    return _parse_context_response(raw_response)


def _parse_context_response(raw_response: Any) -> dict[str, Any]:
    """Validate the vision model's reply; fall back to keyword heuristics."""
    default = {
        "match_score": 0.5,
        "verdict": "uncertain",
        "analysis": "",
        "visual_elements_found": [],
        "supporting_evidence": "Unable to parse",
        "contradicting_evidence": "Unable to parse",
    }
    if is_error_reply(raw_response):
        default["analysis"] = (
            "Vision analysis unavailable." if not isinstance(raw_response, str) else raw_response[:300]
        )
        default["llm_available"] = False
        return default

    parsed = extract_json_object(raw_response)
    if parsed is not None:
        return {
            "match_score": coerce_float(parsed.get("match_score"), 0.5),
            "verdict": coerce_enum(parsed.get("verdict"), VERDICTS, "uncertain"),
            "analysis": coerce_str(parsed.get("analysis"), 1500),
            "visual_elements_found": coerce_str_list(parsed.get("visual_elements_found"), 15, 120),
            "supporting_evidence": coerce_str(parsed.get("supporting_evidence"), 1000),
            "contradicting_evidence": coerce_str(parsed.get("contradicting_evidence"), 1000, "None found"),
        }

    # Free-text reply: keep a short excerpt and infer a verdict from keywords.
    default["analysis"] = coerce_str(raw_response, 500)
    score_match = re.search(r"(\d+(?:\.\d+)?)\s*/\s*10\b", raw_response)
    if score_match:
        default["match_score"] = coerce_float(float(score_match.group(1)) / 10.0, 0.5)
    lower = raw_response.lower()
    if any(word in lower for word in ("inconsistent", "contradict", "mismatch")):
        default["verdict"] = "inconsistent"
    elif any(word in lower for word in ("consistent", "matches", "supports")):
        default["verdict"] = "consistent"
    return default


def get_context_verdict_display(verdict: str) -> tuple:
    """Return (emoji, color, label) for a context verdict."""
    mapping = {
        "consistent": ("✅", "#00C853", "Consistent"),
        "inconsistent": ("❌", "#FF1744", "Inconsistent"),
        "uncertain": ("⚠️", "#FF9100", "Uncertain"),
    }
    return mapping.get(verdict, ("❓", "#9E9E9E", "Unknown"))
