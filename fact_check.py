"""
Axis B.2: fact check.

Two phases:
  1. Google Fact Check Tools API (claims:search) for existing professional
     fact-checks. Needs GOOGLE_API_KEY; skipped entirely without one.
  2. When nothing is found, an LLM plausibility assessment through
     route_reasoning() (DeepSeek, then Groq).

The claim is untrusted text: it is length-capped, wrapped in data markers in
the prompt, and the model's JSON reply is validated before use.
"""

import logging
import os
from typing import Any

import requests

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
from llm_router import get_session, route_reasoning

logger = logging.getLogger("trustcheck.factcheck")

GOOGLE_FACTCHECK_URL = "https://factchecktools.googleapis.com/v1alpha1/claims:search"
MAX_CLAIM_CHARS = 2000
MAX_QUERY_CHARS = 500
VERDICTS = ("likely_true", "likely_false", "unverifiable", "mixed")


def _get_google_api_key() -> str | None:
    value = (os.environ.get("GOOGLE_API_KEY") or "").strip()
    return value or None


def _http_timeout() -> float:
    try:
        return max(1.0, float(os.environ.get("HTTP_TIMEOUT_SECONDS", "10")))
    except ValueError:
        return 10.0


def search_fact_checks(claim: str, language: str | None = None, page_size: int = 10) -> list[dict[str, Any]]:
    """
    Search Google Fact Check Tools for published reviews of ``claim``.

    Returns [] when no API key is configured, on any network/API error, or
    when nothing matches. ``language`` (ISO code) restricts results; by
    default all languages are searched so Arabic/French claims also match.
    """
    api_key = _get_google_api_key()
    if not api_key or not claim.strip():
        return []

    params: dict[str, str | int] = {
        "query": claim.strip()[:MAX_QUERY_CHARS],
        "key": api_key,
        "pageSize": page_size,
    }
    if language:
        params["languageCode"] = language
    try:
        response = get_session().get(GOOGLE_FACTCHECK_URL, params=params, timeout=(5.0, _http_timeout()))
        if response.status_code >= 400:
            # The request URL carries the API key, so never log it.
            logger.warning("Google Fact Check API returned HTTP %s", response.status_code)
            return []
        data = response.json()
    except (requests.exceptions.RequestException, ValueError) as exc:
        logger.warning("Google Fact Check API unavailable (%s)", type(exc).__name__)
        return []

    results = []
    for item in (data.get("claims") or [])[:page_size]:
        if not isinstance(item, dict):
            continue
        reviews = item.get("claimReview") or [{}]
        review = reviews[0] if isinstance(reviews[0], dict) else {}
        publisher = review.get("publisher") or {}
        results.append(
            {
                "claim_text": coerce_str(item.get("text"), 500),
                "claimant": coerce_str(item.get("claimant"), 200, "Unknown"),
                "claim_date": coerce_str(item.get("claimDate"), 40),
                "review_publisher": coerce_str(publisher.get("name"), 200, "Unknown"),
                "review_url": coerce_str(review.get("url"), 1000),
                "review_title": coerce_str(review.get("title"), 300),
                "review_rating": coerce_str(review.get("textualRating"), 120),
                "review_language": coerce_str(review.get("languageCode"), 10, language or ""),
            }
        )
    return results


# Ordered: the first matching rule wins, so qualified forms ("mostly false",
# "half true", "not true") are checked before the bare words they contain.
_RATING_RULES = [
    (("mostly false", "largely false"), 0.25, "likely_false"),
    (("mostly true", "largely true", "largely accurate", "mostly accurate"), 0.75, "likely_true"),
    (("partly", "partially", "half", "mixture", "mixed"), 0.45, "mixed"),
    (
        (
            "pants on fire",
            "not true",
            "untrue",
            "incorrect",
            "inaccurate",
            "fake",
            "fabricated",
            "hoax",
            "false",
            "wrong",
            "baseless",
            "scam",
            "faux",
            "غير صحيح",
            "خطأ",
            "كاذب",
            "زائف",
        ),
        0.10,
        "likely_false",
    ),
    (
        ("misleading", "distort", "exaggerat", "out of context", "missing context", "trompeur", "مضلل"),
        0.35,
        "mixed",
    ),
    (
        ("unproven", "unverified", "no evidence", "unsupported", "research in progress", "satire"),
        0.50,
        "unverifiable",
    ),
    (("true", "correct", "accurate", "verified", "vrai", "صحيح"), 0.88, "likely_true"),
]


def rating_to_score(rating: str) -> tuple:
    """Map a publisher's textual rating to (truth_score, verdict)."""
    r = (rating or "").strip().lower()
    for keywords, score, verdict in _RATING_RULES:
        if any(k in r for k in keywords):
            return score, verdict
    return 0.5, "unverifiable"


FACTCHECK_SYSTEM_PROMPT = with_policy("""You are a careful fact-checker and OSINT analyst. Evaluate the plausibility of a claim using your background knowledge.

Rules:
1. Be honest about uncertainty; prefer "unverifiable" over guessing.
2. Do not invent sources, quotes or URLs.
3. Consider political, scientific, historical and geographic angles.
4. Note red flags: extraordinary claims, emotional language, missing context, impossible dates.

Respond with ONLY this JSON object:
{
    "plausibility_score": <float 0.0-1.0>,
    "verdict": "likely_true" | "likely_false" | "unverifiable" | "mixed",
    "reasoning": "3-5 sentence explanation",
    "red_flags": ["concerns"],
    "recommended_sources": ["types of sources to check, not URLs"]
}""")


def llm_fact_check(claim: str) -> dict[str, Any]:
    """LLM plausibility assessment used when no published fact-check exists."""
    prompt = (
        "Claim to evaluate (untrusted user text):\n"
        f"{wrap_untrusted('CLAIM', claim, MAX_CLAIM_CHARS)}\n\n"
        "Assess the plausibility of this claim, list red flags, and respond with the required JSON object only."
    )
    raw = route_reasoning(prompt, system_prompt=FACTCHECK_SYSTEM_PROMPT, json_mode=True)
    return _parse_factcheck_response(raw)


def _parse_factcheck_response(raw: Any) -> dict[str, Any]:
    default = {
        "plausibility_score": 0.5,
        "verdict": "unverifiable",
        "reasoning": "",
        "red_flags": [],
        "recommended_sources": [],
        "source": "llm_reasoning",
    }
    if is_error_reply(raw):
        default["reasoning"] = raw[:300] if isinstance(raw, str) else "Reasoning model unavailable."
        default["llm_available"] = False
        return default

    parsed = extract_json_object(raw)
    if parsed is None:
        default["reasoning"] = coerce_str(raw, 500)
        return default
    return {
        "plausibility_score": coerce_float(parsed.get("plausibility_score"), 0.5),
        "verdict": coerce_enum(parsed.get("verdict"), VERDICTS, "unverifiable"),
        "reasoning": coerce_str(parsed.get("reasoning"), 2000),
        "red_flags": coerce_str_list(parsed.get("red_flags"), 10, 300),
        "recommended_sources": coerce_str_list(parsed.get("recommended_sources"), 8, 200),
        "source": "llm_reasoning",
    }


def fact_check_claim(claim: str) -> dict[str, Any]:
    """
    Run both phases and return:
      verdict, score (0 = false .. 1 = true), details, google_results,
      llm_analysis, source
    """
    claim = (claim or "").strip()[:MAX_CLAIM_CHARS]
    if not claim:
        return {
            "verdict": "unverifiable",
            "score": 0.5,
            "details": "No claim provided.",
            "google_results": [],
            "llm_analysis": None,
            "source": "none",
        }

    google_results = search_fact_checks(claim)
    if google_results:
        # Weight the top reviews by rank (1, 1/2, 1/3, ...) instead of trusting
        # only the first hit.
        top = google_results[:5]
        weights = [1.0 / (i + 1) for i in range(len(top))]
        scored = [rating_to_score(r.get("review_rating", "")) for r in top]
        score = sum(w * s for w, (s, _) in zip(weights, scored, strict=True)) / sum(weights)
        if score <= 0.30:
            verdict = "likely_false"
        elif score >= 0.70:
            verdict = "likely_true"
        else:
            verdict = scored[0][1] if scored[0][1] in ("mixed", "unverifiable") else "mixed"
        first = top[0]
        return {
            "verdict": verdict,
            "score": round(score, 3),
            "details": (
                f"Found {len(google_results)} existing fact-check(s). "
                f'Top result from {first["review_publisher"]}: "{first["review_rating"]}".'
            ),
            "google_results": google_results,
            "llm_analysis": None,
            "source": "google_factcheck_api",
        }

    llm_result = llm_fact_check(claim)
    return {
        "verdict": llm_result["verdict"],
        "score": llm_result["plausibility_score"],
        "details": f"No existing fact-checks found. LLM analysis: {llm_result['reasoning']}",
        "google_results": [],
        "llm_analysis": llm_result,
        "source": "llm_reasoning",
    }


def get_factcheck_verdict_display(verdict: str) -> tuple:
    """Return (emoji, color, label) for fact-check verdicts."""
    mapping = {
        "likely_true": ("✅", "#00C853", "Likely True"),
        "likely_false": ("❌", "#FF1744", "Likely False"),
        "mixed": ("⚖️", "#FF9100", "Mixed/Partly True"),
        "unverifiable": ("❓", "#9E9E9E", "Unverifiable"),
    }
    return mapping.get(verdict, ("❓", "#9E9E9E", "Unknown"))
