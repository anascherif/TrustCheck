"""
Axis C: source credibility and domain forensics.

Two layers:
  1. Local, deterministic signals (no network): domain classification by
     exact registrable-domain match, suspicious TLDs, look-alike domains
     (edit distance), anonymous handles, and manipulation patterns in the
     claim text.
  2. An LLM reputational assessment of the source, blended with layer 1.

Optionally (SOURCE_FETCH_ENABLED=true) the source page is fetched through the
SSRF-guarded ``security.safe_fetch`` and its title/description are given to
the model as untrusted context. The source URL is always validated, and an
unsafe URL is never fetched.
"""

import html
import logging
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
from llm_router import route_text
from security import UnsafeURLError, safe_fetch, validate_public_url

logger = logging.getLogger("trustcheck.credibility")

MAX_NAME_CHARS = 200
MAX_CLAIM_CHARS = 2000

SUSPICIOUS_TLDS = {
    "tk",
    "ml",
    "ga",
    "cf",
    "gq",
    "xyz",
    "top",
    "click",
    "loan",
    "download",
    "win",
    "bid",
    "stream",
    "trade",
    "rest",
    "buzz",
    "cam",
    "icu",
    "monster",
    "zip",
    "mov",
}

CREDIBLE_DOMAINS = {
    "reuters.com",
    "apnews.com",
    "bbc.com",
    "bbc.co.uk",
    "nytimes.com",
    "theguardian.com",
    "lemonde.fr",
    "aljazeera.com",
    "aljazeera.net",
    "dw.com",
    "npr.org",
    "washingtonpost.com",
    "bloomberg.com",
    "ft.com",
    "afp.com",
    "france24.com",
    "economist.com",
    "wsj.com",
}

STOCK_DOMAINS = {
    "pexels.com",
    "unsplash.com",
    "shutterstock.com",
    "gettyimages.com",
    "istockphoto.com",
    "flickr.com",
    "pixabay.com",
    "alamy.com",
    "adobestock.com",
}

SOCIAL_DOMAINS = {
    "twitter.com": 0.35,
    "x.com": 0.35,
    "facebook.com": 0.30,
    "instagram.com": 0.30,
    "tiktok.com": 0.30,
    "youtube.com": 0.40,
    "reddit.com": 0.35,
    "threads.net": 0.35,
}
MESSAGING_DOMAINS = {"t.me": 0.20, "telegram.me": 0.20, "telegram.org": 0.20, "whatsapp.com": 0.20}

_SECOND_LEVEL_SUFFIXES = {
    "co.uk",
    "com.au",
    "co.jp",
    "com.br",
    "co.in",
    "com.tn",
    "org.uk",
    "gov.uk",
    "ac.uk",
}

EMOTIONAL_PATTERNS = re.compile(
    r"\b(BREAKING|SHOCKING|MUST.?READ|YOU WON'?T BELIEVE|URGENT|"
    r"SHARE NOW|WAKE UP|EXPOSED|BOMBSHELL|EXCLUSIVE|UNBELIEVABLE|"
    r"BANNED|CENSORED|THEY DON'?T WANT YOU TO KNOW)\b",
    re.IGNORECASE,
)

VERDICTS = ("highly_credible", "credible", "questionable", "low_credibility", "unknown")
BIAS_DIRECTIONS = ("none", "left", "right", "commercial", "state", "unknown")
BIAS_SEVERITIES = ("none", "mild", "moderate", "severe")
LANGUAGE_QUALITIES = ("professional", "casual", "sensational", "manipulative", "unknown")


# ─────────────────────────────────────────────────────────────
# Local signal extraction
# ─────────────────────────────────────────────────────────────


def registrable_domain(host: str) -> str:
    """Best-effort eTLD+1 (handles common two-label public suffixes)."""
    labels = [label for label in host.lower().strip(".").split(".") if label]
    if len(labels) <= 2:
        return ".".join(labels)
    if ".".join(labels[-2:]) in _SECOND_LEVEL_SUFFIXES:
        return ".".join(labels[-3:])
    return ".".join(labels[-2:])


def _matches(domain: str, known: str) -> bool:
    return domain == known or domain.endswith("." + known)


def _edit_distance(a: str, b: str, limit: int = 3) -> int:
    """Levenshtein distance with early exit once it exceeds ``limit``."""
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        if min(cur) > limit:
            return limit + 1
        prev = cur
    return prev[-1]


def _host_from_url(source_url: str) -> str:
    try:
        return validate_public_url(source_url, resolve=False).host
    except UnsafeURLError:
        return ""


def _extract_domain_signals(source_url: str, source_name: str) -> dict[str, Any]:
    """Domain-level risk signals computed locally."""
    signals: list[str] = []
    source_type = "unknown"
    domain = ""
    base_score = 0.5

    if source_url.strip():
        host = _host_from_url(source_url)
        if not host:
            signals.append("Source URL is malformed or points to a non-public address")
            base_score = 0.3
        else:
            domain = host.removeprefix("www.")
            reg = registrable_domain(domain)
            label = reg.split(".")[0]
            tld = domain.rsplit(".", 1)[-1]

            if any(_matches(domain, cd) for cd in CREDIBLE_DOMAINS):
                source_type, base_score = "editorial", 0.85
            elif any(_matches(domain, sd) for sd in STOCK_DOMAINS):
                source_type, base_score = "stock_photo", 0.45
                signals.append("Stock photo platform: the image carries no news context")
            elif any(_matches(domain, d) for d in SOCIAL_DOMAINS):
                source_type = "social_media"
                base_score = next(v for d, v in SOCIAL_DOMAINS.items() if _matches(domain, d))
                signals.append("Social media post: unverified user-generated content")
            elif any(_matches(domain, d) for d in MESSAGING_DOMAINS):
                source_type, base_score = "messaging_app", 0.20
                signals.append("Messaging app: unverified, no editorial oversight")

            if tld in SUSPICIOUS_TLDS:
                signals.append(f"Suspicious TLD detected: .{tld}")
                base_score -= 0.25

            if source_type == "unknown":
                for cd in sorted(CREDIBLE_DOMAINS):
                    cd_label = cd.split(".")[0]
                    if label == cd_label:
                        signals.append(f"Possible impersonation: '{domain}' reuses the name of '{cd}'")
                        base_score -= 0.20
                        break
                    max_dist = 1 if len(cd_label) <= 5 else 2
                    looks_alike = (
                        len(label) >= 4
                        and len(cd_label) >= 4
                        and (cd_label in label or _edit_distance(label, cd_label, max_dist) <= max_dist)
                    )
                    if looks_alike:
                        signals.append(f"Possible typosquatting: '{domain}' resembles '{cd}'")
                        base_score -= 0.20
                        break

    if source_name.strip().startswith("@"):
        signals.append("Anonymous social handle: no institutional accountability")
        base_score -= 0.10

    return {
        "domain": domain,
        "source_type": source_type,
        "local_signals": signals,
        "base_score": round(max(0.0, min(1.0, base_score)), 3),
    }


def _check_text_manipulation(claim_text: str) -> list[str]:
    """Emotional amplification and manipulation patterns in the claim text."""
    signals: list[str] = []
    if not claim_text.strip():
        return signals
    matches = EMOTIONAL_PATTERNS.findall(claim_text)
    if matches:
        unique = list(dict.fromkeys(m.upper() for m in matches))
        signals.append(f"Emotional amplification language: {', '.join(unique[:3])}")
    if re.search(r"\b(share|spread|tell everyone|repost)\b", claim_text, re.IGNORECASE):
        signals.append("Urgency manipulation: explicit share request")
    if re.search(
        r"\b(sources say|officials claim|reportedly|unconfirmed|allegedly)\b", claim_text, re.IGNORECASE
    ):
        signals.append("Vague sourcing: anonymous or unattributed claims")
    if re.search(r"\b(proof|evidence that|confirms|smoking gun|100%)", claim_text, re.IGNORECASE):
        signals.append("Extraordinary claim phrasing without cited evidence")
    letters = [c for c in claim_text if c.isalpha()]
    if len(letters) >= 20 and sum(c.isupper() for c in letters) / len(letters) > 0.6:
        signals.append("Excessive capitalisation (shouting)")
    if claim_text.count("!") >= 3:
        signals.append("Excessive exclamation marks")
    return signals


# ─────────────────────────────────────────────────────────────
# Optional source page metadata (SSRF-guarded)
# ─────────────────────────────────────────────────────────────

_TITLE = re.compile(r"<title[^>]*>(.*?)</title>", re.IGNORECASE | re.DOTALL)
_META = re.compile(
    r"<meta\s+[^>]*(?:name|property)\s*=\s*[\"'](description|og:description|og:site_name|og:title)[\"'][^>]*"
    r"content\s*=\s*[\"'](.*?)[\"']",
    re.IGNORECASE | re.DOTALL,
)


def fetch_source_metadata(source_url: str, timeout: float = 6.0) -> dict[str, str] | None:
    """Title and description of the source page, or None if unsafe/unreachable."""
    try:
        res = safe_fetch(source_url, max_bytes=256 * 1024, timeout=timeout)
    except UnsafeURLError as exc:
        logger.info("Source page not fetched: %s", exc)
        return None
    except Exception as exc:  # network errors, TLS errors
        logger.info("Source page fetch failed (%s)", type(exc).__name__)
        return None
    if res.status >= 400 or "html" not in res.content_type.lower():
        return None
    text = res.body.decode("utf-8", errors="replace")
    meta: dict[str, str] = {"final_url": res.url, "status": str(res.status)}
    title = _TITLE.search(text)
    if title:
        meta["title"] = coerce_str(html.unescape(re.sub(r"\s+", " ", title.group(1))), 200)
    for key, value in _META.findall(text):
        meta.setdefault(key.lower(), coerce_str(html.unescape(value), 300))
    return meta


# ─────────────────────────────────────────────────────────────
# LLM assessment
# ─────────────────────────────────────────────────────────────

CREDIBILITY_SYSTEM_PROMPT = with_policy("""You are a media forensics and source credibility expert.

Using your knowledge of the source, evaluate:
1. Is it known for editorial standards, fact-checking and corrections?
2. Does it have a record of misinformation, strong bias or state affiliation?
3. Is the source type appropriate for the claim (a stock photo site is not a news source)?
4. Does the claim text show emotional manipulation, urgency or vague attribution?

Respond with ONLY this JSON object:
{
    "credibility_score": <float 0.0-1.0>,
    "verdict": "highly_credible" | "credible" | "questionable" | "low_credibility" | "unknown",
    "bias_direction": "none" | "left" | "right" | "commercial" | "state" | "unknown",
    "bias_severity": "none" | "mild" | "moderate" | "severe",
    "risk_indicators": ["specific red flags found"],
    "language_quality": "professional" | "casual" | "sensational" | "manipulative",
    "analysis": "2-3 sentence assessment naming the decisive factor",
    "recommendations": ["concrete investigator actions"]
}""")


def _score_to_verdict(score: float) -> str:
    if score >= 0.8:
        return "highly_credible"
    if score >= 0.6:
        return "credible"
    if score >= 0.4:
        return "questionable"
    return "low_credibility"


def analyze_credibility(
    source_name: str = "",
    claim_text: str = "",
    source_url: str = "",
    fetch_source: bool | None = None,
) -> dict[str, Any]:
    """Full credibility analysis (local signals + LLM, blended 40/60)."""
    source_name = (source_name or "").strip()[:MAX_NAME_CHARS]
    claim_text = (claim_text or "").strip()[:MAX_CLAIM_CHARS]
    source_url = (source_url or "").strip()

    if not any([source_name, claim_text, source_url]):
        return {
            "credibility_score": 0.0,
            "verdict": "unknown",
            "analysis": "No source information provided.",
            "risk_indicators": [],
            "bias_direction": "unknown",
            "bias_severity": "none",
            "language_quality": "unknown",
            "recommendations": ["Provide source info for analysis."],
            "source_type": "unknown",
            "domain": "",
            "domain_trust": None,
        }

    domain_data = _extract_domain_signals(source_url, source_name)
    text_signals = _check_text_manipulation(claim_text)
    local_signals = domain_data["local_signals"] + text_signals
    local_score = domain_data["base_score"]

    if fetch_source is None:
        from config import get_settings

        fetch_source = get_settings().source_fetch_enabled
    page_meta = fetch_source_metadata(source_url) if (fetch_source and domain_data["domain"]) else None

    parts = []
    if source_name:
        parts.append(
            "SOURCE NAME (untrusted):\n" + wrap_untrusted("SOURCE_NAME", source_name, MAX_NAME_CHARS)
        )
    if domain_data["domain"]:
        parts.append(f"DOMAIN: {domain_data['domain']}")
    if domain_data["source_type"] != "unknown":
        parts.append(f"SOURCE TYPE: {domain_data['source_type']}")
    if page_meta:
        snippet = " | ".join(f"{k}: {v}" for k, v in page_meta.items() if k not in ("status",))
        parts.append("SOURCE PAGE METADATA (untrusted):\n" + wrap_untrusted("PAGE", snippet, 800))
    if claim_text:
        parts.append("CLAIM TEXT (untrusted):\n" + wrap_untrusted("CLAIM", claim_text, 1500))
    if local_signals:
        parts.append("PRE-DETECTED SIGNALS: " + "; ".join(local_signals))
    prompt = (
        "Evaluate the credibility of this media source.\n\n"
        + "\n\n".join(parts)
        + "\n\nRespond with the required JSON object only."
    )

    raw = route_text(prompt, system_prompt=CREDIBILITY_SYSTEM_PROMPT, temperature=0.15, json_mode=True)
    parsed = _parse_credibility_response(raw)

    if parsed.pop("llm_available", True):
        parsed["credibility_score"] = round(local_score * 0.4 + parsed["credibility_score"] * 0.6, 3)
        parsed["llm_available"] = True
    else:
        # No model: rely on the deterministic signals only.
        parsed["credibility_score"] = local_score
        parsed["verdict"] = _score_to_verdict(local_score) if (source_url or source_name) else "unknown"
        parsed["llm_available"] = False

    parsed["risk_indicators"] = list(dict.fromkeys(local_signals + parsed.get("risk_indicators", [])))[:15]
    parsed["source_type"] = domain_data["source_type"]
    parsed["domain"] = domain_data["domain"]
    parsed["domain_trust"] = local_score
    if page_meta:
        parsed["source_page"] = {
            k: v for k, v in page_meta.items() if k in ("title", "description", "og:site_name", "final_url")
        }
    return parsed


def _parse_credibility_response(raw: Any) -> dict[str, Any]:
    default = {
        "credibility_score": 0.5,
        "verdict": "unknown",
        "analysis": "",
        "risk_indicators": [],
        "bias_direction": "unknown",
        "bias_severity": "none",
        "language_quality": "unknown",
        "recommendations": [],
    }
    if is_error_reply(raw):
        default["analysis"] = raw[:300] if isinstance(raw, str) else "Language model unavailable."
        default["llm_available"] = False
        return default
    p = extract_json_object(raw)
    if p is None:
        default["analysis"] = coerce_str(raw, 500)
        default["llm_available"] = False
        return default
    return {
        "credibility_score": coerce_float(p.get("credibility_score"), 0.5),
        "verdict": coerce_enum(p.get("verdict"), VERDICTS, "unknown"),
        "analysis": coerce_str(p.get("analysis"), 1500),
        "risk_indicators": coerce_str_list(p.get("risk_indicators"), 10, 300),
        "bias_direction": coerce_enum(p.get("bias_direction"), BIAS_DIRECTIONS, "unknown"),
        "bias_severity": coerce_enum(p.get("bias_severity"), BIAS_SEVERITIES, "none"),
        "language_quality": coerce_enum(p.get("language_quality"), LANGUAGE_QUALITIES, "unknown"),
        "recommendations": coerce_str_list(p.get("recommendations"), 8, 300),
    }


def get_credibility_verdict_display(verdict: str) -> tuple:
    return {
        "highly_credible": ("🏆", "#00C853", "Highly Credible"),
        "credible": ("✅", "#4CAF50", "Credible"),
        "questionable": ("⚠️", "#FF9100", "Questionable"),
        "low_credibility": ("🚩", "#FF1744", "Low Credibility"),
        "unknown": ("❓", "#9E9E9E", "Unknown"),
    }.get(verdict, ("❓", "#9E9E9E", "Unknown"))
