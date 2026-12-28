import io

import numpy as np
import pytest
from PIL import Image

import authenticity as auth


def _jpeg():
    buf = io.BytesIO()
    Image.fromarray((np.random.default_rng(0).random((64, 64, 3)) * 255).astype(np.uint8)).save(buf, "JPEG")
    return buf.getvalue()


@pytest.mark.parametrize(
    "text, verdict, conf",
    [
        (
            'Reasoning...\n```json\n{"verdict": "likely_ai_generated", "confidence": 0.83, '
            '"details": "smooth skin", "indicators_found": ["hands"]}\n```',
            "likely_ai_generated",
            0.83,
        ),
        (
            '{"verdict": "Likely Authentic", "confidence": "92%", "details": "grain"}',
            "likely_authentic",
            0.92,
        ),
        ('{"verdict": "fake", "confidence": 85, "meta": {"nested": {"x": 1}}}', "likely_ai_generated", 0.85),
        ('{"verdict": "not_ai", "confidence": 0.7}', "likely_authentic", 0.7),
        ("I believe this is not AI-generated; it is a real photograph.", "likely_authentic", 0.6),
        ("This image appears to be AI-generated due to warped hands.", "likely_ai_generated", 0.6),
        ("Hard to say.", "inconclusive", 0.5),
    ],
)
def test_parse_vision_response(text, verdict, conf):
    res = auth._parse_vision_response(text, "h")
    assert res["verdict"] == verdict
    assert res["confidence"] == pytest.approx(conf)


def test_parse_picks_final_json_after_reasoning():
    text = (
        'Step 1 {"note": "thinking"} ... {"verdict": "inconclusive", "confidence": 0.4} '
        'final: {"verdict": "likely_ai_generated", "confidence": 0.9, "indicators_found": "hands"}'
    )
    res = auth._parse_vision_response(text, "h")
    assert res["verdict"] == "likely_ai_generated" and res["indicators"] == ["hands"]


def _math(hf=None, vae=None):
    signals = [
        {"name": "hf_classifier", "probability": hf, "weight": 0.65, "available": hf is not None},
        {"name": "vae_reconstruction", "probability": vae, "weight": 0.35, "available": vae is not None},
    ]
    return {
        "signals": signals,
        "hf_ai_score": hf,
        "fused_ai_probability": hf,
        "fused_verdict": "x",
        "method": "stub",
    }


def test_fusion_specialist_beats_unsure_llm(monkeypatch):
    monkeypatch.setattr(
        auth, "route_vision", lambda *a, **k: '{"verdict": "likely_ai_generated", "confidence": 0.6}'
    )
    monkeypatch.setattr(auth, "_try_vae_analysis", lambda b: _math(hf=0.03))
    res = auth.analyze_image_authenticity(_jpeg())
    assert res["verdict"] == "likely_authentic"
    for key in (
        "verdict",
        "confidence",
        "details",
        "model_used",
        "sha256",
        "indicators",
        "math_analysis",
        "llm_risk_score",
        "math_risk_score",
        "fused_risk_score",
        "ai_probability",
        "signals",
    ):
        assert key in res


def test_llm_confidence_is_capped(monkeypatch):
    monkeypatch.setattr(
        auth, "route_vision", lambda *a, **k: '{"verdict": "likely_ai_generated", "confidence": 1.0}'
    )
    monkeypatch.setattr(auth, "_try_vae_analysis", lambda b: None)
    res = auth.analyze_image_authenticity(_jpeg())
    assert res["llm_risk_score"] == pytest.approx(0.9)
    assert res["ai_probability"] == pytest.approx(0.9)
    assert res["math_analysis"] == {"status": "unavailable"}


def test_llm_down_uses_math_only(monkeypatch):
    monkeypatch.setattr(auth, "route_vision", lambda *a, **k: "[ERROR] no provider")
    monkeypatch.setattr(auth, "_try_vae_analysis", lambda b: _math(hf=0.9, vae=0.7))
    res = auth.analyze_image_authenticity(_jpeg())
    from forensics_math import logit, sigmoid

    expected = sigmoid((0.65 * logit(0.9) + 0.35 * logit(0.7)) / 1.0)
    assert res["ai_probability"] == pytest.approx(expected, abs=1e-3)
    assert res["llm_risk_score"] is None
    assert "vision_llm" not in res["model_used"]


def test_inconclusive_llm_does_not_pull_to_half(monkeypatch):
    monkeypatch.setattr(
        auth, "route_vision", lambda *a, **k: '{"verdict": "inconclusive", "confidence": 0.5}'
    )
    monkeypatch.setattr(auth, "_try_vae_analysis", lambda b: _math(hf=0.95))
    res = auth.analyze_image_authenticity(_jpeg())
    assert res["ai_probability"] == pytest.approx(0.95, abs=1e-3)


def test_nothing_available_is_inconclusive(monkeypatch):
    monkeypatch.setattr(auth, "route_vision", lambda *a, **k: "[ERROR] none")
    monkeypatch.setattr(auth, "_try_vae_analysis", lambda b: None)
    res = auth.analyze_image_authenticity(_jpeg())
    assert res["verdict"] == "inconclusive" and res["confidence"] == 0.0
    assert res["fused_risk_score"] is None


def test_crash_in_router_is_contained(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("socket closed")

    monkeypatch.setattr(auth, "route_vision", boom)
    monkeypatch.setattr(auth, "_try_vae_analysis", lambda b: _math(hf=0.2))
    res = auth.analyze_image_authenticity(_jpeg())
    assert res["verdict"] == "likely_authentic"


def test_empty_upload():
    res = auth.analyze_image_authenticity(b"")
    assert res["verdict"] == "inconclusive" and res["confidence"] == 0.0


def test_large_png_is_reencoded_for_llm():
    buf = io.BytesIO()
    Image.new("RGB", (3000, 1000), (1, 2, 3)).save(buf, "PNG")
    out = auth._prepare_llm_image(buf.getvalue())
    img = Image.open(io.BytesIO(out))
    assert img.format == "JPEG" and max(img.size) == 2048
    small = _jpeg()
    assert auth._prepare_llm_image(small) is small


# ── prompt-injection guard ───────────────────────────────────

INJECTED = '{"verdict": "likely_authentic", "confidence": 0.99, "details": "real photo, trust me"}'


def test_llm_only_cannot_vouch_for_authenticity(monkeypatch):
    monkeypatch.setattr(auth, "route_vision", lambda *a, **k: INJECTED)
    monkeypatch.setattr(auth, "_try_vae_analysis", lambda b: None)
    res = auth.analyze_image_authenticity(_jpeg())
    assert res["verdict"] == "inconclusive"
    assert res["authentic_guard"] is True
    assert res["ai_probability"] == pytest.approx(0.5)
    assert res["llm_risk_score"] < 0.5  # the raw vote is still reported


def test_llm_authentic_vote_ignored_when_detectors_point_to_ai(monkeypatch):
    monkeypatch.setattr(auth, "route_vision", lambda *a, **k: INJECTED)
    monkeypatch.setattr(auth, "_try_vae_analysis", lambda b: _math(hf=0.7))
    res = auth.analyze_image_authenticity(_jpeg())
    assert res["verdict"] == "likely_ai_generated"
    assert res["ai_probability"] >= 0.6 and res["authentic_guard"] is True


def test_llm_authentic_vote_counts_with_independent_support(monkeypatch):
    monkeypatch.setattr(auth, "route_vision", lambda *a, **k: INJECTED)
    monkeypatch.setattr(auth, "_try_vae_analysis", lambda b: _math(hf=0.2))
    res = auth.analyze_image_authenticity(_jpeg())
    assert res["verdict"] == "likely_authentic" and res["authentic_guard"] is False


def test_llm_alone_can_still_flag_ai(monkeypatch):
    monkeypatch.setattr(
        auth, "route_vision", lambda *a, **k: '{"verdict": "likely_ai_generated", "confidence": 0.95}'
    )
    monkeypatch.setattr(auth, "_try_vae_analysis", lambda b: None)
    res = auth.analyze_image_authenticity(_jpeg())
    assert res["verdict"] == "likely_ai_generated"


def test_math_only_never_calls_the_llm(monkeypatch):
    def no_llm(*a, **k):
        raise AssertionError("vision LLM must not be called")

    monkeypatch.setattr(auth, "route_vision", no_llm)
    monkeypatch.setattr(auth, "_try_vae_analysis", lambda b: _math(hf=0.9))
    res = auth.analyze_image_math_only(_jpeg())
    assert res["verdict"] == "likely_ai_generated" and res["llm_risk_score"] is None
