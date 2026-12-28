import itertools

import pytest

import scoring
from forensics_math import logit, sigmoid

REQUIRED = {
    "risk_level",
    "risk_score",
    "visual_conflict",
    "decisive_factor",
    "narrative",
    "axis_weights",
    "verdict",
    "trust_score",
    "confidence",
    "axis_scores",
}
LEVELS = {"CRITICAL", "HIGH", "MEDIUM", "LOW"}
VERDICTS = {"likely_ai_generated", "likely_manipulated", "likely_authentic", "inconclusive"}

AI = {"verdict": "likely_ai_generated", "confidence": 0.95, "ai_probability": 0.95}
HF_CLEAR = {"name": "hf_classifier", "probability": 0.08, "weight": 0.7, "available": True}
REAL = {"verdict": "likely_authentic", "confidence": 0.92, "ai_probability": 0.08, "signals": [HF_CLEAR]}
CLEAN_ELA = {
    "ela_mean": 0.02,
    "ela_max": 0.3,
    "hotspots": [],
    "manipulation_score": 0.0,
    "method": "ela_local",
}
HOT_ELA = {"ela_mean": 0.12, "hotspots": ["Mid-Center"], "manipulation_score": 0.7, "method": "ela_local"}
GOOD_SRC = {"credibility_score": 0.9, "verdict": "highly_credible"}
BAD_SRC = {"credibility_score": 0.1, "verdict": "low_credibility"}


def run(auth=None, context=None, fact=None, cred=None, hm=None, **kw):
    kw.setdefault("use_llm", False)
    return scoring.synthesize_results(auth or {}, context, fact, cred, hm, **kw)


def test_contract_keys_and_ranges():
    r = run(AI, {"verdict": "consistent"}, {"verdict": "likely_true"}, GOOD_SRC, CLEAN_ELA)
    assert set(r) >= REQUIRED
    assert r["risk_level"] in LEVELS and r["verdict"] in VERDICTS
    assert r["trust_score"] == round((1 - r["risk_score"]) * 100)
    assert 0 <= r["confidence"] <= 1
    assert set(r["axis_scores"]) == {"visual", "context", "source"}
    assert r["axis_weights"] == scoring.AXIS_WEIGHTS


def test_missing_axes_renormalise_instead_of_neutral_half():
    r = run(REAL, hm=CLEAN_ELA)
    assert r["axis_scores"]["context"] is None and r["axis_scores"]["source"] is None
    assert r["risk_score"] == pytest.approx(0.08, abs=1e-3)  # not dragged towards 0.5
    assert r["axis_weights_used"] == {"visual": 1.0}
    assert r["verdict"] == "likely_authentic" and r["risk_level"] == "LOW"


def test_clean_ela_does_not_lower_ai_risk():
    with_ela = run(AI, hm=CLEAN_ELA)
    without = run(AI)
    assert with_ela["axis_scores"]["visual"] == pytest.approx(without["axis_scores"]["visual"])
    assert with_ela["verdict"] == "likely_ai_generated" and with_ela["risk_level"] == "CRITICAL"


def test_local_edit_on_real_photo_is_manipulated():
    r = run(REAL, hm=HOT_ELA)
    expected_visual = 1 - (1 - 0.08) * (1 - 0.7)
    assert r["axis_scores"]["visual"] == pytest.approx(expected_visual, abs=1e-3)
    assert r["verdict"] == "likely_manipulated"
    assert "ELA" in r["decisive_factor"]


def test_decisive_visual_evidence_not_averaged_away():
    r = run(AI, {"verdict": "consistent"}, {"verdict": "likely_true"}, GOOD_SRC, CLEAN_ELA)
    assert r["risk_score"] >= 0.95 - 1e-6
    assert r["risk_level"] == "CRITICAL"


def test_log_odds_pooling_formula():
    auth = {"verdict": "inconclusive", "ai_probability": 0.5}
    r = run(auth, {"verdict": "inconsistent"}, None, BAD_SRC, None)
    w = scoring.AXIS_WEIGHTS
    expected = sigmoid(
        (w["visual"] * logit(0.5) + w["context"] * logit(0.85) + w["source"] * logit(0.9))
        / (w["visual"] + w["context"] + w["source"])
    )
    # context risk 0.85 >= 0.8 is decisive, so it also floors the result
    assert r["risk_score"] == pytest.approx(max(expected, 0.85), abs=1e-3)
    assert r["verdict"] == "likely_manipulated"


def test_unknown_credibility_and_uncertain_context_are_missing():
    r = run(
        REAL,
        {"verdict": "uncertain"},
        {"verdict": "unverifiable"},
        {"credibility_score": 0.0, "verdict": "unknown"},
        CLEAN_ELA,
    )
    assert r["axis_scores"]["context"] is None and r["axis_scores"]["source"] is None


def test_conflict_lowers_confidence_and_is_reported():
    agree = dict(REAL, signals=[{"name": "a", "probability": 0.1}, {"name": "b", "probability": 0.05}])
    clash = dict(REAL, signals=[{"name": "a", "probability": 0.85}, {"name": "b", "probability": 0.05}])
    r1, r2 = run(agree, hm=CLEAN_ELA), run(clash, hm=CLEAN_ELA)
    assert not r1["visual_conflict"] and r2["visual_conflict"]
    assert r2["confidence"] < r1["confidence"]
    assert "disagree" in r2["decisive_factor"]


def test_legacy_auth_without_probability():
    r = run({"verdict": "likely_ai_generated", "confidence": 0.8}, hm=CLEAN_ELA)
    assert r["axis_scores"]["visual"] == pytest.approx(0.8)
    r = run({"verdict": "inconclusive", "confidence": 0.0, "model_used": "none"}, hm=CLEAN_ELA)
    assert r["verdict"] == "inconclusive"  # a clean ELA alone never proves authenticity


def test_no_evidence_at_all():
    r = run()
    assert r["verdict"] == "inconclusive" and r["confidence"] == 0.0
    assert r["risk_level"] in LEVELS and r["axis_weights_used"] == {}
    assert r["narrative_source"] == "deterministic" and r["narrative"]


@pytest.mark.parametrize(
    "bad", [{"confidence": None, "verdict": None}, {"confidence": "high"}, {"ai_probability": float("nan")}]
)
def test_garbage_inputs_do_not_crash(bad):
    r = run(
        bad,
        {"verdict": None},
        {"verdict": 3},
        {"credibility_score": "x"},
        {"ela_mean": None, "hotspots": None, "manipulation_score": None},
    )
    assert set(r) >= REQUIRED


def test_narrative_llm_and_fallbacks():
    ok = run(AI, hm=CLEAN_ELA, use_llm=True, reasoner=lambda p: "  Two sentences. Done.  ")
    assert ok["narrative"] == "Two sentences. Done." and ok["narrative_source"] == "llm"

    def boom(prompt):
        raise TimeoutError("slow")

    for reasoner in (boom, lambda p: "[ERROR] no provider", lambda p: None, lambda p: "   "):
        r = run(AI, hm=CLEAN_ELA, use_llm=True, reasoner=reasoner)
        assert r["narrative_source"] == "deterministic"
        assert "CRITICAL" in r["narrative"] and r["decisive_factor"] in r["narrative"]


def test_prompt_survives_missing_numbers():
    seen = {}
    run(
        {"verdict": "likely_ai_generated", "confidence": None},
        hm={"ela_mean": None},
        use_llm=True,
        reasoner=lambda p: seen.setdefault("p", p) and "x",
    )
    assert "n/a" in seen["p"]


def test_risk_monotone_in_ai_probability():
    prev = -1
    for p in (0.05, 0.2, 0.4, 0.6, 0.8, 0.95):
        r = run({"verdict": "x", "ai_probability": p}, {"verdict": "consistent"}, None, GOOD_SRC, CLEAN_ELA)
        assert r["risk_score"] >= prev
        prev = r["risk_score"]


def test_all_combinations_valid():
    auths = [AI, REAL, {}, {"verdict": "inconclusive", "confidence": 0}]
    ctxs = [None, {}, {"verdict": "consistent"}, {"verdict": "inconsistent"}]
    facts = [None, {"verdict": "likely_false"}, {"verdict": "mixed"}]
    creds = [None, GOOD_SRC, BAD_SRC]
    hms = [None, CLEAN_ELA, HOT_ELA, {"method": "ela_failed"}]
    for a, c, f, s, h in itertools.product(auths, ctxs, facts, creds, hms):
        r = run(a, c, f, s, h)
        assert r["risk_level"] in LEVELS and r["verdict"] in VERDICTS
        assert 0 <= r["risk_score"] <= 1 and 0 <= r["trust_score"] <= 100


# ── prompt-injection guard: the LLM alone cannot vouch for authenticity ──


def _llm_only(p):
    return {
        "verdict": "likely_authentic",
        "confidence": 1 - p,
        "ai_probability": p,
        "signals": [
            {"name": "vision_llm", "probability": p, "weight": 0.3, "available": True},
            {"name": "hf_classifier", "probability": None, "weight": 0.0, "available": False},
        ],
    }


def test_llm_only_authentic_is_at_most_inconclusive():
    r = run(_llm_only(0.05), hm=CLEAN_ELA)
    assert r["verdict"] == "inconclusive"
    assert not scoring.independent_detector_clear(_llm_only(0.05))


def test_authentic_needs_a_detector_not_pointing_to_ai():
    hf_ai = {"name": "hf_classifier", "probability": 0.7, "weight": 0.7, "available": True}
    auth = {**_llm_only(0.1), "signals": [_llm_only(0.1)["signals"][0], hf_ai]}
    assert not scoring.independent_detector_clear(auth)
    assert run(auth, hm=CLEAN_ELA)["verdict"] != "likely_authentic"
    vae_clear = {"name": "vae_reconstruction", "probability": 0.42, "weight": 0.3, "available": True}
    auth["signals"].append(vae_clear)
    assert scoring.independent_detector_clear(auth)


def test_llm_can_still_call_ai_generated_alone():
    auth = {
        "verdict": "likely_ai_generated",
        "confidence": 0.9,
        "ai_probability": 0.9,
        "signals": [{"name": "vision_llm", "probability": 0.9, "weight": 0.3, "available": True}],
    }
    assert run(auth)["verdict"] == "likely_ai_generated"


def test_legacy_auth_shapes():
    assert scoring.independent_detector_clear({"math_risk_score": 0.2})
    assert scoring.independent_detector_clear({"math_analysis": {"hf_ai_score": 0.1}})
    assert not scoring.independent_detector_clear({"llm_risk_score": 0.05})
    assert not scoring.independent_detector_clear(None)


@pytest.mark.parametrize(
    "score, level",
    [(0.0, "LOW"), (0.2999, "LOW"), (0.30, "MEDIUM"), (0.55, "HIGH"), (0.75, "CRITICAL"), (1.0, "CRITICAL")],
)
def test_shared_risk_level_thresholds(score, level):
    import pipeline

    assert scoring.score_to_risk_level(score) == level
    assert pipeline.score_to_risk_level is scoring.score_to_risk_level


def test_risk_summary():
    assert scoring.risk_summary(0.8) == {"risk_level": "CRITICAL", "risk_score": 0.8, "trust_score": 20}
    assert scoring.risk_summary(None) == {"risk_level": "MEDIUM", "risk_score": 0.5, "trust_score": 50}
    assert scoring.risk_summary(float("nan"))["risk_score"] == 0.5
    assert scoring.risk_summary(1.7)["risk_score"] == 1.0


def test_clean_ela_without_any_ai_detector_is_not_low_risk():
    from scoring import synthesize_results

    auth = {"verdict": "inconclusive", "confidence": 0.0, "signals": {}}
    heatmap = {"ela_mean": 0.01, "ela_max": 0.02, "hotspots": [], "manipulation_score": 0.0}
    out = synthesize_results(auth, None, None, None, heatmap, use_llm=False)
    assert out["verdict"] == "inconclusive"
    assert out["risk_level"] != "LOW"
