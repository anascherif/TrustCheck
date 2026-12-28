"""Endpoint tests with fake analyzers (no network, no models)."""

import hashlib

import pytest
from conftest import make_jpeg, make_mp4_header, make_png, make_wav

FULL_FORM = {
    "claim": "Flood in Tunis today",
    "source_name": "@someone",
    "source_url": "https://example.com/post",
    "claimed_location": "Tunis",
}


def jpg(name="photo.jpg", data=None, ctype="image/jpeg"):
    return {"image": (name, data if data is not None else make_jpeg(), ctype)}


# ── health / status / root ───────────────────────────────────


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and "version" in body
    assert r.headers["X-Request-ID"]
    assert r.headers["X-Content-Type-Options"] == "nosniff"


def test_request_id_is_echoed_when_valid(client):
    r = client.get("/health", headers={"X-Request-ID": "abcDEF12-3456"})
    assert r.headers["X-Request-ID"] == "abcDEF12-3456"
    r = client.get("/health", headers={"X-Request-ID": "bad id\nwith newline"})
    assert r.headers["X-Request-ID"] != "bad id\nwith newline"


def test_status_does_not_leak_keys(client, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_supersecretvalue123")
    r = client.get("/status")
    assert r.status_code == 200
    body = r.json()
    assert body["providers"]["groq"]["connected"] is True
    assert body["providers"]["deepseek"]["connected"] is False  # blank key = not configured
    assert "gsk_" not in r.text
    assert body["limits"]["max_image_mb"] > 0


def test_root_redirects(client):
    r = client.get("/", follow_redirects=False)
    assert r.status_code in (302, 307)
    assert r.headers["location"] in ("/ui/", "/docs")


def test_openapi_has_tags(client):
    spec = client.get("/openapi.json").json()
    assert spec["paths"]["/analyze/image"]["post"]["tags"] == ["analysis"]
    assert "/health" in spec["paths"]


# ── /analyze/image ───────────────────────────────────────────


def test_analyze_image_full(client, fakes):
    data = make_jpeg()
    r = client.post("/analyze/image", files=jpg(data=data), data=FULL_FORM)
    assert r.status_code == 200, r.text
    body = r.json()
    for key in (
        "verdict",
        "risk_level",
        "risk_score",
        "trust_score",
        "ai_score",
        "reasoning",
        "interpretation",
        "confidence",
        "synthesis",
        "heatmap",
        "task_timings",
        "taskTimings",
    ):
        assert key in body, key
    assert body["sha256"] == hashlib.sha256(data).hexdigest()
    assert body["ai_score"] == body["risk_score"]
    assert 0 <= body["trust_score"] <= 100
    assert body["verdict"] != "MODERATE"
    assert body["risk_level"] in ("LOW", "MEDIUM", "HIGH", "CRITICAL")
    assert body["reasoning"] and not body["reasoning"].startswith("[ERROR]")
    assert body["interpretation"] == body["reasoning"]
    assert body["heatmap"]["heatmap_image_base64"]
    assert set(body["task_timings"]) >= {
        "authenticity",
        "heatmap",
        "geolocation",
        "context",
        "fact_check",
        "credibility",
        "synthesis",
    }
    assert fakes.counts["context"] == 1 and fakes.counts["fact_check"] == 1
    # Strong AI evidence from the fake detector should not read as trustworthy.
    assert body["risk_score"] >= 0.5 and body["trust_score"] <= 50


def test_analyze_image_fast_skips_slow_axes(client, fakes):
    r = client.post("/analyze/image", files=jpg(), data={"claim": "x", "fast": "true"})
    assert r.status_code == 200
    body = r.json()
    assert body["fast"] is True
    assert body["context"] is None and body["fact_check"] is None
    assert "context" not in fakes.counts and "geolocation" not in fakes.counts


def test_analyze_image_uses_synthesis_fields(client, monkeypatch):
    import pipeline

    monkeypatch.setattr(
        pipeline,
        "synthesize_results",
        lambda *a, **k: {
            "verdict": "likely_manipulated",
            "risk_level": "HIGH",
            "risk_score": 0.7,
            "trust_score": 30,
            "confidence": 0.8,
            "narrative": "Decisive: ELA.",
        },
    )
    body = client.post("/analyze/image", files=jpg()).json()
    assert body["verdict"] == "likely_manipulated"
    assert body["risk_level"] == "HIGH"
    assert body["risk_score"] == 0.7 and body["ai_score"] == 0.7
    assert body["trust_score"] == 30
    assert body["confidence"] == 0.8
    assert body["reasoning"] == "Decisive: ELA."


def test_analyze_image_fallbacks_when_synthesis_lacks_keys(client, monkeypatch):
    import pipeline

    monkeypatch.setattr(
        pipeline,
        "synthesize_results",
        lambda *a, **k: {
            "risk_level": "MEDIUM",
            "risk_score": 0.4,
            "narrative": "[ERROR] No reasoning LLM provider available.",
        },
    )
    body = client.post("/analyze/image", files=jpg()).json()
    assert body["verdict"] == "inconclusive"
    assert body["trust_score"] == 60
    assert body["confidence"] is None
    assert "[ERROR]" not in body["reasoning"]


def test_analyze_image_survives_synthesis_crash(client, monkeypatch):
    import pipeline

    def boom(*a, **k):
        raise RuntimeError("secret internal path /etc/x")

    monkeypatch.setattr(pipeline, "synthesize_results", boom)
    r = client.post("/analyze/image", files=jpg())
    assert r.status_code == 200
    body = r.json()
    assert body["task_errors"]["synthesis"] == "failed"
    assert "secret internal path" not in r.text
    assert body["risk_level"] in ("LOW", "MEDIUM", "HIGH", "CRITICAL")


def test_synthesis_crash_falls_back_to_deterministic_engine(client, monkeypatch):
    import pipeline

    def boom(*a, **k):
        raise RuntimeError("narrative model exploded")

    monkeypatch.setattr(pipeline, "synthesize_results", boom)
    body = client.post("/analyze/image", files=jpg()).json()
    synthesis = body["synthesis"]
    # The real scoring engine ran without its LLM, not the fixed formula.
    assert synthesis["degraded"] == "failed" and synthesis["narrative_source"] == "deterministic"
    assert "axis_scores" in synthesis and body["verdict"] == "likely_ai_generated"


def test_fixed_formula_is_last_resort_and_never_authentic(monkeypatch):
    import pipeline
    import scoring

    def boom(*a, **k):
        raise RuntimeError("scoring broken")

    monkeypatch.setattr(scoring, "synthesize_results", boom)
    auth = {"verdict": "likely_authentic", "confidence": 0.99, "fused_risk_score": 0.01}
    out = pipeline._fallback_synthesis(auth, {"ela_mean": 0.0}, "failed")
    assert out["decisive_factor"].startswith("partial analysis")
    assert out["verdict"] == "inconclusive" and out["risk_level"] == "LOW"
    assert out["trust_score"] == round((1 - out["risk_score"]) * 100)
    ai = pipeline._fallback_synthesis({"verdict": "likely_ai_generated", "confidence": 0.9}, {}, "timeout")
    assert ai["verdict"] == "likely_ai_generated" and ai["risk_score"] == 0.72 and ai["risk_level"] == "HIGH"


def test_axis_failure_is_isolated_and_not_leaked(client, monkeypatch):
    import pipeline

    def boom(*a, **k):
        raise ValueError("db password=hunter2")

    monkeypatch.setattr(pipeline, "fact_check_claim", boom)
    r = client.post("/analyze/image", files=jpg(), data={"claim": "something"})
    assert r.status_code == 200
    assert r.json()["task_errors"]["fact_check"] == "failed"
    assert "hunter2" not in r.text


def test_axis_timeout(make_client, fakes, monkeypatch):
    import time

    import pipeline

    def slow(*a, **k):
        time.sleep(1.5)
        return {}

    monkeypatch.setattr(pipeline, "analyze_geolocation", slow)
    client = make_client(axis_timeout_s=0.3)
    t0 = time.monotonic()
    r = client.post("/analyze/image", files=jpg())
    assert r.status_code == 200
    assert r.json()["task_errors"]["geolocation"] == "timeout"
    assert time.monotonic() - t0 < 1.4


def test_axes_run_concurrently(client, monkeypatch):
    import threading

    import pipeline

    barrier = threading.Barrier(2, timeout=3)

    def waits_for_peer(name):
        def fn(*a, **k):
            barrier.wait()  # deadlocks (then fails) if axes run one after another
            return (
                {"verdict": "likely_true", "score": 0.9}
                if name == "fc"
                else {"verdict": "consistent", "match_score": 0.9}
            )

        return fn

    monkeypatch.setattr(pipeline, "fact_check_claim", waits_for_peer("fc"))
    monkeypatch.setattr(pipeline, "analyze_context", waits_for_peer("ctx"))
    r = client.post("/analyze/image", files=jpg(), data={"claim": "c"})
    assert r.status_code == 200
    assert "fact_check" not in r.json()["task_errors"]


def test_results_are_cached_by_hash(client, fakes):
    data = make_jpeg(color=(1, 2, 3))
    first = client.post("/analyze/image", files=jpg("a.jpg", data), data={"claim": "c"}).json()
    second = client.post("/analyze/image", files=jpg("b.jpg", data), data={"claim": "c"}).json()
    assert fakes.counts["authenticity"] == 1
    assert second["cached"] is True and first["cached"] is False
    assert second["filename"] == "b.jpg"
    # A different claim reuses the per-file axes but reruns the claim axes.
    client.post("/analyze/image", files=jpg("c.jpg", data), data={"claim": "other"})
    assert fakes.counts["authenticity"] == 1
    assert fakes.counts["context"] == 2


def test_persistence_runs_in_background(client, fakes):
    client.post("/analyze/image", files=jpg())
    # The TestClient's loop finished the request, give the background task a moment.
    import time

    for _ in range(50):
        if fakes.counts.get("save_analysis"):
            break
        time.sleep(0.02)
    assert fakes.counts["save_analysis"] == 1
    assert fakes.args["save_analysis"][2] == "image"


# ── validation ───────────────────────────────────────────────


def test_missing_image_is_422_with_error_shape(client):
    r = client.post("/analyze/image", data={"claim": "x"})
    assert r.status_code == 422
    err = r.json()["error"]
    assert err["code"] == "validation_error" and err["request_id"]


def test_non_image_upload_rejected(client):
    r = client.post("/analyze/image", files={"image": ("x.jpg", b"#!/bin/sh\necho hi", "image/jpeg")})
    assert r.status_code == 415
    assert r.json()["error"]["code"] == "unsupported_media_type"


def test_wrong_declared_type_rejected(client):
    r = client.post("/analyze/image", files={"image": ("x.html", make_jpeg(), "text/html")})
    assert r.status_code == 415


def test_png_accepted(client):
    r = client.post("/analyze/image", files={"image": ("x.png", make_png(), "image/png")})
    assert r.status_code == 200


def test_empty_upload(client):
    r = client.post("/analyze/image", files={"image": ("x.jpg", b"", "image/jpeg")})
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "empty_file"


def test_claim_too_long(make_client, fakes):
    client = make_client(max_claim_chars=10)
    r = client.post("/analyze/image", files=jpg(), data={"claim": "x" * 11})
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "text_too_long"


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1/admin",
        "file:///etc/passwd",
        "http://169.254.169.254/",
        "http://localhost:8000/",
        "gopher://example.com",
    ],
)
def test_unsafe_source_url_rejected(client, url):
    r = client.post("/analyze/image", files=jpg(), data={"source_url": url})
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "invalid_url"


def test_image_size_limit(make_client, fakes):
    client = make_client(max_image_mb=0.1)
    big = make_jpeg(size=(1200, 1200), color=(1, 1, 1)) + b"\x00" * 200_000
    r = client.post("/analyze/image", files=jpg(data=big))
    assert r.status_code == 413
    assert r.json()["error"]["code"] == "payload_too_large"


def test_pixel_limit(make_client, fakes):
    client = make_client(max_image_pixels=1_000_000)
    r = client.post("/analyze/image", files=jpg(data=make_jpeg(size=(1200, 1000))))
    assert r.status_code == 413
    assert r.json()["error"]["code"] == "image_too_large"


def test_request_body_hard_cap(make_client, fakes):
    client = make_client(max_image_mb=0.1, max_audio_mb=0.1, max_video_mb=0.1, max_batch_files=1)
    huge = b"\xff\xd8\xff" + b"\x00" * (3 * 1024 * 1024)
    r = client.post("/analyze/image", files=jpg(data=huge))
    assert r.status_code == 413
    assert r.json()["error"]["code"] == "payload_too_large"


def test_history_limit_bounds(client):
    assert client.get("/history?limit=0").status_code == 422
    assert client.get("/history?limit=101").status_code == 422
    r = client.get("/history?limit=5")
    assert r.status_code == 200 and r.json() == {"analyses": [], "limit": 5}


def test_analysis_hash_validation(client, monkeypatch):
    import app as app_module

    assert client.get("/analysis/not-a-hash").status_code == 422
    assert client.get("/analysis/" + "g" * 64).status_code == 422
    r = client.get("/analysis/" + "a" * 64)
    assert r.status_code == 404 and r.json()["error"]["code"] == "not_found"

    monkeypatch.setattr(
        app_module,
        "get_analysis",
        lambda h: {
            "id": 1,
            "file_hash": h,
            "filename": "x.jpg",
            "analysis_type": "image",
            "created_at": "2026-01-01T00:00:00Z",
            "results": {"verdict": "likely_authentic"},
        },
    )
    r = client.get("/analysis/" + "A" * 64)
    assert r.status_code == 200
    assert r.json()["file_hash"] == "a" * 64 and r.json()["results"]["verdict"] == "likely_authentic"


def test_unknown_route_error_shape(client):
    r = client.get("/nope")
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "not_found"


# ── single axes ──────────────────────────────────────────────


def test_single_axis_endpoints(client, fakes):
    r = client.post("/analyze/authenticity", files=jpg("../../etc/evil.jpg"))
    assert r.status_code == 200
    assert r.json()["verdict"] == "likely_ai_generated"
    assert r.json()["filename"] == "evil.jpg"

    r = client.post("/analyze/context", files=jpg(), data={"claim": "a protest"})
    assert r.status_code == 200 and r.json()["verdict"] == "inconsistent"
    assert client.post("/analyze/context", files=jpg(), data={"claim": "  "}).status_code == 400

    r = client.post("/analyze/fact-check", data={"claim": "the moon is cheese"})
    assert r.status_code == 200 and r.json()["verdict"] == "likely_false"
    assert client.post("/analyze/fact-check", data={}).status_code == 422

    r = client.post("/analyze/geolocation", files=jpg(), data={"claimed_location": "Tunis"})
    assert r.status_code == 200 and r.json()["verdict"] == "no_gps_data"

    r = client.post("/analyze/credibility", data={"source_name": "Reuters", "source_url": "reuters.com"})
    assert r.status_code == 200 and r.json()["verdict"] == "low_credibility"
    assert fakes.args["credibility"][2] == "https://reuters.com/"
    assert client.post("/analyze/credibility", data={}).status_code == 400

    r = client.post("/analyze/heatmap", files=jpg())
    assert r.status_code == 200 and r.json()["heatmap_image_base64"]


def test_single_axis_failure_is_generic_500(client, monkeypatch):
    import pipeline

    monkeypatch.setattr(
        pipeline, "analyze_image_authenticity", lambda b: (_ for _ in ()).throw(OSError("/secret"))
    )
    r = client.post("/analyze/authenticity", files=jpg())
    assert r.status_code == 500
    assert r.json()["error"]["code"] == "analysis_failed"
    assert "/secret" not in r.text


# ── voice / video / batch ────────────────────────────────────


def test_voice(client, fakes):
    r = client.post("/analyze/voice", files={"audio": ("../x.wav", make_wav(), "audio/wav")})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["verdict"] == "likely_ai_generated" and body["ai_score"] == 0.8
    assert body["filename"] == "x.wav" and len(body["sha256"]) == 64
    assert fakes.args["voice"][1] == "audio.wav"  # server-chosen temp name
    # Same top-level risk fields as images, from the shared thresholds.
    assert body["risk_level"] == "CRITICAL" and body["risk_score"] == 0.8 and body["trust_score"] == 20


def test_voice_null_ai_score_is_neutral(client, monkeypatch):
    import pipeline

    monkeypatch.setattr(
        pipeline,
        "analyze_voice",
        lambda b, n: {"verdict": "inconclusive", "ai_score": None, "details": "no speech", "flags": []},
    )
    body = client.post("/analyze/voice", files={"audio": ("x.wav", make_wav(), "audio/wav")}).json()
    assert body["ai_score"] is None
    assert body["risk_score"] == 0.5 and body["risk_level"] == "MEDIUM" and body["trust_score"] == 50


def test_voice_without_ml_dependencies_is_503(make_client, monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "librosa", None)  # import librosa now raises ImportError
    client = make_client()
    r = client.post("/analyze/voice", files={"audio": ("x.wav", make_wav(), "audio/wav")})
    assert r.status_code == 503
    err = r.json()["error"]
    assert err["code"] == "feature_unavailable" and "librosa" in err["message"] and err["request_id"]


def test_voice_feature_unavailable_from_analyzer_is_503(client, monkeypatch):
    import pipeline

    monkeypatch.setattr(
        pipeline,
        "analyze_voice",
        lambda b, n: {
            "verdict": "error",
            "error_code": "feature_unavailable",
            "missing_dependencies": ["scipy"],
        },
    )
    r = client.post("/analyze/voice", files={"audio": ("x.wav", make_wav(), "audio/wav")})
    assert r.status_code == 503 and r.json()["error"]["code"] == "feature_unavailable"


def test_voice_analyzer_reports_missing_dependency(monkeypatch):
    import sys

    import voice_analyzer

    monkeypatch.setitem(sys.modules, "scipy", None)
    assert voice_analyzer.missing_dependencies() == ["scipy"]
    res = voice_analyzer.analyze_voice(make_wav(), "audio.wav")
    assert res["verdict"] == "error" and res["error_code"] == "feature_unavailable"


def test_voice_rejects_non_audio(client):
    r = client.post("/analyze/voice", files={"audio": ("x.wav", make_jpeg(), "audio/wav")})
    assert r.status_code == 415


def test_voice_decode_error_is_422(client, monkeypatch):
    import pipeline

    monkeypatch.setattr(
        pipeline, "analyze_voice", lambda b, n: {"verdict": "error", "details": "Traceback /x"}
    )
    r = client.post("/analyze/voice", files={"audio": ("x.wav", make_wav(), "audio/wav")})
    assert r.status_code == 422
    assert "Traceback" not in r.text


def test_video(client, fakes):
    r = client.post(
        "/analyze/video",
        files={"video": ("v.mp4", make_mp4_header(), "video/mp4")},
        data={"interval_sec": "1.5"},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["overall_verdict"] == "likely_authentic"
    assert body["timeline_image_base64"]
    assert body["suspicious_frames"][0]["image_base64"]
    assert "image_bytes" not in body["suspicious_frames"][0]
    assert fakes.args["video"][1] == 1.5
    # New analyzer keys pass through, plus the image-style risk fields.
    assert body["verdict"] == "likely_authentic"
    assert body["ai_score"] == 0.12 and body["aggregate_ai_score"] == 0.12
    assert body["scored_frames"] == 1 and body["scene_cuts"] == 0
    assert body["suspicious_segments"][0]["end_time"] == 2.0
    assert body["risk_level"] == "LOW" and body["risk_score"] == 0.12 and body["trust_score"] == 88
    # A second upload of the same file is served from the cache.
    again = client.post(
        "/analyze/video",
        files={"video": ("w.mp4", make_mp4_header(), "video/mp4")},
        data={"interval_sec": "1.5"},
    ).json()
    assert again["cached"] is True and again["filename"] == "w.mp4" and fakes.counts["video"] == 1


def test_video_without_aggregate_falls_back_to_mean(client, monkeypatch):
    import pipeline

    monkeypatch.setattr(
        pipeline,
        "analyze_video",
        lambda b, i: {"overall_verdict": "inconclusive", "average_ai_score": 0.6, "frame_scores": []},
    )
    body = client.post("/analyze/video", files={"video": ("v.mp4", make_mp4_header(), "video/mp4")}).json()
    assert body["verdict"] == "inconclusive" and body["ai_score"] == 0.6 and body["risk_level"] == "HIGH"


def test_video_interval_bounds(client):
    r = client.post(
        "/analyze/video",
        files={"video": ("v.mp4", make_mp4_header(), "video/mp4")},
        data={"interval_sec": "0"},
    )
    assert r.status_code == 422


def test_batch(client, fakes):
    files = [
        ("images", ("a.jpg", make_jpeg(color=(1, 1, 1)), "image/jpeg")),
        ("images", ("b.jpg", make_jpeg(color=(2, 2, 2)), "image/jpeg")),
        ("images", ("c.txt", b"not an image", "image/jpeg")),
    ]
    r = client.post("/analyze/batch", files=files, data={"claim": "c"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["total"] == 3
    assert body["results"][0]["authenticity"]["verdict"] == "likely_ai_generated"
    assert body["results"][1]["context"]["verdict"] == "inconsistent"
    assert body["results"][2]["error"]["code"] == "unsupported_media_type"


def test_batch_where_every_file_is_rejected(make_client, fakes):
    client = make_client(max_image_mb=0.1)
    bad = [("images", ("a.txt", b"not an image", "image/jpeg"))]
    r = client.post("/analyze/batch", files=bad)
    assert r.status_code == 415 and r.json()["error"]["code"] == "unsupported_media_type"
    big = make_jpeg(size=(800, 800)) + b"\x00" * 200_000
    mixed = [*bad, ("images", ("b.jpg", big, "image/jpeg"))]
    r = client.post("/analyze/batch", files=mixed)
    assert r.status_code == 413 and len(r.json()["error"]["details"]) == 2
    assert "authenticity" not in fakes.counts


def test_batch_file_limit(make_client, fakes):
    client = make_client(max_batch_files=2)
    files = [("images", (f"{i}.jpg", make_jpeg(), "image/jpeg")) for i in range(3)]
    r = client.post("/analyze/batch", files=files)
    assert r.status_code == 413
    assert r.json()["error"]["code"] == "too_many_files"


# ── certificate ──────────────────────────────────────────────


def test_certificate_reuses_pipeline(client, fakes):
    data = make_jpeg(color=(9, 9, 9))
    client.post("/analyze/image", files=jpg(data=data), data=FULL_FORM)
    r = client.post("/report/certificate", files=jpg('evil"\r\nX-Injected: 1.jpg', data), data=FULL_FORM)
    assert r.status_code == 200, r.text
    assert r.headers["content-type"] == "application/pdf"
    assert r.content.startswith(b"%PDF")
    disposition = r.headers["content-disposition"]
    assert disposition.startswith("attachment;") and "\r" not in disposition and "\n" not in disposition
    assert "x-injected" not in {k.lower() for k in r.headers}
    assert fakes.counts["authenticity"] == 1  # cached from /analyze/image


def test_certificate_with_unicode_inputs(client, fakes):
    r = client.post(
        "/report/certificate",
        files=jpg("صورة 😀.jpg"),
        data={"claim": "فيضان في تونس “today” — 😀", "claimed_location": "تونس"},
    )
    assert r.status_code == 200
    assert r.content.startswith(b"%PDF")


# ── auth and rate limit ──────────────────────────────────────


def test_api_key_auth(make_client, fakes):
    client = make_client(api_key="s3cret-key-123")
    assert client.get("/health").status_code == 200
    r = client.post("/analyze/image", files=jpg())
    assert r.status_code == 401 and r.json()["error"]["code"] == "unauthorized"
    assert client.post("/analyze/image", files=jpg(), headers={"X-API-Key": "wrong"}).status_code == 401
    assert (
        client.post("/analyze/image", files=jpg(), headers={"X-API-Key": "s3cret-key-123"}).status_code == 200
    )
    assert (
        client.post(
            "/analyze/image", files=jpg(), headers={"Authorization": "Bearer s3cret-key-123"}
        ).status_code
        == 200
    )
    assert client.get("/history").status_code == 401
    assert client.get("/history", headers={"X-API-Key": "s3cret-key-123"}).status_code == 200


def test_api_key_reads_can_be_public(make_client, fakes):
    client = make_client(api_key="k" * 16, api_key_protect_reads=False)
    assert client.get("/history").status_code == 200
    assert client.post("/analyze/fact-check", data={"claim": "x"}).status_code == 401


def test_rate_limit(make_client, fakes):
    client = make_client(rate_limit_per_minute=1, rate_limit_burst=2)
    codes = [client.post("/analyze/fact-check", data={"claim": f"c{i}"}).status_code for i in range(3)]
    assert codes == [200, 200, 429]
    r = client.post("/analyze/fact-check", data={"claim": "again"})
    assert r.status_code == 429
    assert int(r.headers["Retry-After"]) >= 1
    assert r.json()["error"]["code"] == "rate_limited"
    # Read endpoints are not rate limited.
    assert client.get("/health").status_code == 200


def test_cors_default_and_configured(make_client, fakes):
    client = make_client()
    r = client.get("/health", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in r.headers
    r = client.get("/health", headers={"Origin": "http://localhost:3000"})
    assert r.headers["access-control-allow-origin"] == "http://localhost:3000"

    client = make_client(allowed_origins=("https://app.example",))
    r = client.options(
        "/analyze/image", headers={"Origin": "https://app.example", "Access-Control-Request-Method": "POST"}
    )
    assert r.headers["access-control-allow-origin"] == "https://app.example"


# ── UI serving ───────────────────────────────────────────────


def test_ui_dir_is_the_next_export_only(tmp_path):
    import app as app_module

    assert app_module.find_ui_dir(str(tmp_path)) is None
    # The old static UI is gone and must not be served even if a copy lingers.
    (tmp_path / "frontend_v1").mkdir()
    (tmp_path / "frontend_v1" / "index.html").write_text("<html>v1</html>")
    assert app_module.find_ui_dir(str(tmp_path)) is None
    (tmp_path / "frontend" / "out").mkdir(parents=True)
    (tmp_path / "frontend" / "out" / "index.html").write_text("<html>next</html>")
    assert app_module.find_ui_dir(str(tmp_path)).endswith("out")


def test_root_redirects_to_docs_without_ui(make_client, fakes, monkeypatch):
    import app as app_module

    monkeypatch.setattr(app_module, "find_ui_dir", lambda base_dir=None: None)
    client = make_client()
    r = client.get("/", follow_redirects=False)
    assert r.headers["location"] == "/docs"


# ── certificate error shape ──────────────────────────────────


def _assert_error_shape(r, status, code=None):
    assert r.status_code == status, r.text
    assert r.headers["content-type"].startswith("application/json")
    err = r.json()["error"]
    assert set(err) >= {"code", "message", "request_id"} and err["request_id"]
    if code:
        assert err["code"] == code


def test_certificate_error_paths_use_standard_json(make_client, fakes, monkeypatch):
    import app as app_module
    import pipeline

    client = make_client(max_image_mb=0.1)
    _assert_error_shape(client.post("/report/certificate", data={"claim": "x"}), 422, "validation_error")
    _assert_error_shape(
        client.post("/report/certificate", files=jpg(data=b"plain text")), 415, "unsupported_media_type"
    )
    big = make_jpeg(size=(900, 900)) + b"\x00" * 200_000
    _assert_error_shape(client.post("/report/certificate", files=jpg(data=big)), 413, "payload_too_large")

    def broken(*a, **k):
        raise RuntimeError("font file /secret missing")

    monkeypatch.setattr(app_module, "generate_certificate", broken)
    r = client.post("/report/certificate", files=jpg())
    _assert_error_shape(r, 500, "certificate_failed")
    assert "/secret" not in r.text

    monkeypatch.setattr(app_module, "generate_certificate", lambda *a, **k: b"not a pdf")
    _assert_error_shape(client.post("/report/certificate", files=jpg()), 500, "certificate_failed")

    async def pipeline_boom(*a, **k):
        raise ValueError("db down")

    monkeypatch.setattr(pipeline, "run_image_pipeline", pipeline_boom)
    _assert_error_shape(client.post("/report/certificate", files=jpg()), 500, "analysis_failed")


def test_certificate_render_timeout_is_504(client, monkeypatch):
    import pipeline

    async def slow(*a, **k):
        raise pipeline.AxisTimeout("generate_certificate")

    monkeypatch.setattr(client.app.state.runtime, "run", slow)
    _assert_error_shape(client.post("/report/certificate", files=jpg()), 504, "timeout")


# ── 413 / 415 on every upload endpoint ───────────────────────

IMAGE_ENDPOINTS = [
    "/analyze/image",
    "/analyze/authenticity",
    "/analyze/context",
    "/analyze/geolocation",
    "/analyze/heatmap",
    "/report/certificate",
]


def _upload(path, data, ctype, name="f.bin"):
    if path == "/analyze/voice":
        return {"files": {"audio": (name, data, ctype)}}
    if path == "/analyze/video":
        return {"files": {"video": (name, data, ctype)}}
    if path == "/analyze/batch":
        return {"files": [("images", (name, data, ctype))]}
    return {"files": {"image": (name, data, ctype)}, "data": {"claim": "a claim"}}


@pytest.mark.parametrize("path", [*IMAGE_ENDPOINTS, "/analyze/batch", "/analyze/voice", "/analyze/video"])
def test_wrong_media_type_is_415(client, path):
    # Valid magic bytes of another kind, and a declared type that is not accepted.
    other = make_wav() if path != "/analyze/voice" else make_jpeg()
    r = client.post(path, **_upload(path, other, "application/octet-stream"))
    _assert_error_shape(r, 415, "unsupported_media_type")
    r = client.post(path, **_upload(path, make_jpeg(), "text/html"))
    _assert_error_shape(r, 415, "unsupported_media_type")


@pytest.mark.parametrize("path", [*IMAGE_ENDPOINTS, "/analyze/batch", "/analyze/voice", "/analyze/video"])
def test_oversized_upload_is_413(make_client, fakes, path):
    client = make_client(max_image_mb=0.1, max_audio_mb=0.1, max_video_mb=0.1)
    pad = b"\x00" * 200_000
    if path == "/analyze/voice":
        data, ctype = make_wav() + pad, "audio/wav"
    elif path == "/analyze/video":
        data, ctype = make_mp4_header() + pad, "video/mp4"
    else:
        data, ctype = make_jpeg() + pad, "image/jpeg"
    r = client.post(path, **_upload(path, data, ctype))
    _assert_error_shape(r, 413, "payload_too_large")
