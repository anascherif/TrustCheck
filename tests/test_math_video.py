import io
import os
import tempfile

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

import video_analyzer as vid  # noqa: E402


def _write_video(path, n_frames=100, fps=25, size=(160, 120), shots=None):
    """shots: list of (start_frame, seed); each shot is a different random still."""
    w, h = size
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        pytest.skip("no mp4 encoder available")
    shots = shots or [(0, 0)]
    stills = {}
    for i in range(n_frames):
        seed = [s for start, s in shots if start <= i][-1]
        if seed not in stills:
            rng = np.random.default_rng(seed)
            img = (rng.random((h, w, 3)) * (255 if seed % 2 else 110)).astype(np.uint8)
            stills[seed] = img
        writer.write(stills[seed])
    writer.release()
    return path.read_bytes()


@pytest.fixture(scope="module")
def two_shot_video(tmp_path_factory):
    path = tmp_path_factory.mktemp("vid") / "clip.mp4"
    # shot A (dark) 0-52, shot B (bright) 53-109, shot A again 110-149
    return _write_video(path, n_frames=150, shots=[(0, 0), (53, 1), (110, 2)])


def _brightness_analyzer(jpeg):
    from PIL import Image

    m = np.asarray(Image.open(io.BytesIO(jpeg))).mean() / 255.0
    return {"verdict": "x", "ai_probability": 0.9 if m > 0.3 else 0.1}


def test_target_times_cover_whole_clip():
    t = vid._target_times(600.0, 2.0, 20)
    assert len(t) == 20 and t[0] == 0.0 and t[-1] == pytest.approx(600.0)
    assert vid._target_times(9.96, 2.0, 20) == [0.0, 2.0, 4.0, 6.0, 8.0]
    assert vid._target_times(10.0, 2.0, 20)[-1] == pytest.approx(10.0)
    assert vid._target_times(0.0, 2.0, 20) == [0.0]


def test_sampling_adds_scene_cuts(two_shot_video):
    samples = [(round(t, 2), r) for t, _, r in vid._iter_sampled_frames(two_shot_video, 2.0, 20)]
    times = [t for t, _ in samples]
    assert times == sorted(times)
    cuts = [t for t, r in samples if r == "scene_cut"]
    assert any(2.1 <= t <= 2.7 for t in cuts)  # shot B starts at 2.12 s
    assert any(4.4 <= t <= 5.0 for t in cuts)  # shot C starts at 4.40 s


def test_extract_frames_compat(two_shot_video):
    frames = vid.extract_frames(two_shot_video, 2.0, 3)
    assert len(frames) == 3
    assert all(isinstance(f, np.ndarray) and f.ndim == 3 for _, f in frames)


def test_analyze_video_detects_segment_and_keeps_keys(two_shot_video):
    res = vid.analyze_video(two_shot_video, 1.0, frame_analyzer=_brightness_analyzer)
    for key in (
        "overall_verdict",
        "average_ai_score",
        "details",
        "frame_scores",
        "timeline_image_bytes",
        "suspicious_frames",
        "total_frames",
        "sha256",
        "verdict",
        "ai_score",
        "suspicious_segments",
    ):
        assert key in res
    assert res["timeline_image_bytes"].startswith(b"\x89PNG")
    assert res["suspicious_segments"], res["frame_scores"]
    seg = res["suspicious_segments"][0]
    assert 1.9 <= seg["start_time"] <= 2.7 and seg["end_time"] < 4.5
    assert res["overall_verdict"] == "likely_ai_generated"  # the bright shot covers > 20% of samples
    assert all(f["image_bytes"].startswith(b"\xff\xd8") for f in res["suspicious_frames"])


def test_failed_frames_are_excluded_not_zero(two_shot_video):
    calls = {"n": 0}

    def flaky(jpeg):
        calls["n"] += 1
        if calls["n"] % 2:
            raise RuntimeError("detector down")
        return {"verdict": "likely_ai_generated", "ai_probability": 0.95}

    res = vid.analyze_video(two_shot_video, 1.0, frame_analyzer=flaky)
    scored = [f["ai_score"] for f in res["frame_scores"] if f["ai_score"] is not None]
    assert scored and all(s == pytest.approx(0.95) for s in scored)
    assert res["average_ai_score"] == pytest.approx(0.95)
    assert res["overall_verdict"] == "likely_ai_generated"


def test_unscorable_video_is_inconclusive(two_shot_video):
    res = vid.analyze_video(
        two_shot_video, 2.0, frame_analyzer=lambda j: {"verdict": "inconclusive", "confidence": 0.0}
    )
    assert res["overall_verdict"] == "inconclusive" and res["ai_score"] is None


def test_garbage_input_returns_error_and_no_temp_leak():
    before = {f for f in os.listdir(tempfile.gettempdir()) if f.startswith("tc_video_")}
    for payload in (b"", b"not a video", b"\x00\x00\x00\x18ftypisom" + b"\x00" * 64):
        res = vid.analyze_video(payload, 2.0, frame_analyzer=_brightness_analyzer)
        assert res["overall_verdict"] == "error" and res["total_frames"] == 0
    after = {f for f in os.listdir(tempfile.gettempdir()) if f.startswith("tc_video_")}
    assert after <= before


def test_aggregate_scores_math():
    agg = vid.aggregate_scores([0.1, 0.1, 0.95, 0.1, 0.1])  # single-frame glitch
    assert agg["overall_verdict"] == "likely_authentic" and agg["segments"] == []
    agg = vid.aggregate_scores([0.1] * 6 + [0.9, 0.92, 0.88] + [0.1] * 3)
    assert agg["segments"] == [[6, 8]] and agg["overall_verdict"] == "likely_ai_generated"
    agg = vid.aggregate_scores([None, 0.8, None, 0.8, 0.8])
    assert agg["smoothed"][0] is None and agg["aggregate_ai_score"] == pytest.approx(0.8)
    assert vid.aggregate_scores([None, None])["overall_verdict"] == "inconclusive"


def test_large_frames_are_downscaled():
    big = np.zeros((2160, 3840, 3), np.uint8)
    small = vid._downscale(big)
    assert max(small.shape[:2]) == 1920 and small.shape[1] / small.shape[0] == pytest.approx(16 / 9, rel=0.01)


# ── cost control: no vision LLM per frame by default ─────────


def test_default_frames_use_math_detectors_only(two_shot_video, monkeypatch):
    import authenticity

    monkeypatch.delenv("TRUSTCHECK_VIDEO_USE_LLM", raising=False)

    def no_llm(*a, **k):
        raise AssertionError("the vision LLM must not run per frame by default")

    monkeypatch.setattr(authenticity, "route_vision", no_llm)
    calls = {"n": 0}

    def math(jpeg):
        calls["n"] += 1
        return {
            "signals": [{"name": "hf_classifier", "probability": 0.2, "weight": 1.0, "available": True}],
            "fused_ai_probability": 0.2,
        }

    monkeypatch.setattr(authenticity, "_try_vae_analysis", math)
    res = vid.analyze_video(two_shot_video, 2.0, max_frames=3)
    assert res["frame_detectors"] == "math"
    assert calls["n"] == res["scored_frames"] == 3
    assert vid.default_frame_analyzer()[0] is authenticity.analyze_image_math_only


def test_llm_per_frame_is_opt_in(monkeypatch):
    import authenticity

    monkeypatch.setenv("TRUSTCHECK_VIDEO_USE_LLM", "1")
    assert vid.default_frame_analyzer() == (authenticity.analyze_image_authenticity, "math+llm")


def test_max_frames_is_capped(two_shot_video, monkeypatch):
    monkeypatch.setenv("TRUSTCHECK_VIDEO_MAX_FRAMES", "100000")
    res = vid.analyze_video(two_shot_video, 0.01, frame_analyzer=_brightness_analyzer)
    assert res["max_frames"] == vid.MAX_FRAMES_HARD_CAP
    assert res["total_frames"] <= vid.MAX_FRAMES_HARD_CAP
