import io
import os
import tempfile

import numpy as np
import pytest

sf = pytest.importorskip("soundfile")
pytest.importorskip("librosa")

import voice_analyzer as va  # noqa: E402

SR = 16000


def glottal(sr=SR, dur=3.0, f0=125.0, jitter=0.0, shimmer=0.0, noise=0.0, vibrato=0.0, seed=0):
    """Pulse train of damped resonances with controlled period/amplitude perturbation."""
    rng = np.random.default_rng(seed)
    n = int(sr * dur)
    y = np.zeros(n)
    pos = 0.0
    while True:
        T = sr / (f0 * (1 + vibrato * np.sin(2 * np.pi * 3 * pos / sr))) * (1 + jitter * rng.normal())
        A = 1 + shimmer * rng.normal()
        L = int(T)
        i = round(pos)
        if i + L >= n:
            break
        t = np.arange(L) / sr
        y[i : i + L] += A * np.exp(-t * 300) * np.sin(2 * np.pi * 700 * t)
        pos += T
    y += noise * rng.normal(size=n)
    return (0.3 * y / np.max(np.abs(y))).astype(np.float32)


def wav(y, sr=SR, fmt="WAV"):
    buf = io.BytesIO()
    sf.write(buf, y, sr, format=fmt)
    return buf.getvalue()


@pytest.mark.parametrize("jit, shim", [(0.01, 0.05), (0.02, 0.10)])
def test_jitter_shimmer_match_definition(jit, shim):
    feats = va._extract_features(glottal(jitter=jit, shimmer=shim, dur=4), SR)
    # iid relative perturbation with std s -> E|x_i - x_{i+1}| / mean = 2 s / sqrt(pi)
    assert feats["jitter_local"] == pytest.approx(2 * jit / np.sqrt(np.pi), rel=0.2)
    assert feats["shimmer_local"] == pytest.approx(2 * shim / np.sqrt(np.pi), rel=0.2)
    assert feats["jitter"] == feats["jitter_local"] and feats["shimmer"] == feats["shimmer_local"]


def test_perfectly_periodic_signal_has_tiny_jitter():
    feats = va._extract_features(glottal(f0=125.0), SR)  # 128-sample period, exact
    assert feats["jitter_local"] < 0.002
    assert feats["shimmer_local"] < 0.01


@pytest.mark.parametrize("snr_db", [5, 10, 20])
def test_hnr_tracks_snr(snr_db):
    rng = np.random.default_rng(1)
    t = np.arange(SR * 3) / SR
    h = np.sin(2 * np.pi * 150 * t)
    y = h + rng.normal(size=t.size) * np.sqrt(0.5 / 10 ** (snr_db / 10))
    feats = va._extract_features((0.15 * y).astype(np.float32), SR)
    assert feats["hnr_db"] == pytest.approx(snr_db, abs=1.5)


def test_silence_is_inconclusive_not_ai():
    res = va.analyze_voice(wav(np.zeros(SR * 3, np.float32)), "silence.wav")
    assert res["verdict"] == "inconclusive"
    assert res["ai_score"] == 0.5 and res["confidence"] == 0.0


def test_too_short_and_noise_are_inconclusive():
    assert va.analyze_voice(wav(glottal(dur=0.3)), "a.wav")["verdict"] == "inconclusive"
    rng = np.random.default_rng(0)
    assert (
        va.analyze_voice(wav((0.1 * rng.normal(size=SR * 2)).astype(np.float32)), "n.wav")["verdict"]
        == "inconclusive"
    )


def test_speechlike_signal_resampled_once_and_keys_present():
    y = glottal(sr=48000, dur=4, jitter=0.01, shimmer=0.05, vibrato=0.15, noise=0.01)
    res = va.analyze_voice(wav(y, 48000), "speech.wav")
    for key in (
        "ai_score",
        "verdict",
        "confidence",
        "flags",
        "evidence",
        "details",
        "features",
        "vad_analysis",
        "embedding_analysis",
        "interpretation",
        "model_used",
        "sample_rate",
    ):
        assert key in res
    assert res["sample_rate"] == 48000 and res["analysis_sample_rate"] == SR
    assert 0.0 < res["ai_score"] < 1.0
    f = res["features"]
    for key in ("pitch_cv", "rms_cv", "spectral_flatness", "jitter", "shimmer", "hnr_db"):
        assert f[key] is not None and np.isfinite(f[key])
    assert res["vad_analysis"]["available"] and res["vad_analysis"]["has_voice"]
    assert "_voiced_mask" not in f


def test_monotone_flat_signal_scores_higher_than_expressive_one():
    flat = va.analyze_voice(wav(glottal(dur=4, noise=0.0005)), "flat.wav")
    lively = va.analyze_voice(
        wav(glottal(dur=4, jitter=0.01, shimmer=0.06, vibrato=0.2, noise=0.02)), "lively.wav"
    )
    assert flat["ai_score"] > lively["ai_score"]


def test_stereo_flac_and_int_pcm():
    y = glottal(sr=22050, dur=2)
    assert va.analyze_voice(wav(np.stack([y, y], 1), 22050, "FLAC"), "a.flac")["verdict"] != "error"
    buf = io.BytesIO()
    sf.write(buf, (y * 32767).astype(np.int16), 22050, format="WAV", subtype="PCM_16")
    assert va.analyze_voice(buf.getvalue(), "a.wav")["verdict"] != "error"


def test_nan_samples_are_cleaned():
    y = glottal(dur=2)
    y[::97] = np.nan
    res = va.analyze_voice(wav(y, fmt="WAV"), "nan.wav")
    assert res["verdict"] != "error"


def test_corrupt_and_empty_files_report_error_without_leaking_temp_files():
    before = {f for f in os.listdir(tempfile.gettempdir()) if f.startswith("tc_audio_")}
    for payload in (b"", b"not audio at all", b"ID3\x03\x00" + b"\x00" * 100):
        res = va.analyze_voice(payload, "x.mp3")
        assert res["verdict"] == "error" and res["ai_score"] is None
    after = {f for f in os.listdir(tempfile.gettempdir()) if f.startswith("tc_audio_")}
    assert after <= before


def test_score_model_is_bounded():
    extreme = {
        "voiced_duration_sec": 10,
        "pitch_cv": 0.0,
        "jitter_local": 0.0,
        "shimmer_local": 0.0,
        "hnr_db": 60,
        "rms_cv": 0.0,
        "noise_stationarity": 0.0,
        "digital_silence_ratio": 1.0,
    }
    res = va._compute_ai_score(extreme)
    assert res["verdict"] == "likely_ai_generated"
    assert res["ai_score"] <= round(va.sigmoid(va.MAX_LOGIT), 4)
    natural = {
        "voiced_duration_sec": 10,
        "pitch_cv": 0.25,
        "jitter_local": 0.012,
        "shimmer_local": 0.08,
        "hnr_db": 12,
        "rms_cv": 1.0,
        "noise_stationarity": 0.3,
        "digital_silence_ratio": 0.0,
    }
    assert va._compute_ai_score(natural)["verdict"] == "likely_authentic"
    # missing VAD/embedding results must not add evidence
    assert va._compute_ai_score(natural, {}, {})["ai_score"] == va._compute_ai_score(natural)["ai_score"]
