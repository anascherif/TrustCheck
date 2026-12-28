"""
Voice / audio authenticity analysis (acoustic forensics for synthetic speech).

Pipeline
--------
1. Decode once (soundfile from memory; librosa/audioread through a temporary
   file only for formats soundfile cannot read), mix to mono, drop NaN/inf,
   remove DC, keep at most ``MAX_SECONDS``, resample once to 16 kHz.
2. One STFT (512-point, 10 ms hop) feeds energy, spectral flatness, spectral
   entropy and MFCCs. One pYIN pass (60-500 Hz) gives F0 and voicing.
3. Pitch-synchronous perturbation measures on voiced runs:

   Peaks are picked one glottal cycle at a time (search window 0.75T..1.25T
   after the previous peak, T = 1/F0 from pYIN), giving periods T_i and peak
   amplitudes A_i. Following the standard (Praat) definitions, computed only
   between consecutive cycles of the same voiced run and skipping pairs whose
   period ratio exceeds 1.3:

       jitter (local)  = mean_i |T_i - T_{i+1}| / mean_i T_i
       shimmer (local) = mean_i |A_i - A_{i+1}| / mean_i A_i
       shimmer (dB)    = mean_i |20 log10(A_{i+1} / A_i)|

   The previous code divided frame-to-frame F0 differences by mean F0 across
   all voiced frames, which mixes frames from different words and measures
   pitch-track smoothness rather than jitter. Shimmer was not computed.
4. HNR per voiced frame (Boersma 1993): with r the window-corrected
   normalised autocorrelation at the pitch-period peak, HNR = 10 log10(r / (1 - r));
   we report the median over voiced frames. The previous value was taken from
   the autocorrelation of the whole file, including silence.
5. Scoring: a bounded logistic evidence model,

       logit P(synthetic) = sum_i w_i * clip(s_i * (x_i - c_i) / d_i, -2, 2),

   with s_i = +1 when larger values point to synthesis. The total is clipped
   to [-3, 3] (P in [0.05, 0.95]). Features that could not be measured simply
   drop out. No speech -> "inconclusive" instead of "AI" (the old scorer
   called every silent or near-silent file synthetic because digital silence
   was treated as a smoking gun and a missing VAD result as "no voice").

The centres c_i and widths d_i in ``FEATURE_MODEL`` are literature-informed
priors (typical healthy-voice jitter < 1%, shimmer 3-6%, HNR around 20 dB,
F0 coefficient of variation 0.1-0.3), not values fitted on a labelled
corpus. They are module constants so they can be refitted.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import logging
import os
import tempfile
import threading
from typing import Any

import numpy as np

from forensics_math import env_float, finite_or_none, sigmoid

logger = logging.getLogger("trustcheck.voice")

TARGET_SR = 16000
N_FFT = 512
HOP = 160  # 10 ms
FMIN, FMAX = 60.0, 500.0
MIN_VOICED_SEC = 1.0
MAX_LOGIT = 3.0
PERIOD_FACTOR = 1.3

# (feature, centre, width, higher_is_ai, weight, flag_text, evidence_text)
FEATURE_MODEL: list[tuple[str, float, float, bool, float, str, str]] = [
    (
        "pitch_cv",
        0.10,
        0.03,
        False,
        0.8,
        "Low pitch variability (monotone prosody, CV={v:.3f})",
        "Natural prosodic variation (CV={v:.3f})",
    ),
    (
        "jitter_local",
        0.005,
        0.0025,
        False,
        0.4,
        "Unusually regular glottal periods (jitter={v:.2%})",
        "Natural cycle-to-cycle jitter ({v:.2%})",
    ),
    (
        "shimmer_local",
        0.04,
        0.015,
        False,
        0.4,
        "Unusually stable cycle amplitudes (shimmer={v:.2%})",
        "Natural amplitude shimmer ({v:.2%})",
    ),
    (
        "hnr_db",
        20.0,
        3.0,
        True,
        0.4,
        "Unnaturally clean harmonic signal (HNR={v:.1f} dB)",
        "Natural breath/noise component (HNR={v:.1f} dB)",
    ),
    (
        "rms_cv",
        0.45,
        0.12,
        False,
        0.5,
        "Flat energy envelope (CV={v:.2f})",
        "Natural loudness dynamics (CV={v:.2f})",
    ),
    (
        "noise_stationarity",
        0.05,
        0.03,
        False,
        0.4,
        "Perfectly stationary noise floor (CV={v:.3f})",
        "Fluctuating room/background noise (CV={v:.3f})",
    ),
    (
        "digital_silence_ratio",
        0.05,
        0.03,
        True,
        0.7,
        "Exact digital silence between speech ({v:.0%} of frames)",
        "No digital-zero gaps between speech",
    ),
    (
        "embedding_similarity",
        0.95,
        0.02,
        True,
        0.5,
        "Speaker embedding is unusually constant (cos={v:.3f})",
        "Natural speaker-embedding variation (cos={v:.3f})",
    ),
]


def _module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


# librosa (STFT, pYIN, MFCC, resampling) and scipy (Welch PSD) are required
# for voice analysis but live in requirements-ml.txt, so a slim API install
# runs without them and reports the feature as unavailable.
REQUIRED_MODULES = ("librosa", "scipy")


def missing_dependencies() -> list[str]:
    """Required voice-analysis packages that are not installed."""
    return [name for name in REQUIRED_MODULES if not _module_available(name)]


# Optional heavy models are detected without importing them at start-up.
PYANNOTE_AVAILABLE = _module_available("pyannote.audio")
RESEMBLYZER_AVAILABLE = _module_available("resemblyzer")

_model_lock = threading.Lock()
_pyannote_vad_cache = None
_encoder_cache = None


def _get_pyannote_vad():
    """Optional pyannote VAD pipeline (needs TRUSTCHECK_PYANNOTE=1 and an HF token)."""
    global _pyannote_vad_cache
    if _pyannote_vad_cache is not None or not PYANNOTE_AVAILABLE:
        return _pyannote_vad_cache
    if os.getenv("TRUSTCHECK_PYANNOTE", "").lower() not in ("1", "true", "yes"):
        return None
    with _model_lock:
        if _pyannote_vad_cache is None:
            try:
                from pyannote.audio import Pipeline

                token = os.getenv("HF_API_KEY") or os.getenv("HF_TOKEN")
                _pyannote_vad_cache = Pipeline.from_pretrained(
                    "pyannote/voice-activity-detection", use_auth_token=token
                )
            except Exception as exc:
                logger.warning("pyannote VAD unavailable: %s", exc)
    return _pyannote_vad_cache


def _get_voice_encoder():
    """Optional Resemblyzer speaker encoder."""
    global _encoder_cache
    if _encoder_cache is not None or not RESEMBLYZER_AVAILABLE:
        return _encoder_cache
    with _model_lock:
        if _encoder_cache is None:
            try:
                from resemblyzer import VoiceEncoder

                _encoder_cache = VoiceEncoder(device="cpu")
            except Exception as exc:
                logger.warning("Resemblyzer unavailable: %s", exc)
    return _encoder_cache


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def _max_seconds() -> float:
    return max(1.0, env_float("TRUSTCHECK_VOICE_MAX_SECONDS", 60.0))


def _decode(audio_bytes: bytes, original_filename: str) -> tuple[np.ndarray, int]:
    """Decode to mono float32 at the native rate, at most MAX_SECONDS long."""
    if not audio_bytes:
        raise RuntimeError("Could not decode audio: empty file")
    max_s = _max_seconds()
    try:
        import soundfile as sf

        with sf.SoundFile(io.BytesIO(audio_bytes)) as f:
            sr = int(f.samplerate)
            frames = f.frames if f.frames and f.frames > 0 else -1
            n = int(min(frames, max_s * sr)) if frames > 0 else int(max_s * sr)
            data = f.read(frames=n, dtype="float32", always_2d=True)
        return data.mean(axis=1), sr
    except Exception as exc:
        logger.debug("soundfile could not decode, trying audioread: %s", exc)

    # MP3/M4A/AAC/... need ffmpeg via audioread, which only reads from a path.
    ext = os.path.splitext(original_filename or "")[1][:10] or ".tmp"
    fd, path = tempfile.mkstemp(suffix=ext, prefix="tc_audio_")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(audio_bytes)
        import librosa

        y, loaded_sr = librosa.load(path, sr=None, mono=True, duration=max_s)
        return np.asarray(y, dtype=np.float32), int(loaded_sr)
    except Exception as exc:
        raise RuntimeError(f"Could not decode audio: {exc}") from exc
    finally:
        with contextlib.suppress(OSError):
            os.remove(path)


def _load_audio(audio_bytes: bytes, original_filename: str = "audio.tmp"):
    """
    Decode, clean and resample. Returns (y_16k, 16000, native_sr, y_native).
    """
    y, sr = _decode(audio_bytes, original_filename)
    y = np.nan_to_num(np.asarray(y, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if y.size == 0 or sr <= 0:
        raise RuntimeError("Could not decode audio: no samples")
    peak = float(np.max(np.abs(y)))
    if peak > 1.0:  # integer PCM decoded without scaling, or clipped floats
        y = y / peak
    if y.size:
        y = y - float(np.mean(y))
    native = y
    if sr != TARGET_SR:
        import librosa

        y = librosa.resample(y, orig_sr=sr, target_sr=TARGET_SR).astype(np.float32)
    return y, TARGET_SR, sr, native


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) index pairs of consecutive True values."""
    if mask.size == 0:
        return []
    m = np.concatenate([[False], mask.astype(bool), [False]])
    d = np.diff(m.astype(np.int8))
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1)
    return list(zip(starts.tolist(), ends.tolist(), strict=False))


def pitch_synchronous_perturbation(
    y: np.ndarray, sr: int, f0: np.ndarray, voiced: np.ndarray, hop: int = HOP
) -> dict[str, float | None]:
    """
    Local jitter and shimmer from cycle-by-cycle peak picking (see module doc).
    ``f0`` and ``voiced`` are per-frame, frame k centred at sample k * hop.
    """
    good = voiced & np.isfinite(f0) & (f0 > 0)
    sum_dT = sum_T = sum_dA = sum_A = sum_dB = 0.0
    n_dT = n_T = n_dA = n_A = 0
    t_min, t_max = 1.0 / FMAX, 1.0 / FMIN

    for a, b in _runs(good):
        if b - a < 3:
            continue
        s = max(0, a * hop - hop // 2)
        e = min(len(y), (b - 1) * hop + hop // 2)
        seg = y[s:e]
        if seg.size < 4:
            continue
        sign = 1.0 if seg.max() >= -seg.min() else -1.0
        T0 = int(sr / f0[a])
        if T0 < 2 or s + T0 >= e:
            continue
        p = s + int(np.argmax(sign * y[s : s + T0]))
        peaks = [p]
        while True:
            k = min(b - 1, max(a, round(p / hop)))
            T = sr / float(f0[k])
            lo, hi = p + int(0.75 * T), p + int(1.25 * T) + 1
            if hi > e or lo <= p:
                break
            p = lo + int(np.argmax(sign * y[lo:hi]))
            peaks.append(p)
        if len(peaks) < 4:
            continue
        pk = np.asarray(peaks)
        # parabolic interpolation of each peak: removes the +-0.5 sample
        # quantisation that otherwise puts a floor of ~0.5% under jitter
        left = sign * y[np.clip(pk - 1, 0, len(y) - 1)]
        mid = sign * y[pk]
        right = sign * y[np.clip(pk + 1, 0, len(y) - 1)]
        denom = left - 2.0 * mid + right
        delta = np.where(np.abs(denom) > 1e-12, 0.5 * (left - right) / np.where(denom == 0, 1, denom), 0.0)
        delta = np.clip(delta, -0.5, 0.5)
        periods = np.diff(pk + delta) / float(sr)
        amps = mid - 0.25 * (left - right) * delta
        ok_T = (periods >= t_min) & (periods <= t_max)
        sum_T += float(periods[ok_T].sum())
        n_T += int(ok_T.sum())
        # consecutive period pairs, both plausible and within the period factor
        t1, t2 = periods[:-1], periods[1:]
        pair = ok_T[:-1] & ok_T[1:] & (np.maximum(t1, t2) / np.minimum(t1, t2) <= PERIOD_FACTOR)
        sum_dT += float(np.abs(t1 - t2)[pair].sum())
        n_dT += int(pair.sum())

        ok_A = amps > 1e-6
        sum_A += float(amps[ok_A].sum())
        n_A += int(ok_A.sum())
        a1, a2 = amps[:-1], amps[1:]
        apair = ok_A[:-1] & ok_A[1:]
        sum_dA += float(np.abs(a1 - a2)[apair].sum())
        sum_dB += float(np.abs(20.0 * np.log10(a2[apair] / a1[apair])).sum())
        n_dA += int(apair.sum())

    out: dict[str, float | None] = {
        "jitter_local": None,
        "shimmer_local": None,
        "shimmer_db": None,
        "n_cycles": n_T,
    }
    if n_dT >= 10 and n_T and sum_T > 0:
        out["jitter_local"] = (sum_dT / n_dT) / (sum_T / n_T)
    if n_dA >= 10 and n_A and sum_A > 0:
        out["shimmer_local"] = (sum_dA / n_dA) / (sum_A / n_A)
        out["shimmer_db"] = sum_dB / n_dA
    return out


def harmonics_to_noise(
    y: np.ndarray, sr: int, f0: np.ndarray, voiced: np.ndarray, hop: int = HOP, max_frames: int = 300
) -> float | None:
    """Median frame HNR (dB) over voiced frames, Boersma's autocorrelation method."""
    idx = np.flatnonzero(voiced & np.isfinite(f0))
    if idx.size < 5:
        return None
    if idx.size > max_frames:
        idx = idx[np.linspace(0, idx.size - 1, max_frames).astype(int)]
    L = int(3 * sr / FMIN)  # three periods of the lowest pitch
    half = L // 2
    starts = idx * hop - half
    keep = (starts >= 0) & (starts + L <= len(y))
    starts = starts[keep]
    if starts.size < 5:
        return None
    frames = np.stack([y[s : s + L] for s in starts]).astype(np.float64)
    frames -= frames.mean(axis=1, keepdims=True)
    w = np.hanning(L)
    nfft = 1 << int(np.ceil(np.log2(2 * L)))
    ac = np.fft.irfft(np.abs(np.fft.rfft(frames * w, nfft)) ** 2, nfft)[:, :L]
    acw = np.fft.irfft(np.abs(np.fft.rfft(w, nfft)) ** 2, nfft)[:L]
    energy = ac[:, :1]
    valid = energy[:, 0] > 1e-12
    if valid.sum() < 5:
        return None
    r = (ac[valid] / energy[valid]) / (acw / acw[0])
    lo, hi = int(sr / FMAX), min(L - 1, int(sr / FMIN))
    rmax = np.clip(r[:, lo:hi].max(axis=1), 1e-6, 1 - 1e-6)
    return float(np.median(10.0 * np.log10(rmax / (1.0 - rmax))))


def _effective_bandwidth(y_native: np.ndarray, sr: int) -> float | None:
    """Frequency below which 99.9% of the spectral energy lies (native rate)."""
    if y_native.size < 2048:
        return None
    try:
        from scipy.signal import welch

        f, pxx = welch(y_native[: sr * 30], fs=sr, nperseg=2048)
        c = np.cumsum(pxx)
        if c[-1] <= 0:
            return None
        return float(f[min(len(f) - 1, int(np.searchsorted(c, 0.999 * c[-1])))])
    except Exception:
        return None


def _extract_features(
    y: np.ndarray, sr: int, librosa=None, y_native: np.ndarray | None = None, native_sr: int | None = None
) -> dict[str, Any]:
    """All acoustic features from one STFT and one pYIN pass."""
    if librosa is None:
        import librosa
    feats: dict[str, Any] = {"duration_sec": round(float(len(y) / sr), 2)}

    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP))
    rms = librosa.feature.rms(S=S, frame_length=N_FFT)[0]
    n_frames = rms.shape[0]

    peak_rms = float(rms.max()) if n_frames else 0.0
    active = rms > max(peak_rms * 10 ** (-40 / 20), 1e-4)  # within 40 dB of the peak
    digital_zero = rms < 1e-5  # below -100 dBFS
    feats["min_rms_db"] = round(float(20 * np.log10(float(rms.min()) + 1e-12)), 2) if n_frames else None
    feats["rms_cv"] = round(float(np.std(rms) / (np.mean(rms) + 1e-9)), 4) if n_frames else None
    feats["speech_ratio"] = round(float(active.mean()), 4) if n_frames else 0.0

    f0 = np.full(n_frames, np.nan)
    voiced = np.zeros(n_frames, dtype=bool)
    if active.sum() >= 10:
        try:
            f0_, voiced_, _ = librosa.pyin(y, fmin=FMIN, fmax=FMAX, sr=sr, frame_length=1024, hop_length=HOP)
            m = min(n_frames, len(f0_))
            f0[:m], voiced[:m] = f0_[:m], voiced_[:m]
        except Exception as exc:
            logger.debug("pYIN failed: %s", exc)
    voiced &= np.isfinite(f0) & active
    feats["voiced_duration_sec"] = round(float(voiced.sum() * HOP / sr), 2)

    vf0 = f0[voiced]
    if vf0.size > 10:
        feats["pitch_cv"] = round(float(np.std(vf0) / np.mean(vf0)), 4)
        feats["pitch_median_hz"] = round(float(np.median(vf0)), 1)
        feats["pitch_std_semitones"] = round(float(np.std(12 * np.log2(vf0 / np.median(vf0)))), 3)
    else:
        feats["pitch_cv"] = None

    pert = pitch_synchronous_perturbation(y, sr, f0, voiced)
    feats["jitter_local"] = None if pert["jitter_local"] is None else round(pert["jitter_local"], 6)
    feats["shimmer_local"] = None if pert["shimmer_local"] is None else round(pert["shimmer_local"], 6)
    feats["shimmer_db"] = None if pert["shimmer_db"] is None else round(pert["shimmer_db"], 4)
    feats["glottal_cycles"] = pert["n_cycles"]
    # aliases read by the web client
    feats["jitter"] = feats["jitter_local"]
    feats["shimmer"] = feats["shimmer_local"]

    hnr = harmonics_to_noise(y, sr, f0, voiced)
    feats["hnr_db"] = None if hnr is None else round(hnr, 2)

    if active.sum() >= 5:
        Sa = S[:, active[: S.shape[1]]]
        feats["spectral_flatness"] = round(float(librosa.feature.spectral_flatness(S=Sa).mean()), 6)
        P = Sa**2
        p = P / (P.sum(axis=0, keepdims=True) + 1e-20)
        ent = -(p * np.log(p + 1e-20)).sum(axis=0) / np.log(p.shape[0])
        feats["spectral_entropy"] = round(float(ent.mean()), 6)
        mel = librosa.feature.melspectrogram(S=P, sr=sr, n_mels=40)
        mfcc = librosa.feature.mfcc(S=librosa.power_to_db(mel), n_mfcc=13)
        feats["mfcc_variability"] = round(float(np.std(mfcc, axis=1).mean()), 4)
    else:
        feats["spectral_flatness"] = feats["spectral_entropy"] = feats["mfcc_variability"] = None

    quiet = (~active) & (~digital_zero)
    if quiet.sum() > 10:
        q = rms[quiet]
        feats["noise_stationarity"] = round(float(np.std(q) / (np.mean(q) + 1e-12)), 4)
    else:
        feats["noise_stationarity"] = None
    feats["digital_silence_ratio"] = round(float(digital_zero.mean()), 4) if n_frames else None

    if y_native is not None and native_sr:
        bw = _effective_bandwidth(y_native, native_sr)
        feats["effective_bandwidth_hz"] = None if bw is None else round(bw, 1)
        feats["native_sample_rate"] = int(native_sr)

    feats["_voiced_mask"] = voiced  # internal, removed before returning
    return feats


# ---------------------------------------------------------------------------
# Voice activity and speaker embeddings
# ---------------------------------------------------------------------------


def _detect_voice_segments(y: np.ndarray, sr: int, voiced: np.ndarray | None = None) -> dict[str, Any]:
    """Speech segments from pYIN voicing (or pyannote when enabled)."""
    result: dict[str, Any] = {
        "available": False,
        "method": None,
        "has_voice": False,
        "voice_percentage": 0.0,
        "num_speech_segments": 0,
        "speech_gaps": 0,
        "unnatural_silence": False,
        "segments": [],
    }
    total = len(y) / float(sr) if sr else 0.0
    segments: list[dict[str, float]] = []

    vad = _get_pyannote_vad()
    if vad is not None:
        try:
            import torch

            out = vad({"waveform": torch.from_numpy(y[None, :].copy()), "sample_rate": sr})
            for seg in out.get_timeline().support():
                segments.append({"start": float(seg.start), "end": float(seg.end)})
            result["method"] = "pyannote"
        except Exception as exc:
            logger.debug("pyannote VAD failed: %s", exc)
            segments = []
    if result["method"] is None and voiced is not None:
        # merge voiced runs separated by < 150 ms into speech segments
        for a, b in _runs(voiced):
            start, end = a * HOP / sr, b * HOP / sr
            if segments and start - segments[-1]["end"] < 0.15:
                segments[-1]["end"] = end
            else:
                segments.append({"start": start, "end": end})
        segments = [s for s in segments if s["end"] - s["start"] >= 0.05]
        result["method"] = "pyin_voicing"
    if result["method"] is None:
        return result

    speech = sum(s["end"] - s["start"] for s in segments)
    gaps = [segments[i + 1]["start"] - segments[i]["end"] for i in range(len(segments) - 1)]
    result.update(
        {
            "available": True,
            "voice_percentage": round(100.0 * speech / total, 2) if total > 0 else 0.0,
            "num_speech_segments": len(segments),
            "speech_gaps": int(sum(1 for g in gaps if g > 0.3)),
            "segments": [
                {
                    "start": round(s["start"], 3),
                    "end": round(s["end"], 3),
                    "duration": round(s["end"] - s["start"], 3),
                }
                for s in segments[:100]
            ],
        }
    )
    result["has_voice"] = speech >= MIN_VOICED_SEC
    if len(gaps) >= 4:
        g = np.asarray(gaps)
        # pauses of near-identical length are typical of concatenative/TTS output
        result["pause_cv"] = round(float(np.std(g) / (np.mean(g) + 1e-9)), 3)
        result["unnatural_silence"] = bool(result["pause_cv"] < 0.15)
    return result


def _empty_embedding() -> dict[str, Any]:
    return {
        "embedding_available": False,
        "voice_stability": 0.0,
        "embedding_variance": 0.0,
        "embedding_similarity": None,
        "is_likely_deepfake": False,
        "deepfake_confidence": 0.0,
    }


def _analyze_speaker_embedding(y: np.ndarray, sr: int) -> dict[str, Any]:
    """Consistency of Resemblyzer embeddings across 2 s chunks (optional)."""
    result = _empty_embedding()
    encoder = _get_voice_encoder()
    if encoder is None:
        return result
    try:
        from resemblyzer import preprocess_wav

        wav = preprocess_wav(y, source_sr=sr)
        chunk = 2 * 16000
        chunks = [wav[i : i + chunk] for i in range(0, len(wav), chunk) if len(wav[i : i + chunk]) > 16000]
        if len(chunks) < 2:
            return result
        with _model_lock:
            emb = np.stack([encoder.embed_utterance(c) for c in chunks])
        emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9)
        cos = np.sum(emb[:-1] * emb[1:], axis=1)
        sim = float(np.mean(cos))
        p = sigmoid((sim - 0.95) / 0.02)
        result.update(
            {
                "embedding_available": True,
                "embedding_variance": round(float(np.mean(np.std(emb, axis=0))), 4),
                "voice_stability": round(float(np.mean(np.linalg.norm(emb[:-1] - emb[1:], axis=1))), 4),
                "embedding_similarity": round(sim, 4),
                "is_likely_deepfake": bool(p >= 0.7),
                "deepfake_confidence": round(p, 3),
            }
        )
    except Exception as exc:
        logger.debug("Resemblyzer error: %s", exc)
    return result


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def _compute_ai_score(
    features: dict[str, Any],
    vad_results: dict[str, Any] | None = None,
    embedding_results: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Bounded logistic evidence model (see module doc)."""
    vad_results = vad_results or {}
    embedding_results = embedding_results or {}
    flags: list[str] = []
    evidence: list[str] = []
    contributions: dict[str, float] = {}

    voiced_sec = finite_or_none(features.get("voiced_duration_sec")) or 0.0
    if voiced_sec < MIN_VOICED_SEC:
        return {
            "ai_score": 0.5,
            "verdict": "inconclusive",
            "confidence": 0.0,
            "flags": [],
            "evidence": [
                f"Only {voiced_sec:.1f} s of voiced speech; at least "
                f"{MIN_VOICED_SEC:.0f} s is needed for a voice assessment."
            ],
            "feature_contributions": {},
            "insufficient_speech": True,
        }

    values = dict(features)
    values["embedding_similarity"] = (
        embedding_results.get("embedding_similarity")
        if embedding_results.get("embedding_available")
        else None
    )

    total = 0.0
    for name, c, d, higher_is_ai, w, flag_t, ev_t in FEATURE_MODEL:
        v = finite_or_none(values.get(name))
        if v is None:
            continue
        z = (v - c) / d
        z = z if higher_is_ai else -z
        contrib = w * max(-2.0, min(2.0, z))
        contributions[name] = round(contrib, 3)
        total += contrib
        if contrib >= 0.4:
            flags.append(flag_t.format(v=v))
        elif contrib <= -0.4:
            evidence.append(ev_t.format(v=v))

    if vad_results.get("unnatural_silence"):
        total += 0.4
        contributions["pause_regularity"] = 0.4
        flags.append(f"Pauses of near-identical length (CV={vad_results.get('pause_cv')})")

    total = max(-MAX_LOGIT, min(MAX_LOGIT, total))
    ai_score = round(sigmoid(total), 4)
    if ai_score >= 0.60:
        verdict = "likely_ai_generated"
    elif ai_score > 0.40:
        verdict = "inconclusive"
    else:
        verdict = "likely_authentic"
    return {
        "ai_score": ai_score,
        "verdict": verdict,
        "confidence": round(max(ai_score, 1.0 - ai_score), 2),
        "flags": flags,
        "evidence": evidence,
        "feature_contributions": contributions,
        "insufficient_speech": False,
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def analyze_voice(audio_bytes: bytes, original_filename: str = "audio.tmp") -> dict[str, Any]:
    """Acoustic forensic analysis of a voice recording."""
    missing = missing_dependencies()
    if missing:
        return _feature_unavailable(missing)
    try:
        y, sr, native_sr, y_native = _load_audio(audio_bytes, original_filename)
        features = _extract_features(y, sr, y_native=y_native, native_sr=native_sr)
        voiced = features.pop("_voiced_mask")
        vad_results = _detect_voice_segments(y, sr, voiced)
        if (features.get("voiced_duration_sec") or 0) >= MIN_VOICED_SEC:
            embedding_results = _analyze_speaker_embedding(y, sr)
        else:
            embedding_results = _empty_embedding()
        scoring = _compute_ai_score(features, vad_results, embedding_results)

        if scoring.get("insufficient_speech"):
            interp = "Voice analysis inconclusive: " + scoring["evidence"][0]
        else:
            interp = (
                f"Voice analysis verdict: {scoring['verdict'].replace('_', ' ').title()} "
                f"({scoring['ai_score']:.0%}). "
            )
            if scoring["flags"]:
                interp += f"Key forensic signals: {', '.join(scoring['flags'][:2])}."
            else:
                interp += "No suspicious acoustic signatures detected."

        return {
            **scoring,
            "details": interp,
            "features": features,
            "vad_analysis": vad_results,
            "embedding_analysis": embedding_results,
            "interpretation": interp,
            "model_used": "librosa_forensics_v4",
            "sample_rate": native_sr,
            "analysis_sample_rate": sr,
        }
    except ImportError as exc:
        logger.warning("Voice analysis dependency missing: %s", exc)
        return _feature_unavailable([getattr(exc, "name", None) or "librosa"])
    except Exception as exc:
        logger.warning("Voice analysis failed: %s", exc)
        return {
            "verdict": "error",
            "details": str(exc),
            "ai_score": None,
            "confidence": 0.0,
            "flags": [],
            "evidence": [],
            "features": {},
        }


def _feature_unavailable(missing: list[str]) -> dict[str, Any]:
    names = ", ".join(sorted(set(missing)))
    return {
        "verdict": "error",
        "error_code": "feature_unavailable",
        "missing_dependencies": sorted(set(missing)),
        "details": (
            f"Voice analysis is not available on this server: missing Python package(s) {names}. "
            "Install the ML extras (pip install -r requirements-ml.txt)."
        ),
        "ai_score": None,
        "confidence": 0.0,
        "flags": [],
        "evidence": [],
        "features": {},
    }


def preload_models() -> None:
    """Warm up optional models and librosa's JIT so the first request is not slow."""
    for fn in (_get_pyannote_vad, _get_voice_encoder):
        with contextlib.suppress(Exception):
            fn()
    try:
        import librosa

        t = np.arange(TARGET_SR // 2) / TARGET_SR
        librosa.pyin(
            (0.1 * np.sin(2 * np.pi * 150 * t)).astype(np.float32),
            fmin=FMIN,
            fmax=FMAX,
            sr=TARGET_SR,
            frame_length=1024,
            hop_length=HOP,
        )
    except Exception as exc:
        logger.debug("librosa warm-up failed: %s", exc)
