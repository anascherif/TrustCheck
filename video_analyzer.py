"""
Video analysis: sample keyframes, score each with the image detectors,
aggregate over time.

Per-frame detectors
-------------------
By default every frame goes through the math detectors only (HF classifier +
VAE reconstruction test, ``authenticity.analyze_image_math_only``): a vision
LLM call per frame would multiply latency and provider cost by the frame
count. Set TRUSTCHECK_VIDEO_USE_LLM=1 to add the LLM to every frame. At most
TRUSTCHECK_VIDEO_MAX_FRAMES frames are scored (default 20, hard cap 120).

Sampling
--------
Target timestamps are spread over the *whole* clip: one every
``interval_sec`` seconds, but if that would exceed ``max_frames`` the
interval is stretched so the samples still cover the full duration (the old
code stopped after the first max_frames * interval seconds). For short clips
the decoder is read sequentially, which is exact even for variable-frame-rate
files, and scene cuts found on the way (large colour-histogram change between
frames) add the first frame of each new shot to the sample set, since a
spliced-in synthetic shot usually starts at a cut. Long clips are sampled by
seeking. The video is opened from memory when OpenCV supports it (FFmpeg
stream backend); otherwise a temporary file is used and always removed.
Frames larger than 1920 px are downscaled before JPEG encoding (q95), and
only encoded bytes are kept, not raw arrays.

Aggregation
-----------
Let p_t be the per-frame P(AI) (frames whose detectors all failed are left
out instead of counting as 0). Scores are smoothed with a running median of
3 to suppress single-frame glitches, then pooled in log-odds space:

    p_video = sigmoid( mean_t logit(median3(p)_t) )

A partially synthetic clip (face swap in one scene) can have a low overall
mean, so we also look for runs of at least 2 consecutive smoothed frames
with p >= 0.75 (``suspicious_segments``). Overall verdict: AI when
p_video >= 0.6, or when such runs cover at least 20% of the scored frames;
inconclusive when a shorter run exists or p_video is in (0.4, 0.6);
authentic otherwise.
"""

from __future__ import annotations

import contextlib
import io
import logging
import os
import tempfile
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import cv2
import numpy as np

from authenticity import analyze_image_authenticity, analyze_image_math_only, compute_file_hash
from forensics_math import (
    env_int,
    finite_or_none,
    logit,
    median_filter_1d,
    sigmoid,
    verdict_to_prob,
)

logger = logging.getLogger("trustcheck.video")

DEFAULT_SAMPLE_INTERVAL = 2.0  # seconds between samples
MAX_FRAMES_TO_ANALYZE = 20  # default cap on scored frames (each one costs detector calls)
MAX_FRAMES_HARD_CAP = 120  # TRUSTCHECK_VIDEO_MAX_FRAMES cannot go above this
MAX_WORKERS = 8
SUSPICIOUS_THRESHOLD = 0.6  # per-frame P(AI) above which a frame is listed
SEGMENT_THRESHOLD = 0.75
SEGMENT_MIN_FRAMES = 2
SEGMENT_COVERAGE_AI = 0.20
MAX_FRAME_SIDE = 1920
SEQUENTIAL_MAX_FRAMES = 1500  # decode every frame (and detect cuts) below this length
SCENE_CUT_DISTANCE = 0.5  # Bhattacharyya distance between HSV histograms


# ---------------------------------------------------------------------------
# Opening
# ---------------------------------------------------------------------------


class _Capture:
    """VideoCapture opened from memory if possible, else from a temp file."""

    def __init__(self, video_bytes: bytes):
        self.cap = None
        self._path = None
        # OpenCV reads lazily from the stream without owning a reference to
        # it, so the stream must live as long as the capture (or it crashes).
        self._stream = io.BytesIO(video_bytes)
        try:
            # The stubs only accept cv2.IStreamReader; any binary file object works.
            cap = cv2.VideoCapture(self._stream, cv2.CAP_FFMPEG, [])  # type: ignore[call-overload]
            if cap.isOpened():
                self.cap = cap
                return
            cap.release()
        except Exception as exc:  # older OpenCV builds have no stream backend
            logger.debug("in-memory capture unavailable: %s", exc)
        fd, path = tempfile.mkstemp(suffix=_guess_suffix(video_bytes), prefix="tc_video_")
        self._path = path
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(video_bytes)
            cap = cv2.VideoCapture(path)
            self.cap = cap if cap.isOpened() else None
        except Exception:
            self.cap = None

    def __enter__(self):
        return self.cap

    def __exit__(self, *exc):
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self._stream = None
        if self._path:
            with contextlib.suppress(OSError):
                os.unlink(self._path)
        return False


def _guess_suffix(data: bytes) -> str:
    head = data[:16]
    if head[4:8] == b"ftyp":
        return ".mp4"
    if head[:4] == b"\x1a\x45\xdf\xa3":
        return ".mkv"
    if head[:4] == b"RIFF" and data[8:12] == b"AVI ":
        return ".avi"
    if head[:3] == b"FLV":
        return ".flv"
    return ".bin"


def _video_props(cap) -> tuple[float, int]:
    fps = finite_or_none(cap.get(cv2.CAP_PROP_FPS))
    if fps is None or fps <= 0 or fps > 1000:
        fps = 30.0
    n = finite_or_none(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    n = int(n) if n is not None and n > 0 else 0
    return fps, n


def _target_times(duration: float, interval: float, max_frames: int) -> list[float]:
    """Sample times in [0, duration], where duration is the last frame's timestamp."""
    if duration <= 0:
        return [0.0]
    interval = max(interval, 1e-3)
    if duration / interval + 1 > max_frames:
        # stretch the interval so the samples still span the whole clip
        if max_frames <= 1:
            return [0.0]
        return [float(t) for t in np.linspace(0.0, duration, max_frames)]
    return [float(t) for t in np.arange(0.0, duration + 1e-9, interval)][:max_frames] or [0.0]


def _downscale(frame: np.ndarray, max_side: int = MAX_FRAME_SIDE) -> np.ndarray:
    h, w = frame.shape[:2]
    s = max(h, w)
    if s <= max_side:
        return frame
    k = max_side / float(s)
    return cv2.resize(frame, (max(1, int(w * k)), max(1, int(h * k))), interpolation=cv2.INTER_AREA)


def _hist(frame: np.ndarray) -> np.ndarray:
    """L1-normalised HSV histogram of a thumbnail, for shot-change detection."""
    small = cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1, 2], None, [8, 4, 8], [0, 180, 0, 256, 0, 256])
    return cv2.normalize(h, h, alpha=1.0, norm_type=cv2.NORM_L1).flatten()


def _iter_sampled_frames(
    video_bytes: bytes, interval_sec: float, max_frames: int
) -> Iterator[tuple[float, np.ndarray, str]]:
    """Yield (timestamp_s, BGR frame, reason) for the sampled frames."""
    with _Capture(video_bytes) as cap:
        if cap is None:
            return
        fps, n = _video_props(cap)
        duration = (n - 1) / fps if n > 1 else 0.0  # timestamp of the last frame

        if n == 0 or n <= SEQUENTIAL_MAX_FRAMES:
            yield from _sequential(cap, fps, duration, interval_sec, max_frames)
            return

        for t in _target_times(duration, interval_sec, max_frames):
            idx = round(t * fps)
            if not cap.set(cv2.CAP_PROP_POS_FRAMES, idx):
                cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            pos = finite_or_none(cap.get(cv2.CAP_PROP_POS_MSEC))  # pts of the frame just read
            ts = t if pos is None or pos < 0 else pos / 1000.0
            yield ts, frame, "interval"


def _sequential(cap, fps, duration, interval_sec, max_frames):
    """Read every frame; take interval samples plus the first frame after cuts."""
    if duration > 0:
        times = _target_times(duration, interval_sec, max_frames)
        step = times[1] - times[0] if len(times) > 1 else max(interval_sec, duration)
    else:
        step = max(interval_sec, 1e-3)
    max_cuts = max(0, max_frames // 4)
    min_gap = max(0.5, step / 4.0)  # no two samples closer than this because of cuts
    next_t = 0.0
    last_taken = -1e9
    prev_hist = None
    pending_cut = False
    emitted = cuts = 0
    idx = 0
    while emitted < max_frames:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        pos = finite_or_none(cap.get(cv2.CAP_PROP_POS_MSEC))  # pts of the frame just read
        ts = idx / fps if pos is None or pos < 0 else pos / 1000.0
        idx += 1

        if idx % 2 == 1:  # histogram every other frame is enough for cuts
            h = _hist(frame)
            if (
                prev_hist is not None
                and cuts < max_cuts
                and cv2.compareHist(prev_hist, h, cv2.HISTCMP_BHATTACHARYYA) > SCENE_CUT_DISTANCE
            ):
                pending_cut = True
            prev_hist = h

        reason = None
        if ts + 1e-6 >= next_t:
            reason = "interval"
            while next_t <= ts + 1e-6:
                next_t += step
        elif pending_cut and ts - last_taken >= min_gap:
            reason = "scene_cut"
            cuts += 1
        if reason is None:
            continue
        # a cut right before an interval sample is covered by that sample
        pending_cut = False
        emitted += 1
        last_taken = ts
        yield ts, frame, reason


def extract_frames(
    video_bytes: bytes,
    interval_sec: float = DEFAULT_SAMPLE_INTERVAL,
    max_frames: int = MAX_FRAMES_TO_ANALYZE,
) -> list[tuple[float, np.ndarray]]:
    """Sampled frames as (timestamp_seconds, BGR ndarray). Kept for callers;
    analyze_video streams frames instead of holding them all."""
    return [(t, f) for t, f, _ in _iter_sampled_frames(video_bytes, interval_sec, max_frames)]


def frame_to_jpeg_bytes(frame: np.ndarray, quality: int = 95) -> bytes:
    """Encode an OpenCV BGR frame to JPEG bytes (b"" on failure)."""
    try:
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    except cv2.error:
        return b""
    return buf.tobytes() if ok else b""


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------


def _frame_probability(result: dict[str, Any]) -> float | None:
    p = finite_or_none(result.get("ai_probability"))
    if p is None:
        p = finite_or_none(result.get("fused_risk_score"))
    if p is None:
        p = verdict_to_prob(result.get("verdict"), result.get("confidence"))
    return None if p is None else min(1.0, max(0.0, p))


def aggregate_scores(scores: list[float | None]) -> dict[str, Any]:
    """Robust temporal aggregation (see module doc). Input in time order."""
    valid_idx = [i for i, s in enumerate(scores) if s is not None]
    if not valid_idx:
        return {
            "aggregate_ai_score": None,
            "average_ai_score": None,
            "smoothed": [None] * len(scores),
            "segments": [],
            "segment_coverage": 0.0,
            "overall_verdict": "inconclusive",
        }
    vals = np.asarray([scores[i] for i in valid_idx], dtype=np.float64)
    smooth = median_filter_1d(vals, 3) if vals.size >= 3 else vals
    pooled = sigmoid(float(np.mean([logit(v) for v in smooth])))

    segments, run = [], []
    for k, v in enumerate(smooth):
        if v >= SEGMENT_THRESHOLD:
            run.append(k)
        else:
            if len(run) >= SEGMENT_MIN_FRAMES:
                segments.append(run)
            run = []
    if len(run) >= SEGMENT_MIN_FRAMES:
        segments.append(run)
    coverage = sum(len(r) for r in segments) / float(vals.size)

    if pooled >= 0.6 or (segments and coverage >= SEGMENT_COVERAGE_AI):
        verdict = "likely_ai_generated"
    elif segments or pooled > 0.4:
        verdict = "inconclusive"
    else:
        verdict = "likely_authentic"

    smoothed_full: list[float | None] = [None] * len(scores)
    for k, i in enumerate(valid_idx):
        smoothed_full[i] = round(float(smooth[k]), 4)
    return {
        "aggregate_ai_score": round(pooled, 4),
        "average_ai_score": round(float(vals.mean()), 4),
        "smoothed": smoothed_full,
        "segments": [[valid_idx[r[0]], valid_idx[r[-1]]] for r in segments],
        "segment_coverage": round(coverage, 3),
        "overall_verdict": verdict,
    }


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def video_uses_llm() -> bool:
    """TRUSTCHECK_VIDEO_USE_LLM=1 adds the vision LLM to every frame (slow, costly)."""
    return os.getenv("TRUSTCHECK_VIDEO_USE_LLM", "").strip().lower() in ("1", "true", "yes", "on")


def default_frame_analyzer() -> tuple[Callable[[bytes], dict[str, Any]], str]:
    """Per-frame detector: the math detectors only, unless the LLM is opted in."""
    if video_uses_llm():
        return analyze_image_authenticity, "math+llm"
    return analyze_image_math_only, "math"


def analyze_video(
    video_bytes: bytes,
    interval_sec: float = DEFAULT_SAMPLE_INTERVAL,
    progress_callback: Callable[[int, int], None] | None = None,
    max_frames: int | None = None,
    frame_analyzer: Callable[[bytes], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """
    Keys: overall_verdict, average_ai_score, details, frame_scores,
    timeline_image_bytes, suspicious_frames, total_frames, sha256; added:
    verdict, ai_score (robust aggregate), aggregate_ai_score,
    suspicious_segments, scored_frames, scene_cuts, frame_detectors
    ("math", "math+llm" or "custom"), max_frames.
    """
    sha256 = compute_file_hash(video_bytes)
    max_frames = max_frames or env_int("TRUSTCHECK_VIDEO_MAX_FRAMES", MAX_FRAMES_TO_ANALYZE)
    max_frames = max(1, min(MAX_FRAMES_HARD_CAP, int(max_frames)))
    interval = finite_or_none(interval_sec)
    interval = DEFAULT_SAMPLE_INTERVAL if interval is None or interval <= 0 else interval
    if frame_analyzer is not None:
        analyzer, mode = frame_analyzer, "custom"
    else:
        analyzer, mode = default_frame_analyzer()

    payloads: list[tuple[int, float, str, bytes]] = []
    try:
        for i, (ts, frame, reason) in enumerate(_iter_sampled_frames(video_bytes, interval, max_frames)):
            payloads.append((i, ts, reason, frame_to_jpeg_bytes(_downscale(frame))))
    except Exception as exc:
        logger.warning("Frame extraction failed: %s", exc)

    if not payloads:
        return {
            "overall_verdict": "error",
            "verdict": "error",
            "details": "Could not extract frames from the video. The file may be corrupted or in an unsupported format.",
            "frame_scores": [],
            "timeline_image_bytes": None,
            "suspicious_frames": [],
            "total_frames": 0,
            "average_ai_score": None,
            "ai_score": None,
            "sha256": sha256,
        }

    n = len(payloads)
    frame_scores: list[dict[str, Any]] = [None] * n  # type: ignore[list-item]
    jpeg_by_idx = {i: jpeg for i, _, _, jpeg in payloads}
    workers = max(1, min(env_int("TRUSTCHECK_VIDEO_WORKERS", 4), MAX_WORKERS, n))
    done = 0
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="video-frame") as pool:
        futures = {}
        for i, ts, reason, jpeg in payloads:
            if not jpeg:
                frame_scores[i] = {
                    "timestamp": round(ts, 3),
                    "ai_score": None,
                    "verdict": "error",
                    "frame_index": i,
                    "sample_reason": reason,
                }
                continue
            futures[pool.submit(analyzer, jpeg)] = (i, ts, reason)
        for fut in as_completed(futures):
            i, ts, reason = futures[fut]
            try:
                res = fut.result()
            except Exception as exc:
                logger.warning("Frame %d analysis failed: %s", i, exc)
                res = {"verdict": "error"}
            p = _frame_probability(res) if res.get("verdict") != "error" else None
            frame_scores[i] = {
                "timestamp": round(ts, 3),
                "ai_score": None if p is None else round(p, 4),
                "verdict": res.get("verdict", "inconclusive"),
                "frame_index": i,
                "sample_reason": reason,
            }
            done += 1
            if progress_callback:
                with contextlib.suppress(Exception):
                    progress_callback(done, len(futures))

    agg = aggregate_scores([f["ai_score"] for f in frame_scores])
    for f, s in zip(frame_scores, agg["smoothed"], strict=False):
        f["smoothed_ai_score"] = s

    suspicious = [
        {**f, "image_bytes": jpeg_by_idx[f["frame_index"]]}
        for f in frame_scores
        if f["ai_score"] is not None and f["ai_score"] >= SUSPICIOUS_THRESHOLD
    ]
    segments = [
        {
            "start_frame": a,
            "end_frame": b,
            "start_time": frame_scores[a]["timestamp"],
            "end_time": frame_scores[b]["timestamp"],
        }
        for a, b in agg["segments"]
    ]
    scored = sum(1 for f in frame_scores if f["ai_score"] is not None)
    cuts = sum(1 for f in frame_scores if f["sample_reason"] == "scene_cut")

    timeline = _generate_risk_timeline(frame_scores)
    avg = agg["average_ai_score"]
    pooled = agg["aggregate_ai_score"]
    if scored == 0:
        details = f"Sampled {n} frames but no detector produced a score; the video could not be assessed."
    else:
        details = (
            f"Analyzed {scored}/{n} sampled frames ({cuts} at scene cuts). "
            f"Robust AI-score: {pooled:.1%} (mean {avg:.1%}). "
            f"Suspicious frames: {len(suspicious)}/{scored}"
            + (f"; {len(segments)} suspicious segment(s)." if segments else ".")
        )

    return {
        "overall_verdict": agg["overall_verdict"],
        "verdict": agg["overall_verdict"],
        "average_ai_score": avg,
        "aggregate_ai_score": pooled,
        "ai_score": pooled,
        "details": details,
        "frame_scores": frame_scores,
        "timeline_image_bytes": timeline,
        "suspicious_frames": suspicious,
        "suspicious_segments": segments,
        "total_frames": n,
        "scored_frames": scored,
        "scene_cuts": cuts,
        "frame_detectors": mode,
        "max_frames": max_frames,
        "sha256": sha256,
    }


def _generate_risk_timeline(frame_scores: list[dict]) -> bytes:
    """PNG bar chart of per-frame AI score over time with the smoothed curve."""
    if not frame_scores:
        return b""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    ts = [f["timestamp"] for f in frame_scores]
    scores = [f["ai_score"] for f in frame_scores]
    span = (max(ts) - min(ts)) if len(ts) > 1 else 1.0
    width = max(0.05, 0.8 * span / max(1, len(ts)))

    fig = Figure(figsize=(12, 4), dpi=120)
    FigureCanvasAgg(fig)
    fig.patch.set_facecolor("#0E1117")
    ax = fig.add_subplot(1, 1, 1)
    ax.set_facecolor("#0E1117")

    colors, heights = [], []
    for s in scores:
        if s is None:
            colors.append("#555555")
            heights.append(0.02)
        else:
            colors.append("#FF1744" if s >= 0.65 else "#FF9100" if s >= 0.35 else "#00C853")
            heights.append(s)
    ax.bar(ts, heights, width=width, color=colors, alpha=0.85, edgecolor="#1a1a2e", linewidth=0.5)

    sm = [
        (t, f.get("smoothed_ai_score"))
        for t, f in zip(ts, frame_scores, strict=False)
        if f.get("smoothed_ai_score") is not None
    ]
    if len(sm) >= 2:
        ax.plot(
            [a for a, _ in sm],
            [b for _, b in sm],
            color="#80D8FF",
            linewidth=1.5,
            label="Smoothed (median of 3)",
        )
    ax.axhline(
        y=SUSPICIOUS_THRESHOLD,
        color="#FF1744",
        linestyle="--",
        alpha=0.5,
        linewidth=1,
        label=f"Suspicious Threshold ({SUSPICIOUS_THRESHOLD})",
    )

    ax.set_xlabel("Time (seconds)", color="#FAFAFA", fontsize=11, fontweight="bold")
    ax.set_ylabel("AI-Generation Risk", color="#FAFAFA", fontsize=11, fontweight="bold")
    ax.set_title("Video Frame Risk Timeline", color="#FAFAFA", fontsize=14, fontweight="bold", pad=12)
    ax.set_ylim(0, 1.05)
    ax.tick_params(colors="#AAAAAA")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("bottom", "left"):
        ax.spines[side].set_color("#333333")
    ax.legend(facecolor="#1a1a2e", edgecolor="#333333", labelcolor="#FAFAFA", fontsize=9)
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor="#0E1117", bbox_inches="tight")
    return buf.getvalue()
