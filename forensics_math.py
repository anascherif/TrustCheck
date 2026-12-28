"""
Shared numerical helpers for the TrustCheck forensic detectors.

Everything here is dependency-light (numpy + Pillow) so it can be imported by
the image, audio, video and scoring modules without pulling in torch.

Conventions
-----------
* A "probability" is P(media is AI-generated / manipulated) in [0, 1].
* Unavailable signals are represented by ``None`` and simply drop out of any
  fusion; they are never replaced by a neutral 0.5.
* Fusion of independent-ish detectors is done in log-odds space:

      logit(p) = ln(p / (1 - p))
      fused    = sigmoid( sum_i w_i * logit(p_i) / sum_i w_i )

  This is the weighted geometric pooling of odds. Compared with averaging
  probabilities it lets a confident detector (p = 0.98) outweigh a lukewarm
  one (p = 0.45) instead of meeting it half way, and it is symmetric in
  "AI" vs "authentic".
"""

from __future__ import annotations

import contextlib
import io
import math
import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

# Verdict thresholds on the fused probability. Symmetric around 0.5 so that
# "likely authentic" and "likely AI" need the same amount of evidence.
AI_THRESHOLD = 0.60
AUTHENTIC_THRESHOLD = 0.40

_EPS = 1e-6


# ---------------------------------------------------------------------------
# Small numeric utilities
# ---------------------------------------------------------------------------


def env_float(name: str, default: float) -> float:
    """Read a float from the environment, falling back on bad/missing values."""
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return float(default)
    try:
        value = float(raw)
    except ValueError:
        return float(default)
    return value if math.isfinite(value) else float(default)


def env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return int(default)
    try:
        return int(float(raw))
    except ValueError:
        return int(default)


def finite_or_none(x) -> float | None:
    """Convert to float, returning None for None/NaN/inf/non-numeric values."""
    if x is None or isinstance(x, bool):
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if x < lo else hi if x > hi else x


def clamp_prob(p: float, eps: float = _EPS) -> float:
    return clamp(float(p), eps, 1.0 - eps)


def logit(p: float, eps: float = _EPS) -> float:
    p = clamp_prob(p, eps)
    return math.log(p / (1.0 - p))


def sigmoid(x: float) -> float:
    """Numerically stable logistic function."""
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def shrink_prob(p: float, max_prob: float) -> float:
    """
    Clip a probability into [1 - max_prob, max_prob]. Values inside the band
    are unchanged. Used for detectors whose calibration is unknown, so that
    one of them can never contribute more than logit(max_prob) to a fusion.
    """
    max_prob = clamp(max_prob, 0.5 + 1e-3, 1.0 - 1e-6)
    lo, hi = 1.0 - max_prob, max_prob
    return clamp(float(p), lo, hi)


# ---------------------------------------------------------------------------
# Log-odds fusion
# ---------------------------------------------------------------------------


@dataclass
class Signal:
    """One detector output feeding a fusion."""

    name: str
    probability: float | None
    weight: float = 1.0

    @property
    def available(self) -> bool:
        return finite_or_none(self.probability) is not None and self.weight > 0


def fuse_log_odds(signals: Iterable[Signal]) -> tuple[float | None, float]:
    """
    Weighted log-odds average of the available signals.

    Returns ``(probability, total_weight)``; probability is None when no
    signal is available. Weights are renormalised over available signals,
    so a missing detector neither pulls towards 0.5 nor changes the scale.
    """
    num = 0.0
    den = 0.0
    for s in signals:
        p = finite_or_none(s.probability)
        if p is None or s.weight <= 0:
            continue
        num += s.weight * logit(p)
        den += s.weight
    if den <= 0:
        return None, 0.0
    return sigmoid(num / den), den


def prob_to_verdict(
    p: float | None,
    ai_threshold: float = AI_THRESHOLD,
    authentic_threshold: float = AUTHENTIC_THRESHOLD,
    positive_label: str = "likely_ai_generated",
) -> tuple[str, float]:
    """
    Map a probability to (verdict, confidence) using the legacy convention
    the API has always exposed:

      * AI verdict        -> confidence = p
      * authentic verdict -> confidence = 1 - p
      * inconclusive      -> confidence = 0.5 - |p - 0.5|  (how undecided it is)

    ``p is None`` gives ("inconclusive", 0.0).
    """
    p = finite_or_none(p)
    if p is None:
        return "inconclusive", 0.0
    p = clamp(p)
    if p >= ai_threshold:
        return positive_label, round(p, 3)
    if p <= authentic_threshold:
        return "likely_authentic", round(1.0 - p, 3)
    return "inconclusive", round(0.5 - abs(p - 0.5), 3)


def verdict_to_prob(verdict: str | None, confidence) -> float | None:
    """
    Inverse of prob_to_verdict for upstream components that only report a
    verdict and a confidence. ``confidence`` is read as P(verdict is right);
    values below 0.5 carry no directional information and are floored to it.
    Inconclusive/unknown verdicts return None (no evidence).
    """
    c = finite_or_none(confidence)
    if c is None:
        return None
    if c > 1.0 and c <= 100.0:
        c = c / 100.0
    c = clamp(c)
    v = (verdict or "").lower()
    if v in ("likely_ai_generated", "likely_manipulated", "ai_generated", "fake"):
        return max(c, 0.5)
    if v in ("likely_authentic", "authentic", "real"):
        return 1.0 - max(c, 0.5)
    return None


# ---------------------------------------------------------------------------
# Robust statistics
# ---------------------------------------------------------------------------

MAD_TO_SIGMA = 1.4826  # consistency constant for Gaussian data


def robust_z(x: np.ndarray, floor: float = 0.0) -> np.ndarray:
    """
    Modified z-score (Iglewicz & Hoaglin): z = (x - median) / (1.4826 * MAD).

    ``floor`` is a lower bound on the robust sigma, needed when most values
    are identical (MAD = 0) so that tiny absolute differences are not
    reported as huge outliers.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return x
    med = np.median(x)
    mad = np.median(np.abs(x - med))
    sigma = max(MAD_TO_SIGMA * mad, floor, 1e-12)
    return (x - med) / sigma


def median_filter_1d(x: Sequence[float] | np.ndarray, window: int = 3) -> np.ndarray:
    """Running median with edge replication (odd window)."""
    a = np.asarray(x, dtype=np.float64)
    if a.size == 0 or window <= 1:
        return a.copy()
    window = int(window) | 1
    half = window // 2
    padded = np.pad(a, half, mode="edge")
    # sliding_window_view is a view, the median copies only `window` columns
    view = np.lib.stride_tricks.sliding_window_view(padded, window)
    return np.median(view, axis=-1)


def trimmed_mean(x: Sequence[float], proportion: float = 0.1) -> float | None:
    a = np.sort(np.asarray([v for v in x if finite_or_none(v) is not None], dtype=np.float64))
    if a.size == 0:
        return None
    k = math.floor(a.size * clamp(proportion, 0.0, 0.49))
    core = a[k : a.size - k] if a.size - 2 * k > 0 else a
    return float(core.mean())


def logistic_score(
    value: float | None, center: float, scale: float, higher_is_ai: bool = True
) -> float | None:
    """sigmoid(+-(value - center) / scale); None stays None."""
    v = finite_or_none(value)
    if v is None or scale <= 0:
        return None
    z = (v - center) / scale
    return sigmoid(z if higher_is_ai else -z)


# ---------------------------------------------------------------------------
# Image decoding
# ---------------------------------------------------------------------------


class ImageDecodeError(ValueError):
    pass


def _to_uint8_rgb(img):
    """Convert any PIL mode (16-bit, float, CMYK, palette, alpha...) to RGB uint8."""
    from PIL import Image

    mode = img.mode
    if mode in ("I;16", "I;16B", "I;16L", "I;16N", "I", "F"):
        arr = np.asarray(img, dtype=np.float64)
        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            arr = np.zeros(arr.shape, dtype=np.float64)
            hi = 1.0
        else:
            arr = np.nan_to_num(arr, nan=0.0, posinf=float(finite.max()), neginf=0.0)
            # 16-bit sensors use the full 0..65535 range; float images 0..1
            if mode.startswith("I;16") or (mode == "I" and finite.max() > 255):
                hi = 65535.0 if finite.max() > 255 else 255.0
            elif mode == "F" and finite.max() <= 1.0:
                hi = 1.0
            else:
                hi = max(float(finite.max()), 1.0)
        arr8 = np.clip(arr / hi * 255.0 + 0.5, 0, 255).astype(np.uint8)
        return Image.fromarray(arr8, mode="L").convert("RGB")

    if mode in ("RGBA", "LA", "PA") or (mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(background, rgba).convert("RGB")

    if mode == "RGB":
        return img
    # CMYK, YCbCr, L, 1, P, LAB, HSV ...
    return img.convert("RGB")


@dataclass
class DecodedImage:
    rgb: Any  # PIL.Image in RGB mode, EXIF orientation applied
    format: str | None  # "JPEG", "PNG", ...
    original_mode: str
    jpeg_quality: int | None  # estimated from quantisation tables
    jpeg_subsampling: int | None  # PIL code: 0=4:4:4, 1=4:2:2, 2=4:2:0
    width: int
    height: int


def decode_image(image_bytes: bytes, max_pixels: int | None = None) -> DecodedImage:
    """
    Decode untrusted image bytes into an RGB PIL image.

    Handles grayscale, 16-bit, float, palette, alpha and CMYK inputs, applies
    EXIF orientation, reads only the first frame of animations, and refuses
    decompression bombs (more than ``max_pixels`` pixels).
    """
    from PIL import Image, ImageOps

    if not image_bytes:
        raise ImageDecodeError("empty image payload")
    if max_pixels is None:
        max_pixels = env_int("TRUSTCHECK_MAX_IMAGE_PIXELS", 80_000_000)

    try:
        img: Image.Image = Image.open(io.BytesIO(image_bytes))
        fmt = img.format
        w, h = img.size
        if w <= 0 or h <= 0:
            raise ImageDecodeError("image has zero size")
        if w * h > max_pixels:
            raise ImageDecodeError(f"image too large ({w}x{h} pixels)")
        quality, subsampling = None, None
        if fmt == "JPEG":
            quality = estimate_jpeg_quality(img)
            try:
                from PIL import JpegImagePlugin

                subsampling = JpegImagePlugin.get_sampling(img)
                if subsampling is not None and subsampling < 0:
                    subsampling = None
            except Exception:
                subsampling = None
        original_mode = img.mode
        img.load()
        with contextlib.suppress(Exception):
            img = ImageOps.exif_transpose(img)
        rgb = _to_uint8_rgb(img)
    except ImageDecodeError:
        raise
    except Exception as exc:  # PIL raises many types for corrupt files
        raise ImageDecodeError(f"could not decode image: {exc}") from exc

    return DecodedImage(
        rgb=rgb,
        format=fmt,
        original_mode=original_mode,
        jpeg_quality=quality,
        jpeg_subsampling=subsampling,
        width=rgb.size[0],
        height=rgb.size[1],
    )


# Standard IJG luminance quantisation table (quality 50), natural order.
_IJG_LUMA = np.array(
    [
        16,
        11,
        10,
        16,
        24,
        40,
        51,
        61,
        12,
        12,
        14,
        19,
        26,
        58,
        60,
        55,
        14,
        13,
        16,
        24,
        40,
        57,
        69,
        56,
        14,
        17,
        22,
        29,
        51,
        87,
        80,
        62,
        18,
        22,
        37,
        56,
        68,
        109,
        103,
        77,
        24,
        35,
        55,
        64,
        81,
        104,
        113,
        92,
        49,
        64,
        78,
        87,
        103,
        121,
        120,
        101,
        72,
        92,
        95,
        98,
        112,
        100,
        103,
        99,
    ],
    dtype=np.float64,
)


def estimate_jpeg_quality(img) -> int | None:
    """
    Estimate the IJG quality factor from the luminance quantisation table.

    libjpeg scales the base table by S = 5000/Q (Q < 50) or 200 - 2Q (Q >= 50),
    so with S ~= 100 * sum(table) / sum(base) we invert:
        Q = (200 - S) / 2   if S <= 100
        Q = 5000 / S        otherwise
    Order of coefficients does not matter for the sum. Accurate to a few
    points for libjpeg-encoded files; custom tables give a rough figure.
    """
    q = getattr(img, "quantization", None)
    if not q:
        return None
    table = q.get(0) if isinstance(q, dict) else None
    if table is None:
        return None
    t = np.asarray(list(table), dtype=np.float64)
    if t.size != 64 or t.sum() <= 0:
        return None
    s = 100.0 * t.sum() / _IJG_LUMA.sum()
    quality = (200.0 - s) / 2.0 if s <= 100.0 else 5000.0 / s
    return round(clamp(quality, 1.0, 100.0))
