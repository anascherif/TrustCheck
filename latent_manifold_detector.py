"""
Math-based AI image detector: autoencoder reconstruction distance + a
pretrained real-vs-AI classifier, fused in log-odds space.

Signal 1: autoencoder reconstruction distance (AEROBLADE-style)
----------------------------------------------------------------
Ricker, Lukovnikov & Fischer, "AEROBLADE: Training-Free Detection of Latent
Diffusion Images Using Autoencoder Reconstruction Error", CVPR 2024.

Latent diffusion models (Stable Diffusion and its fine-tunes, many
commercial generators) produce images by decoding a latent with their VAE
decoder D. Such an image x = D(z) lies (almost) in the range of D, so the
round trip x_hat = D(E(x)) reproduces it closely. A camera photo was never
produced by D and loses detail in the round trip. The detection statistic is
therefore a reconstruction distance d(x, D(E(x))): small => likely generated.

Implementation choices, and why:

* Deterministic encoding. We decode the posterior *mode* (its mean), not a
  sample: sampling adds noise to the latent and makes the score random.
* No resizing. Resampling low-pass filters the image, which makes any image
  easier to reconstruct and wipes out the high-frequency detail the test
  relies on. We instead take up to ``max_tiles`` native-resolution crops of
  ``tile`` x ``tile`` pixels (multiples of 8, as the VAE requires),
  preferring the most textured ones, and run them as one batch.
* Robust patch statistics. The squared error is pooled into
  ``patch`` x ``patch`` cells. Flat patches (sky, walls, bokeh) are
  reconstructed well whatever their origin, so they carry no information;
  only patches with luminance std above ``texture_std`` are kept. The score
  is the median patch MSE over those patches, reported as a PSNR:

      robust_psnr_db = -10 * log10( median_p MSE_p ),  pixels in [0, 1]

  A median is insensitive to a handful of hard regions (text, faces) that
  even a generated image may reconstruct badly.
* Probability. P(AI | psnr) = sigmoid((psnr - psnr_center) / psnr_scale),
  clipped to [min_prob, max_prob] = [0.42, 0.85] by default. The upper clip
  is there because the mapping is not calibrated. The lower clip makes the
  test one-sided: a good reconstruction is evidence for a latent-diffusion
  image, but a poor one is not evidence for a camera photo, since images
  from GANs or from generators with a different autoencoder reconstruct
  poorly too. On its own the VAE can therefore never produce an
  "authentic" verdict; it can only add or withhold AI evidence.
  The defaults are priors, not fitted values: the SD VAE reconstructs
  natural photos at roughly 24-26 dB PSNR (published autoencoder
  benchmarks), and generated images reconstruct a few dB better. Run
  ``scripts/calibrate_thresholds.py`` on a labelled folder to fit them.

Known limits: the test only covers generators that share (or nearly share)
the autoencoder used here; strong JPEG compression of a generated image adds
blocking the VAE does not reproduce, so the signal is down-weighted for
low-quality JPEGs; AEROBLADE uses an LPIPS distance, which needs VGG weights
we cannot assume are present, so plain MSE is used.

The earlier version also reported a "KL to the N(0, I) prior". That is not a
valid test: generated images come from latents produced by the diffusion
sampler, not drawn from the VAE prior, and SD latents are not unit-variance
(they are rescaled by 0.18215 before diffusion). With a near-zero posterior
variance, KL per element is dominated by mu^2 / 2 and is large for every
image. The ``kl_score`` key is kept for API compatibility and is now None.

Signal 2: Hugging Face image classifier
---------------------------------------
A ViT fine-tuned on real vs AI images, called through the HF Inference API.
Label names differ between models; they are parsed by token so that both
"artificial"/"human" and "FAKE"/"REAL" style outputs work, and the AI
probability is renormalised over the labels returned.

Configuration (environment variables)
-------------------------------------
TRUSTCHECK_VAE_MODEL, TRUSTCHECK_VAE_REVISION (optional commit hash or tag
to pin the weights), TRUSTCHECK_DISABLE_VAE, TRUSTCHECK_VAE_TILE,
TRUSTCHECK_VAE_MAX_TILES, TRUSTCHECK_VAE_PATCH, TRUSTCHECK_VAE_TEXTURE_STD,
TRUSTCHECK_VAE_PSNR_CENTER, TRUSTCHECK_VAE_PSNR_SCALE, TRUSTCHECK_VAE_MAX_PROB,
TRUSTCHECK_VAE_MIN_PROB,
TRUSTCHECK_VAE_MIN_JPEG_QUALITY, TRUSTCHECK_VAE_RETRY_SEC,
TRUSTCHECK_TORCH_THREADS, TRUSTCHECK_HF_MODELS, TRUSTCHECK_HF_TIMEOUT,
TRUSTCHECK_DISABLE_HF, TRUSTCHECK_HF_ALLOW_ANONYMOUS, TRUSTCHECK_HF_MAX_PROB, TRUSTCHECK_W_HF,
TRUSTCHECK_W_VAE.
"""

from __future__ import annotations

import contextlib
import io
import logging
import math
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np

from forensics_math import (
    DecodedImage,
    ImageDecodeError,
    Signal,
    decode_image,
    env_float,
    env_int,
    finite_or_none,
    fuse_log_odds,
    logistic_score,
    prob_to_verdict,
    shrink_prob,
)

logger = logging.getLogger("trustcheck.latent_manifold")

_MODEL_ID = os.getenv("TRUSTCHECK_VAE_MODEL", "stabilityai/sd-vae-ft-mse")

_DEFAULT_HF_MODELS = ["Organika/sdxl-detector", "umm-maybe/AI-image-detector"]
_HF_MODELS = [
    m.strip() for m in os.getenv("TRUSTCHECK_HF_MODELS", ",".join(_DEFAULT_HF_MODELS)).split(",") if m.strip()
]


def _cfg() -> dict[str, float]:
    """Tunable parameters, read at call time so they can be changed live."""
    tile = max(64, (env_int("TRUSTCHECK_VAE_TILE", 256) // 8) * 8)
    patch = max(8, env_int("TRUSTCHECK_VAE_PATCH", 32))
    return {
        "tile": tile,
        "max_tiles": max(1, env_int("TRUSTCHECK_VAE_MAX_TILES", 4)),
        "patch": min(patch, tile),
        "texture_std": env_float("TRUSTCHECK_VAE_TEXTURE_STD", 0.02),
        "psnr_center": env_float("TRUSTCHECK_VAE_PSNR_CENTER", 27.0),
        "psnr_scale": max(0.1, env_float("TRUSTCHECK_VAE_PSNR_SCALE", 1.5)),
        "max_prob": env_float("TRUSTCHECK_VAE_MAX_PROB", 0.85),
        # one-sided test: see the module docstring
        "min_prob": env_float("TRUSTCHECK_VAE_MIN_PROB", 0.42),
        "min_side": 64,
        # below this JPEG quality, compression blocking dominates the error
        "jpeg_quality_reliable": env_int("TRUSTCHECK_VAE_MIN_JPEG_QUALITY", 90),
        "w_hf": env_float("TRUSTCHECK_W_HF", 0.65),
        "hf_max_prob": env_float("TRUSTCHECK_HF_MAX_PROB", 0.99),
        "w_vae": env_float("TRUSTCHECK_W_VAE", 0.35),
    }


# ---------------------------------------------------------------------------
# VAE loading (lazy, thread-safe, with a negative cache)
# ---------------------------------------------------------------------------

_vae_model = None
_vae_lock = threading.Lock()  # guards loading
_infer_lock = threading.Lock()  # one VAE forward at a time: CPU cores are shared
_vae_failed_at: float | None = None
_vae_fail_reason: str = ""
_threads_configured = False


def _configure_torch_threads(torch) -> None:
    global _threads_configured
    if _threads_configured:
        return
    n = env_int("TRUSTCHECK_TORCH_THREADS", min(4, os.cpu_count() or 1))
    with contextlib.suppress(Exception):
        torch.set_num_threads(max(1, n))
    _threads_configured = True


def set_vae_model(model) -> None:
    """Inject a VAE (any diffusers AutoencoderKL-like module). Used by tests
    and by deployments that load weights from a local path themselves."""
    global _vae_model, _vae_failed_at, _vae_fail_reason
    with _vae_lock:
        _vae_model = model.eval() if model is not None else None
        _vae_failed_at = None
        _vae_fail_reason = ""


def _load_vae():
    """Load the VAE once. Failures are remembered for TRUSTCHECK_VAE_RETRY_SEC
    so an offline server does not retry a slow download on every request."""
    global _vae_model, _vae_failed_at, _vae_fail_reason
    if _vae_model is not None:
        return _vae_model
    if os.getenv("TRUSTCHECK_DISABLE_VAE", "").lower() in ("1", "true", "yes"):
        _vae_fail_reason = "disabled by TRUSTCHECK_DISABLE_VAE"
        return None
    retry_after = env_float("TRUSTCHECK_VAE_RETRY_SEC", 600.0)
    if _vae_failed_at is not None and time.monotonic() - _vae_failed_at < retry_after:
        return None

    with _vae_lock:
        if _vae_model is not None:
            return _vae_model
        if _vae_failed_at is not None and time.monotonic() - _vae_failed_at < retry_after:
            return None
        try:
            import torch
            from diffusers import AutoencoderKL

            _configure_torch_threads(torch)
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            logger.info("Loading VAE %s on %s", _MODEL_ID, device)
            # float32 everywhere: fp16 VAEs overflow to NaN on some inputs and
            # the error statistic needs full precision.
            kwargs: dict[str, Any] = {"torch_dtype": torch.float32}
            revision = (os.getenv("TRUSTCHECK_VAE_REVISION") or "").strip()
            if revision:
                # Pin the weights to a reviewed commit instead of the moving "main".
                kwargs["revision"] = revision
            vae = AutoencoderKL.from_pretrained(_MODEL_ID, **kwargs)
            _vae_model = vae.to(device).eval()
            _vae_failed_at = None
            return _vae_model
        except Exception as exc:
            _vae_failed_at = time.monotonic()
            _vae_fail_reason = str(exc)[:300]
            logger.warning("VAE unavailable: %s", _vae_fail_reason)
            return None


def preload_models() -> bool:
    """
    Warm the VAE so the first request does not pay for loading it. Called in
    the background at startup when PRELOAD_MODELS is on; never raises, and a
    failure (no torch, no network) is remembered by the negative cache.
    """
    try:
        return _load_vae() is not None
    except Exception as exc:
        logger.info("VAE preload skipped: %s", type(exc).__name__)
        return False


# ---------------------------------------------------------------------------
# Tiling
# ---------------------------------------------------------------------------


def _luma(rgb: np.ndarray) -> np.ndarray:
    """ITU-R BT.601 luma in [0, 1] as float32."""
    rgb = rgb.astype(np.float32, copy=False)
    return (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]) / 255.0


def select_tiles(
    rgb: np.ndarray, tile: int, max_tiles: int, min_side: int = 64
) -> list[tuple[int, int, int, int]]:
    """
    Choose up to ``max_tiles`` non-overlapping native-resolution crops.

    Returns (y, x, h, w) boxes, all with the same h and w (multiples of 8).
    Small images get one centred crop of the largest multiple-of-8 size.
    Large images are split into a centred grid of ``tile``-sized cells and
    the cells with the highest luminance standard deviation are kept, since
    textured content is where generated and camera images differ.
    """
    H, W = rgb.shape[:2]
    if min(H, W) < min_side:
        return []
    th = min(tile, (H // 8) * 8)
    tw = min(tile, (W // 8) * 8)
    if th < tile or tw < tile:
        return [((H - th) // 2, (W - tw) // 2, th, tw)]

    ny, nx = H // tile, W // tile
    y0, x0 = (H - ny * tile) // 2, (W - nx * tile) // 2
    boxes, scores = [], []
    for iy in range(ny):
        band = _luma(rgb[y0 + iy * tile : y0 + (iy + 1) * tile, x0 : x0 + nx * tile])
        stds = band.reshape(tile, nx, tile).std(axis=(0, 2))
        for ix in range(nx):
            boxes.append((y0 + iy * tile, x0 + ix * tile, tile, tile))
            scores.append(float(stds[ix]))
    order = sorted(range(len(boxes)), key=lambda i: (-scores[i], i))[:max_tiles]
    return [boxes[i] for i in sorted(order)]


# ---------------------------------------------------------------------------
# Reconstruction statistics
# ---------------------------------------------------------------------------


def reconstruction_stats(x, rec, patch: int, texture_std: float) -> dict[str, Any]:
    """
    Error statistics between inputs and reconstructions, both (N, 3, H, W)
    tensors in [-1, 1].

    Squared error is measured on [0, 1] pixels, e = ((x - x_hat) / 2)^2,
    averaged over channels, then average-pooled into patch x patch cells.
    """
    import torch
    import torch.nn.functional as F

    x01 = (x.clamp(-1, 1) + 1.0) * 0.5
    r01 = (rec.clamp(-1, 1) + 1.0) * 0.5
    err = (x01 - r01).pow(2).mean(dim=1, keepdim=True)  # (N,1,H,W)
    k = int(min(patch, x.shape[-2], x.shape[-1]))
    patch_mse = F.avg_pool2d(err, kernel_size=k, stride=k).flatten()

    luma = 0.299 * x01[:, 0:1] + 0.587 * x01[:, 1:2] + 0.114 * x01[:, 2:3]
    mean = F.avg_pool2d(luma, k, k)
    patch_var = (F.avg_pool2d(luma * luma, k, k) - mean * mean).clamp_min(0).flatten()
    patch_std = patch_var.sqrt()

    textured = patch_std >= texture_std
    n_patches = int(patch_mse.numel())
    n_textured = int(textured.sum().item())
    use_textured = n_textured >= max(4, n_patches // 10)
    pool = patch_mse[textured] if use_textured else patch_mse

    pm = pool.double().cpu().numpy()
    p10, p50, p90 = (float(v) for v in np.percentile(pm, [10, 50, 90]))
    robust_psnr = -10.0 * math.log10(max(p50, 1e-10))

    # Content-normalised view of the same quantity: per-patch SNR between
    # the patch variance and its reconstruction error (diagnostic only).
    v = patch_var[textured] if use_textured else patch_var
    e = pool
    recon_snr_db = float((10.0 * torch.log10((v + 1e-6) / (e + 1e-10))).median().item())

    mse_legacy = float((x - rec).pow(2).mean().item())  # [-1, 1] scale
    psnr_legacy = 10.0 * math.log10(4.0 / mse_legacy) if mse_legacy > 0 else float("inf")

    return {
        "robust_psnr_db": robust_psnr,
        "patch_mse_p10": p10,
        "patch_mse_p50": p50,
        "patch_mse_p90": p90,
        "recon_snr_db": recon_snr_db,
        "textured_patch_fraction": n_textured / max(1, n_patches),
        "n_patches": n_patches,
        "mse": mse_legacy,
        "psnr": psnr_legacy,
    }


def _unavailable_vae(details: str) -> dict[str, Any]:
    return {
        "vae_verdict": "inconclusive",
        "vae_confidence": 0.0,
        "vae_ai_probability": None,
        "vae_available": False,
        "mse_score": None,
        "psnr_score": None,
        "kl_score": None,
        "details": details,
        "method": "latent_manifold_vae",
        "model": _MODEL_ID,
    }


def _analyze_vae_decoded(decoded: DecodedImage) -> dict[str, Any]:
    cfg = _cfg()
    vae = _load_vae()
    if vae is None:
        return _unavailable_vae(
            f"VAE model unavailable ({_vae_fail_reason or 'not loaded'}). "
            "The reconstruction test was skipped."
        )

    import torch

    rgb = np.asarray(decoded.rgb, dtype=np.uint8)
    boxes = select_tiles(rgb, int(cfg["tile"]), int(cfg["max_tiles"]), int(cfg["min_side"]))
    if not boxes:
        return _unavailable_vae(
            f"Image too small for the reconstruction test ({decoded.width}x{decoded.height})."
        )

    crops = np.stack([rgb[y : y + h, x : x + w] for (y, x, h, w) in boxes])  # (N,h,w,3)
    param = next(vae.parameters())
    batch = torch.from_numpy(np.ascontiguousarray(crops)).to(device=param.device, dtype=torch.float32)
    batch = batch.permute(0, 3, 1, 2).div(127.5).sub(1.0).contiguous()  # [-1, 1]

    try:
        with _infer_lock, torch.inference_mode():
            posterior = vae.encode(batch).latent_dist
            rec = vae.decode(posterior.mode()).sample
            if not bool(torch.isfinite(rec).all()):
                raise FloatingPointError("non-finite reconstruction")
            stats = reconstruction_stats(batch, rec, int(cfg["patch"]), float(cfg["texture_std"]))
    except Exception as exc:
        logger.warning("VAE forward pass failed: %s", exc)
        return _unavailable_vae(f"VAE inference error: {exc}")

    p_raw = logistic_score(stats["robust_psnr_db"], cfg["psnr_center"], cfg["psnr_scale"], True)
    if p_raw is None:
        return _unavailable_vae("VAE reconstruction error is not finite")
    p_ai = min(cfg["max_prob"], max(cfg["min_prob"], p_raw))

    reliability = 1.0
    notes = []
    if decoded.jpeg_quality is not None and decoded.jpeg_quality < cfg["jpeg_quality_reliable"]:
        reliability = 0.5
        notes.append(
            f"JPEG quality ~{decoded.jpeg_quality}: compression artefacts raise the "
            "reconstruction error, so this signal is down-weighted."
        )
    if stats["textured_patch_fraction"] < 0.1:
        reliability *= 0.5
        notes.append("Image is mostly flat, so few patches are informative.")

    verdict, confidence = prob_to_verdict(p_ai)
    psnr_legacy = stats["psnr"]
    details = (
        f"Autoencoder reconstruction: robust PSNR {stats['robust_psnr_db']:.2f} dB over "
        f"{len(boxes)} native-resolution tile(s) "
        f"(centre {cfg['psnr_center']:.1f} dB, scale {cfg['psnr_scale']:.1f} dB) "
        f"-> P(AI) = {p_ai:.2f}. Higher PSNR means the image sits closer to the "
        "autoencoder's output manifold."
    )
    if notes:
        details += " " + " ".join(notes)

    return {
        "vae_verdict": verdict,
        "vae_confidence": confidence,
        "vae_ai_probability": round(p_ai, 4),
        "vae_available": True,
        "vae_reliability": reliability,
        "mse_score": round(stats["mse"], 6),
        "psnr_score": round(psnr_legacy, 4) if math.isfinite(psnr_legacy) else 999.0,
        "kl_score": None,
        "robust_psnr_db": round(stats["robust_psnr_db"], 3),
        "recon_snr_db": round(stats["recon_snr_db"], 3),
        "patch_error_percentiles": {
            "p10": stats["patch_mse_p10"],
            "p50": stats["patch_mse_p50"],
            "p90": stats["patch_mse_p90"],
        },
        "textured_patch_fraction": round(stats["textured_patch_fraction"], 3),
        "tiles_used": len(boxes),
        "tile_size": [boxes[0][2], boxes[0][3]],
        "jpeg_quality": decoded.jpeg_quality,
        "thresholds": {
            "psnr_center_db": cfg["psnr_center"],
            "psnr_scale_db": cfg["psnr_scale"],
            "max_prob": cfg["max_prob"],
            "min_prob": cfg["min_prob"],
        },
        "details": details,
        "method": "latent_manifold_vae",
        "model": _MODEL_ID,
    }


def analyze_with_vae(image_bytes: bytes) -> dict[str, Any]:
    """
    Run the reconstruction-distance test on raw image bytes.

    Keys: vae_verdict, vae_confidence, vae_ai_probability, vae_available,
    mse_score (legacy, [-1, 1] scale), psnr_score (legacy whole-tile PSNR),
    kl_score (always None, kept for compatibility), robust_psnr_db,
    patch_error_percentiles, details, method, model.
    """
    try:
        decoded = decode_image(image_bytes)
    except ImageDecodeError as exc:
        return _unavailable_vae(f"Image preprocessing failed: {exc}")
    return _analyze_vae_decoded(decoded)


# ---------------------------------------------------------------------------
# Hugging Face classifier
# ---------------------------------------------------------------------------

_AI_TOKENS = {
    "artificial",
    "ai",
    "fake",
    "generated",
    "synthetic",
    "aigenerated",
    "aigc",
    "deepfake",
    "sd",
    "sdxl",
    "midjourney",
    "dalle",
    "diffusion",
    "gan",
    "machine",
    "computer",
    "manipulated",
}
_REAL_TOKENS = {
    "human",
    "real",
    "authentic",
    "natural",
    "nature",
    "photo",
    "photograph",
    "genuine",
    "original",
    "camera",
}
_NEGATIONS = {"not", "non", "no"}


def _label_kind(label: str) -> str | None:
    """Return 'ai', 'real' or None for an arbitrary classifier label."""
    tokens = [t for t in re.split(r"[^a-z0-9]+", label.lower()) if t]
    if not tokens:
        return None
    joined = "".join(tokens)
    has_neg = any(t in _NEGATIONS for t in tokens)
    is_ai = any(t in _AI_TOKENS for t in tokens) or joined in _AI_TOKENS
    is_real = any(t in _REAL_TOKENS for t in tokens) or joined in _REAL_TOKENS
    if has_neg and is_ai and not is_real:
        return "real"
    if has_neg and is_real and not is_ai:
        return "ai"
    if is_ai and not is_real:
        return "ai"
    if is_real and not is_ai:
        return "real"
    return None


def _item_field(item, key):
    if isinstance(item, dict):
        return item.get(key)
    value = getattr(item, key, None)
    if value is None:
        try:
            value = item[key]
        except Exception:
            value = None
    return value


def parse_ai_probability(raw: Any) -> float | None:
    """
    Turn a classifier response (list of {label, score}) into P(AI).

    If both AI-type and real-type labels are present the AI mass is
    renormalised, p = sum(ai) / (sum(ai) + sum(real)), which also corrects
    for top-k truncation. With only one side present we use p = sum(ai) or
    p = 1 - sum(real). Unknown labels (e.g. LABEL_0) give None.
    """
    if raw is None or isinstance(raw, (str, bytes)):
        return None
    if isinstance(raw, dict):
        raw = [raw]
    try:
        items = list(raw)
    except TypeError:
        return None
    if items and isinstance(items[0], (list, tuple)):
        # some endpoints wrap the list once more
        return parse_ai_probability(items[0])

    ai_mass = real_mass = 0.0
    seen_ai = seen_real = False
    for item in items:
        label = _item_field(item, "label")
        score = finite_or_none(_item_field(item, "score"))
        if label is None or score is None or score < 0:
            continue
        kind = _label_kind(str(label))
        if kind == "ai":
            ai_mass += score
            seen_ai = True
        elif kind == "real":
            real_mass += score
            seen_real = True
    if seen_ai and seen_real:
        total = ai_mass + real_mass
        return None if total <= 0 else min(1.0, max(0.0, ai_mass / total))
    if seen_ai:
        return min(1.0, max(0.0, ai_mass))
    if seen_real:
        return min(1.0, max(0.0, 1.0 - real_mass))
    return None


def _prepare_upload(image_bytes: bytes) -> bytes:
    """Large files are downscaled before upload: the classifiers work at
    224-512 px anyway and multi-megabyte uploads only add latency."""
    limit = env_int("TRUSTCHECK_HF_MAX_UPLOAD_BYTES", 4_000_000)
    if len(image_bytes) <= limit:
        return image_bytes
    try:
        img = decode_image(image_bytes).rgb.copy()
        img.thumbnail((2048, 2048))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=95)
        return buf.getvalue()
    except Exception:
        return image_bytes


def _hf_classify_raw(image_bytes: bytes, model_id: str, token: str | None):
    """Single HF Inference API call. Kept separate so tests can replace it."""
    from huggingface_hub import InferenceClient

    timeout = env_float("TRUSTCHECK_HF_TIMEOUT", 20.0)
    client = InferenceClient(token=token or None, timeout=timeout)
    return client.image_classification(image=image_bytes, model=model_id)


def _hf_unavailable(details: str) -> dict[str, Any]:
    return {
        "hf_verdict": "inconclusive",
        "hf_confidence": 0.0,
        "hf_ai_score": None,
        "hf_available": False,
        "details": f"HF Classifier unavailable: {details}",
        "method": "hf_api_classifier",
    }


def _truthy_env(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in ("1", "true", "yes", "on")


def analyze_with_hf_classifier(image_bytes: bytes) -> dict[str, Any]:
    """
    Classify the image with the first HF model that answers with labels we
    understand. Keys: hf_verdict, hf_confidence, hf_ai_score (P(AI) or None),
    hf_available, details, method, raw_response.

    The raw bytes are sent directly (no temporary file).
    """
    if _truthy_env("TRUSTCHECK_DISABLE_HF"):
        return _hf_unavailable("disabled by TRUSTCHECK_DISABLE_HF")
    token = os.getenv("HF_API_KEY") or os.getenv("HF_TOKEN") or ""
    if not token and not _truthy_env("TRUSTCHECK_HF_ALLOW_ANONYMOUS"):
        return _hf_unavailable("no HF_API_KEY / HF_TOKEN configured")
    if not image_bytes:
        return _hf_unavailable("empty image")

    payload = _prepare_upload(image_bytes)
    errors = []
    for model_id in _HF_MODELS:
        try:
            raw = _hf_classify_raw(payload, model_id, token)
        except Exception as exc:
            errors.append(f"{model_id}: {str(exc)[:160]}")
            logger.warning("HF classifier %s failed: %s", model_id, exc)
            continue
        p_ai = parse_ai_probability(raw)
        if p_ai is None:
            errors.append(f"{model_id}: unrecognised labels")
            continue
        verdict, confidence = prob_to_verdict(p_ai)
        return {
            "hf_verdict": verdict,
            "hf_confidence": confidence,
            "hf_ai_score": round(p_ai, 4),
            "hf_available": True,
            "details": f"HF Classifier ({model_id}): AI probability = {p_ai:.1%}",
            "method": f"hf_api_classifier:{model_id}",
            "raw_response": str(raw)[:500],
        }
    return _hf_unavailable("; ".join(errors) or "no model configured")


# ---------------------------------------------------------------------------
# Fusion
# ---------------------------------------------------------------------------

_hf_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="hf-classifier")


def math_signals(
    hf: dict[str, Any], vae: dict[str, Any], cfg: dict[str, float] | None = None
) -> list[Signal]:
    """The two detector outputs as fusion signals (weights before renormalising)."""
    cfg = cfg or _cfg()
    reliability = finite_or_none(vae.get("vae_reliability"))
    vae_w = cfg["w_vae"] * (1.0 if reliability is None else reliability)
    p_hf = finite_or_none(hf.get("hf_ai_score"))
    if p_hf is not None:
        # a 0.9999 from one classifier would otherwise carry logit 9 and
        # silence every other detector
        p_hf = shrink_prob(p_hf, cfg["hf_max_prob"])
    return [
        Signal("hf_classifier", p_hf, cfg["w_hf"]),
        Signal("vae_reconstruction", finite_or_none(vae.get("vae_ai_probability")), vae_w),
    ]


def analyze_math_combined(image_bytes: bytes) -> dict[str, Any]:
    """
    Run the HF classifier (network, in a worker thread) and the VAE test
    (CPU) concurrently and fuse them in log-odds space:

        P = sigmoid( (w_hf * logit(p_hf) + w_vae * r * logit(p_vae))
                     / (w_hf + w_vae * r) )

    where r is the VAE reliability (0.5 for low-quality JPEGs). A detector
    that is unavailable drops out of both sums instead of counting as 0.5.
    """
    cfg = _cfg()
    hf_future = _hf_pool.submit(analyze_with_hf_classifier, image_bytes)
    try:
        vae = analyze_with_vae(image_bytes)
    except Exception as exc:  # never let the VAE kill the request
        vae = _unavailable_vae(f"VAE error: {exc}")
    try:
        hf = hf_future.result(timeout=env_float("TRUSTCHECK_HF_TOTAL_TIMEOUT", 60.0))
    except Exception as exc:
        hf = _hf_unavailable(str(exc)[:200] or type(exc).__name__)

    signals = math_signals(hf, vae, cfg)
    fused, _ = fuse_log_odds(signals)
    used = [s for s in signals if s.available]
    if used:
        wsum = sum(s.weight for s in used)
        method_note = " + ".join(f"{s.name}({s.weight / wsum:.0%})" for s in used)
    else:
        method_note = "no math signal available"
    verdict, confidence = prob_to_verdict(fused)

    return {
        "vae_verdict": vae.get("vae_verdict"),
        "vae_confidence": vae.get("vae_confidence"),
        "vae_ai_probability": vae.get("vae_ai_probability"),
        "vae_available": bool(vae.get("vae_available")),
        "mse_score": vae.get("mse_score"),
        "psnr_score": vae.get("psnr_score"),
        "robust_psnr_db": vae.get("robust_psnr_db"),
        "kl_score": vae.get("kl_score"),
        "hf_verdict": hf.get("hf_verdict"),
        "hf_confidence": hf.get("hf_confidence"),
        "hf_ai_score": hf.get("hf_ai_score"),
        "hf_available": bool(hf.get("hf_available")),
        "fused_verdict": verdict,
        "fused_confidence": confidence,
        "fused_risk_score": round(fused, 3) if fused is not None else None,
        "fused_ai_probability": round(fused, 4) if fused is not None else None,
        "signals": [
            {
                "name": s.name,
                "probability": s.probability,
                "weight": round(s.weight, 4),
                "available": s.available,
            }
            for s in signals
        ],
        "method": method_note,
        "details": f"[HF Classifier] {hf.get('details', '')} | [VAE Manifold] {vae.get('details', '')}",
        "model": _MODEL_ID,
        "vae_analysis": vae,
    }


if __name__ == "__main__":
    import json
    import sys

    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")
    if len(sys.argv) < 2:
        print("Usage: python latent_manifold_detector.py <image> [<image> ...]")
        sys.exit(1)
    for path in sys.argv[1:]:
        try:
            with open(path, "rb") as fh:
                data = fh.read()
        except OSError as exc:
            print(f"{path}: {exc}")
            continue
        res = analyze_math_combined(data)
        res.pop("vae_analysis", None)
        print(path)
        print(json.dumps(res, indent=2, default=str))
