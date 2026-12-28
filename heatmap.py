"""
Error Level Analysis (ELA) heatmap.

ELA re-compresses the image at a known JPEG quality q and looks at the
per-pixel difference |x - JPEG_q(x)|. Regions that share the image's
compression history converge to a similar error level; a region pasted in
from elsewhere, or re-touched after the last save, often sits at a different
level and shows up as a local hot (or cold) spot.

What this module computes
-------------------------
* ``ela_raw``: max over RGB channels of |x - JPEG_q(x)|, in grey levels.
* Legacy display scale (unchanged so the UI and PDF keep working):
  ``ela_norm = clip(15 * ela_raw, 0, 255) / 255``; ``ela_mean``, ``ela_max``
  and ``grid_scores`` (3 x 3 cell means) are taken on that scale.
* Block statistics on 16 x 16 blocks (aligned with the JPEG MCU grid).
  Raw ELA grows with local detail (edges, text, foliage), which is the main
  cause of ELA false positives. We therefore regress the block log error on
  the block log detail level,

      log(1 + e_b) = a + b * log(1 + d_b) + r_b,     d_b = mean |Laplacian(luma)|

  Outliers are scored with the modified z-score
  z(v) = (v - median(v)) / (1.4826 * MAD(v)). A block is anomalous when its
  raw log error has z > ``Z_THRESHOLD`` (3.5, Iglewicz & Hoaglin), its
  detail-compensated residual r_b still has z > 1.0 (the excess is not just
  texture), and its raw error is above a small absolute floor.
* A 3 x 3 cell is a hotspot when its share of anomalous blocks is at least
  ``HOTSPOT_FRACTION`` and at least twice the image-wide share, i.e. the
  anomaly is localised rather than spread over the whole picture.
* ``manipulation_score`` in [0, 1]: 0 without hotspots, otherwise a bounded
  heuristic from the anomalous area inside hotspot cells. It is evidence of
  local editing only; a clean ELA says nothing about whether an image is
  AI-generated (generated images usually have very uniform ELA).

The analysis runs at native resolution in horizontal strips, so large images
do not need several full-size float copies in memory. Only the rendered
figure is downscaled. Rendering uses matplotlib's object API, not pyplot,
because pyplot's global state is not thread-safe and the API runs analyses
in a thread pool.
"""

from __future__ import annotations

import base64
import io
import logging
from typing import Any

import numpy as np
from PIL import Image

from forensics_math import (
    ImageDecodeError,
    clamp,
    decode_image,
    env_float,
    env_int,
    robust_z,
)

logger = logging.getLogger("trustcheck.heatmap")

AMPLIFY = 15  # legacy display gain
BLOCK = 16
Z_THRESHOLD = 3.5
LABELS = [
    ["Top-Left", "Top-Center", "Top-Right"],
    ["Mid-Left", "Mid-Center", "Mid-Right"],
    ["Bot-Left", "Bot-Center", "Bot-Right"],
]


def _cfg() -> dict[str, float]:
    return {
        "quality": int(clamp(env_int("TRUSTCHECK_ELA_QUALITY", 90), 50, 99)),
        "hotspot_fraction": env_float("TRUSTCHECK_ELA_HOTSPOT_FRACTION", 0.15),
        "z_threshold": env_float("TRUSTCHECK_ELA_Z", Z_THRESHOLD),
        "z_residual": env_float("TRUSTCHECK_ELA_Z_RESIDUAL", 1.0),
        "min_block_error": env_float("TRUSTCHECK_ELA_MIN_BLOCK_ERROR", 1.0),  # grey levels
        "max_manipulation": env_float("TRUSTCHECK_ELA_MAX_MANIPULATION", 0.75),
        "render_max_side": env_int("TRUSTCHECK_ELA_RENDER_MAX_SIDE", 1024),
    }


def generate_heatmap(image_bytes: bytes, render: bool = True) -> dict[str, Any]:
    """
    Run ELA on the image.

    Returns: heatmap_image_bytes, heatmap_image_base64, grid_scores,
    overall_assessment, hotspots, ela_max, ela_mean, method, plus
    hotspot_cells, manipulation_score, block statistics and JPEG metadata.
    """
    try:
        return _run_ela(image_bytes, render=render)
    except Exception as exc:
        if not isinstance(exc, ImageDecodeError):
            logger.exception("ELA failed")
        return {
            "heatmap_image_bytes": None,
            "heatmap_image_base64": "",
            "grid_scores": [[0.0] * 3 for _ in range(3)],
            "overall_assessment": f"ELA analysis failed: {exc}",
            "hotspots": [],
            "hotspot_cells": [],
            "manipulation_score": None,
            "ela_max": 0.0,
            "ela_mean": 0.0,
            "method": "ela_failed",
            "error": str(exc),
        }


def _resave(img: Image.Image, quality: int, subsampling: int | None) -> Image.Image:
    buf = io.BytesIO()
    # Match the source chroma subsampling when known; for lossless sources
    # use 4:4:4 so chroma subsampling does not light up every colour edge.
    sub = subsampling if subsampling in (0, 1, 2) else 0
    img.save(buf, format="JPEG", quality=quality, subsampling=sub)
    buf.seek(0)
    out = Image.open(buf)
    out.load()
    return out.convert("RGB")


def _ela_raw(orig: np.ndarray, resaved: np.ndarray, strip: int = 512) -> np.ndarray:
    """max_c |orig - resaved| as uint8, computed in strips to bound memory."""
    H = orig.shape[0]
    out = np.empty(orig.shape[:2], dtype=np.uint8)
    for y in range(0, H, strip):
        a = orig[y : y + strip].astype(np.int16)
        b = resaved[y : y + strip].astype(np.int16)
        out[y : y + strip] = np.abs(a - b).max(axis=2).astype(np.uint8)
    return out


def _block_means(a: np.ndarray, block: int) -> np.ndarray:
    hb, wb = a.shape[0] // block, a.shape[1] // block
    v = a[: hb * block, : wb * block].astype(np.float32)
    return v.reshape(hb, block, wb, block).mean(axis=(1, 3))


def _detail_block_means(rgb: np.ndarray, block: int, strip_blocks: int = 32) -> np.ndarray:
    """
    Block means of |4-neighbour Laplacian| of luma, computed strip by strip
    (with a one-row halo) so no full-size float image is ever allocated.
    """
    H, W = rgb.shape[:2]
    hb, wb = H // block, W // block
    out = np.zeros((hb, wb), dtype=np.float32)
    rows = block * strip_blocks
    for by in range(0, hb, strip_blocks):
        y = by * block
        y_end = min(hb * block, y + rows)
        y0, y1 = max(0, y - 1), min(H, y_end + 1)
        chunk = rgb[y0:y1].astype(np.float32)
        luma = 0.299 * chunk[..., 0] + 0.587 * chunk[..., 1] + 0.114 * chunk[..., 2]
        p = np.pad(luma, 1, mode="edge")
        lap = np.abs(4 * p[1:-1, 1:-1] - p[:-2, 1:-1] - p[2:, 1:-1] - p[1:-1, :-2] - p[1:-1, 2:])
        lap = lap[y - y0 : y - y0 + (y_end - y), : wb * block]
        n = lap.shape[0] // block
        out[by : by + n] = lap.reshape(n, block, wb, block).mean(axis=(1, 3))
    return out


def _cell_slices(H: int, W: int):
    for r in range(3):
        for c in range(3):
            yield (
                r,
                c,
                slice(r * H // 3, max((r + 1) * H // 3, r * H // 3 + 1)),
                slice(c * W // 3, max((c + 1) * W // 3, c * W // 3 + 1)),
            )


def block_anomalies(
    ela_raw: np.ndarray, rgb: np.ndarray, cfg: dict[str, float], block: int = BLOCK
) -> dict[str, Any]:
    """Texture-compensated robust outlier detection on block ELA."""
    if min(ela_raw.shape) < 2 * block:
        block = 8
    if min(ela_raw.shape) < 2 * block:
        return {"available": False, "block": block}

    e = _block_means(ela_raw, block)
    d = _detail_block_means(rgb, block)
    le, ld = np.log1p(e), np.log1p(d)

    slope, intercept = 0.0, float(np.median(le))
    if ld.size >= 8 and float(np.std(ld)) > 1e-3:
        slope, intercept = (float(v) for v in np.polyfit(ld.ravel(), le.ravel(), 1))
        slope = max(0.0, slope)  # more detail never *lowers* expected error
    resid = le - (intercept + slope * ld)
    # floors: differences below ~5% relative error are never interesting
    z_raw = robust_z(le.ravel(), floor=0.05).reshape(le.shape)
    z = robust_z(resid.ravel(), floor=0.05).reshape(resid.shape)
    # A block must stand out in raw error *and* not be fully explained by
    # its detail level. Requiring only the first flags every textured area;
    # requiring a large compensated z misses splices whose content is also
    # more detailed than the background (the regression absorbs them).
    anomalous = (z_raw > cfg["z_threshold"]) & (z > cfg["z_residual"]) & (e > cfg["min_block_error"])
    return {
        "available": True,
        "block": block,
        "block_error": e,
        "z": z_raw,
        "z_residual": z,
        "anomalous": anomalous,
        "texture_slope": slope,
        "global_fraction": float(anomalous.mean()) if anomalous.size else 0.0,
    }


def _run_ela(image_bytes: bytes, render: bool = True) -> dict[str, Any]:
    cfg = _cfg()
    decoded = decode_image(image_bytes)
    orig_img = decoded.rgb
    orig = np.asarray(orig_img, dtype=np.uint8)
    resaved = np.asarray(_resave(orig_img, int(cfg["quality"]), decoded.jpeg_subsampling), dtype=np.uint8)

    raw = _ela_raw(orig, resaved)
    del resaved
    H, W = raw.shape

    # Legacy display scale clip(15 * raw, 0, 255) / 255, applied through a
    # lookup table; statistics come from the 256-bin histogram of raw, so no
    # full-size wider-typed copy is needed.
    lut = np.minimum(np.arange(256) * AMPLIFY, 255).astype(np.uint8)
    hist = np.bincount(raw.ravel(), minlength=256).astype(np.float64)
    total = hist.sum()
    ela_mean = float((hist * lut).sum() / total) / 255.0
    ela_max = float(lut[int(raw.max())]) / 255.0
    ela_p99 = float(lut[int(np.searchsorted(np.cumsum(hist), 0.99 * total))]) / 255.0

    grid_scores: list[list[float]] = [[0.0] * 3 for _ in range(3)]
    for r, c, rs, cs in _cell_slices(H, W):
        cell = raw[rs, cs]
        if cell.size:
            ch = np.bincount(cell.ravel(), minlength=256)
            grid_scores[r][c] = round(float((ch * lut).sum() / cell.size) / 255.0, 3)

    blocks = block_anomalies(raw, orig, cfg)
    hotspots: list[str] = []
    hotspot_cells: list[dict[str, Any]] = []
    manipulation = 0.0
    global_frac = 0.0
    if blocks["available"]:
        an = blocks["anomalous"]
        z = blocks["z"]
        hb, wb = an.shape
        global_frac = blocks["global_fraction"]
        hot_area = 0
        for r, c, _, _ in _cell_slices(hb, wb):
            rs = slice(r * hb // 3, max((r + 1) * hb // 3, r * hb // 3 + 1))
            cs = slice(c * wb // 3, max((c + 1) * wb // 3, c * wb // 3 + 1))
            cell_an = an[rs, cs]
            if cell_an.size == 0:
                continue
            frac = float(cell_an.mean())
            if frac >= cfg["hotspot_fraction"] and frac >= 2.0 * global_frac:
                hot_area += int(cell_an.sum())
                peak_z = float(z[rs, cs].max())
                hotspot_cells.append(
                    {
                        "row": r,
                        "col": c,
                        "label": LABELS[r][c],
                        "score": grid_scores[r][c],
                        "anomalous_fraction": round(frac, 3),
                        "peak_robust_z": round(peak_z, 2),
                    }
                )
                hotspots.append(
                    f"{LABELS[r][c]} — ELA score {grid_scores[r][c]:.0%} "
                    f"({frac:.0%} of blocks inconsistent with the rest of the image, "
                    f"peak z={peak_z:.1f})"
                )
        if hotspot_cells:
            area = hot_area / an.size
            localisation = 1.0 - min(1.0, global_frac * 2.0)
            manipulation = 0.35 + 0.5 * min(1.0, area / 0.05) * max(0.0, localisation)
            if decoded.format != "JPEG":
                # without a prior JPEG history, error differences mostly track
                # content rather than edits
                manipulation *= 0.6
            manipulation = round(min(cfg["max_manipulation"], manipulation), 3)

    source_note = ""
    if decoded.format != "JPEG":
        source_note = (
            f" Source is {decoded.format or 'not JPEG'} (no JPEG history), so ELA is less informative."
        )
    elif decoded.jpeg_quality is not None:
        source_note = f" Estimated original JPEG quality: {decoded.jpeg_quality}."

    if hotspot_cells:
        overall = (
            f"Localised ELA inconsistencies in {len(hotspot_cells)} region(s) "
            f"(mean={ela_mean:.1%}). These areas compress differently from the rest of "
            "the image, which is consistent with local editing or compositing."
        )
    elif ela_mean < 0.04:
        overall = (
            "ELA is uniform and low; no region stands out from the rest of "
            "the image, so there is no sign of local editing."
        )
    else:
        overall = (
            f"ELA level is moderate (mean={ela_mean:.1%}) but uniform across the image; "
            "this reflects detail or compression level rather than a local edit."
        )
    overall += source_note

    heatmap_bytes = None
    if render:
        heatmap_bytes = _render_ela_overlay(
            orig_img, lut[raw], grid_scores, LABELS, hotspot_cells, int(cfg["render_max_side"])
        )

    return {
        "heatmap_image_bytes": heatmap_bytes,
        "heatmap_image_base64": base64.b64encode(heatmap_bytes).decode("ascii") if heatmap_bytes else "",
        "grid_scores": grid_scores,
        "overall_assessment": overall,
        "hotspots": hotspots,
        "hotspot_cells": hotspot_cells,
        "manipulation_score": manipulation,
        "anomalous_block_fraction": round(global_frac, 4),
        "texture_slope": round(float(blocks.get("texture_slope", 0.0)), 3) if blocks["available"] else None,
        "ela_max": round(ela_max, 4),
        "ela_mean": round(ela_mean, 4),
        "ela_p99": round(ela_p99, 4),
        "ela_raw_mean": round(float(raw.mean()), 3),
        "resave_quality": cfg["quality"],
        "source_format": decoded.format,
        "estimated_jpeg_quality": decoded.jpeg_quality,
        "image_size": [W, H],
        "method": "ela_local",
    }


def _render_ela_overlay(
    orig: Image.Image,
    amp: np.ndarray,
    grid_scores: list,
    labels: list,
    hotspot_cells: list | None = None,
    max_side: int = 1024,
) -> bytes:
    """Side-by-side original / ELA overlay as PNG bytes."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.figure import Figure
    from matplotlib.patches import Rectangle

    W, H = orig.size
    scale = min(1.0, max_side / float(max(W, H)))
    dw, dh = max(1, round(W * scale)), max(1, round(H * scale))
    disp = np.asarray(orig.resize((dw, dh), Image.Resampling.BILINEAR) if scale < 1 else orig)
    ela_img = Image.fromarray(np.ascontiguousarray(amp, dtype=np.uint8), mode="L")
    if scale < 1:
        ela_img = ela_img.resize((dw, dh), Image.Resampling.BOX)  # BOX keeps the block mean
    ela_disp = np.asarray(ela_img, dtype=np.float32) / 255.0

    cmap = LinearSegmentedColormap.from_list(
        "ela_cmap",
        [(0.0, "#00C853"), (0.3, "#FFD600"), (0.6, "#FF9100"), (1.0, "#FF1744")],
    )
    fig = Figure(figsize=(14, 6), dpi=110)
    FigureCanvasAgg(fig)
    fig.patch.set_facecolor("#0E1117")
    ax0, ax1 = fig.subplots(1, 2)

    ax0.imshow(disp)
    ax0.set_title("Original Image", color="#FAFAFA", fontsize=11, fontweight="bold")
    ax0.axis("off")

    ax1.imshow(disp)
    ax1.imshow(ela_disp, cmap=cmap, alpha=0.55, vmin=0, vmax=1)
    for i in range(1, 3):
        ax1.axhline(y=dh * i / 3, color="white", linewidth=0.8, alpha=0.4)
        ax1.axvline(x=dw * i / 3, color="white", linewidth=0.8, alpha=0.4)
    for cell in hotspot_cells or []:
        ax1.add_patch(
            Rectangle(
                (dw * cell["col"] / 3, dh * cell["row"] / 3),
                dw / 3,
                dh / 3,
                fill=False,
                edgecolor="#FF1744",
                linewidth=2.0,
            )
        )
    for r in range(3):
        for c in range(3):
            score = grid_scores[r][c]
            color = "#FF1744" if score > 0.15 else "#FFD600" if score > 0.07 else "#00C853"
            ax1.text(
                dw * (c + 0.5) / 3,
                dh * (r + 0.5) / 3,
                f"{score:.0%}",
                ha="center",
                va="center",
                fontsize=13,
                fontweight="bold",
                color="white",
                bbox=dict(boxstyle="round,pad=0.25", facecolor=color, alpha=0.85),
            )
    ax1.set_title("ELA Forensic Heatmap", color="#FAFAFA", fontsize=11, fontweight="bold")
    ax1.axis("off")

    fig.suptitle(
        "Error Level Analysis — red = high re-compression error · boxed cells = localised inconsistencies",
        color="#B0BEC5",
        fontsize=9,
        y=0.02,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))

    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor="#0E1117", bbox_inches="tight")
    return buf.getvalue()
