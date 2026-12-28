import base64
import io
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from PIL import Image

import heatmap as hm

LEGACY_KEYS = {
    "heatmap_image_bytes",
    "grid_scores",
    "overall_assessment",
    "hotspots",
    "ela_mean",
    "ela_max",
    "method",
}


def _natural(h, w, seed=0, noise=6.0):
    rng = np.random.default_rng(seed)
    base = rng.normal(0, 1, (max(1, h // 8), max(1, w // 8), 3))
    img = Image.fromarray(np.uint8(np.clip(128 + 40 * base, 0, 255))).resize((w, h), Image.BICUBIC)
    arr = np.asarray(img).astype(float) + rng.normal(0, noise, (h, w, 3))
    return Image.fromarray(np.uint8(np.clip(arr, 0, 255)))


def _jpeg(img, q):
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=q)
    return buf.getvalue()


@pytest.fixture(scope="module")
def clean_jpeg():
    return _jpeg(_natural(480, 640), 75)


@pytest.fixture(scope="module")
def spliced_jpeg(clean_jpeg):
    base = Image.open(io.BytesIO(clean_jpeg)).convert("RGB")
    base.paste(_natural(150, 150, seed=5), (440, 300))  # bottom-right, never compressed before
    return _jpeg(base, 95)


def test_output_keys_and_types(clean_jpeg):
    res = hm.generate_heatmap(clean_jpeg)
    assert set(res) >= LEGACY_KEYS
    assert res["method"] == "ela_local"
    assert len(res["grid_scores"]) == 3 and all(len(r) == 3 for r in res["grid_scores"])
    assert 0.0 <= res["ela_mean"] <= res["ela_max"] <= 1.0
    assert res["heatmap_image_bytes"].startswith(b"\x89PNG")
    assert base64.b64decode(res["heatmap_image_base64"]) == res["heatmap_image_bytes"]
    assert res["estimated_jpeg_quality"] == pytest.approx(75, abs=3)


def test_clean_image_has_no_hotspots(clean_jpeg):
    res = hm.generate_heatmap(clean_jpeg, render=False)
    assert res["hotspots"] == [] and res["manipulation_score"] == 0.0
    assert res["heatmap_image_bytes"] is None


def test_splice_is_localised(spliced_jpeg):
    res = hm.generate_heatmap(spliced_jpeg, render=False)
    labels = [c["label"] for c in res["hotspot_cells"]]
    assert "Bot-Right" in labels
    assert all(lbl in ("Bot-Right", "Bot-Center", "Mid-Right") for lbl in labels)
    assert 0.3 < res["manipulation_score"] <= 0.75
    assert len(res["hotspots"]) == len(res["hotspot_cells"])


def test_uniformly_detailed_image_is_not_flagged():
    # strong texture everywhere, single compression: high ELA but no localisation
    res = hm.generate_heatmap(_jpeg(_natural(400, 400, noise=25), 90), render=False)
    assert res["hotspots"] == []


@pytest.mark.parametrize("mode", ["L", "RGBA", "P", "CMYK", "1", "I;16"])
def test_odd_modes(mode):
    img = _natural(120, 160)
    if mode == "I;16":
        img = Image.fromarray(np.asarray(img.convert("L")).astype(np.uint16) * 257)
    else:
        img = img.convert(mode)
    buf = io.BytesIO()
    img.save(buf, "JPEG" if mode == "CMYK" else "PNG")
    res = hm.generate_heatmap(buf.getvalue(), render=False)
    assert res["method"] == "ela_local"


@pytest.mark.parametrize("size", [(1, 1), (3, 5), (17, 40), (31, 31)])
def test_tiny_images(size):
    buf = io.BytesIO()
    Image.new("RGB", size, (10, 20, 30)).save(buf, "PNG")
    res = hm.generate_heatmap(buf.getvalue())
    assert res["method"] == "ela_local" and res["hotspots"] == []


def test_corrupt_input_returns_failure_dict():
    res = hm.generate_heatmap(b"\xff\xd8\xff garbage")
    assert res["method"] == "ela_failed"
    assert set(res) >= LEGACY_KEYS
    assert res["heatmap_image_base64"] == ""


def test_concurrent_rendering_is_safe(clean_jpeg, spliced_jpeg):
    inputs = [clean_jpeg, spliced_jpeg] * 3
    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(hm.generate_heatmap, inputs))
    for r in results:
        assert r["heatmap_image_bytes"].startswith(b"\x89PNG")
    assert results[0]["hotspots"] == results[2]["hotspots"]
