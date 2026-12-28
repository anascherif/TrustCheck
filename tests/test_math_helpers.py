import io
import math

import numpy as np
import pytest
from PIL import Image

import forensics_math as fm


def test_logit_sigmoid_roundtrip_and_stability():
    for p in (1e-9, 0.01, 0.3, 0.5, 0.77, 0.999999):
        assert fm.sigmoid(fm.logit(p)) == pytest.approx(fm.clamp_prob(p), rel=1e-6)
    assert fm.sigmoid(1000) == 1.0
    assert fm.sigmoid(-1000) == 0.0
    assert math.isfinite(fm.logit(0.0)) and math.isfinite(fm.logit(1.0))


def test_fusion_drops_missing_signals_and_renormalises():
    p, w = fm.fuse_log_odds([fm.Signal("a", 0.9, 0.6), fm.Signal("b", None, 0.4)])
    assert p == pytest.approx(0.9)
    assert w == pytest.approx(0.6)
    p, w = fm.fuse_log_odds([fm.Signal("a", None, 1), fm.Signal("b", float("nan"), 1)])
    assert p is None and w == 0.0


def test_fusion_is_weighted_logit_mean():
    p, _ = fm.fuse_log_odds([fm.Signal("a", 0.9, 3.0), fm.Signal("b", 0.2, 1.0)])
    expected = fm.sigmoid((3 * fm.logit(0.9) + fm.logit(0.2)) / 4)
    assert p == pytest.approx(expected)
    # symmetric opposite evidence cancels exactly
    p, _ = fm.fuse_log_odds([fm.Signal("a", 0.8, 1), fm.Signal("b", 0.2, 1)])
    assert p == pytest.approx(0.5)


def test_prob_to_verdict_convention():
    assert fm.prob_to_verdict(0.8) == ("likely_ai_generated", 0.8)
    assert fm.prob_to_verdict(0.1) == ("likely_authentic", 0.9)
    v, c = fm.prob_to_verdict(0.5)
    assert v == "inconclusive" and c == 0.5
    assert fm.prob_to_verdict(None) == ("inconclusive", 0.0)


def test_verdict_to_prob():
    assert fm.verdict_to_prob("likely_ai_generated", 0.9) == pytest.approx(0.9)
    assert fm.verdict_to_prob("likely_authentic", 0.9) == pytest.approx(0.1)
    assert fm.verdict_to_prob("likely_ai_generated", 0.2) == pytest.approx(0.5)  # no direction
    assert fm.verdict_to_prob("likely_authentic", 85) == pytest.approx(0.15)  # percent input
    assert fm.verdict_to_prob("inconclusive", 0.9) is None
    assert fm.verdict_to_prob("likely_ai_generated", None) is None


def test_robust_z_flags_outlier_and_handles_constant_input():
    x = np.r_[np.ones(50), 10.0]
    z = fm.robust_z(x, floor=0.1)
    assert z[-1] > 50 and np.all(np.abs(z[:-1]) < 1e-9)
    assert np.all(fm.robust_z(np.zeros(10)) == 0)


def test_median_filter_removes_single_spike():
    out = fm.median_filter_1d([0.1, 0.1, 0.9, 0.1, 0.1], 3)
    assert np.allclose(out, 0.1)
    assert fm.median_filter_1d([], 3).size == 0


def test_shrink_and_logistic_score():
    assert fm.shrink_prob(0.99, 0.85) == pytest.approx(0.85)
    assert fm.shrink_prob(0.01, 0.85) == pytest.approx(0.15)
    assert fm.shrink_prob(0.6, 0.85) == pytest.approx(0.6)
    assert fm.logistic_score(None, 0, 1) is None
    assert fm.logistic_score(2.0, 0.0, 1.0, higher_is_ai=False) == pytest.approx(fm.sigmoid(-2.0))


def _encode(img, fmt, **kw):
    buf = io.BytesIO()
    img.save(buf, fmt, **kw)
    return buf.getvalue()


@pytest.mark.parametrize("mode", ["L", "LA", "RGBA", "P", "1", "I", "F", "CMYK", "I;16"])
def test_decode_image_any_mode_to_rgb(mode):
    rng = np.random.default_rng(0)
    if mode == "I;16":
        img = Image.fromarray((rng.random((40, 30)) * 65535).astype(np.uint16))
    elif mode == "F":
        img = Image.fromarray(rng.random((40, 30)).astype(np.float32), mode="F")
    else:
        img = Image.fromarray((rng.random((40, 30, 3)) * 255).astype(np.uint8)).convert(mode)
    fmt = "JPEG" if mode == "CMYK" else "TIFF" if mode in ("F", "I") else "PNG"
    d = fm.decode_image(_encode(img, fmt))
    assert d.rgb.mode == "RGB" and d.rgb.size == (30, 40)
    arr = np.asarray(d.rgb)
    assert arr.dtype == np.uint8 and arr.std() > 0


def test_decode_image_rejects_garbage_empty_and_bombs():
    with pytest.raises(fm.ImageDecodeError):
        fm.decode_image(b"")
    with pytest.raises(fm.ImageDecodeError):
        fm.decode_image(b"definitely not an image")
    big = _encode(Image.new("RGB", (200, 200)), "PNG")
    with pytest.raises(fm.ImageDecodeError):
        fm.decode_image(big, max_pixels=1000)


def test_decode_applies_exif_orientation():
    img = Image.new("RGB", (60, 20), (255, 0, 0))
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90
    d = fm.decode_image(_encode(img, "JPEG", exif=exif.tobytes()))
    assert d.rgb.size == (20, 60)


@pytest.mark.parametrize("q", [30, 50, 75, 90, 95])
def test_jpeg_quality_estimate(q):
    rng = np.random.default_rng(1)
    img = Image.fromarray((rng.random((64, 64, 3)) * 255).astype(np.uint8))
    d = fm.decode_image(_encode(img, "JPEG", quality=q))
    assert d.format == "JPEG"
    assert abs(d.jpeg_quality - q) <= 3
