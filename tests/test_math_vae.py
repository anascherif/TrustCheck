"""Autoencoder reconstruction test and HF classifier, without downloads."""

import io
import types

import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")

import latent_manifold_detector as lmd  # noqa: E402


def _png(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "PNG")
    return buf.getvalue()


def _textured(h, w, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.random((h, w, 3)) * 255).astype(np.uint8)


@pytest.fixture(scope="module")
def tiny_vae():
    torch.manual_seed(0)
    vae = diffusers.AutoencoderKL(
        in_channels=3,
        out_channels=3,
        down_block_types=("DownEncoderBlock2D",) * 2,
        up_block_types=("UpDecoderBlock2D",) * 2,
        block_out_channels=(8, 16),
        layers_per_block=1,
        latent_channels=4,
        norm_num_groups=4,
        sample_size=64,
    )
    return vae


@pytest.fixture
def use_vae(tiny_vae, monkeypatch):
    monkeypatch.delenv("TRUSTCHECK_DISABLE_VAE", raising=False)
    monkeypatch.setenv("TRUSTCHECK_VAE_TILE", "64")
    monkeypatch.setenv("TRUSTCHECK_VAE_MAX_TILES", "3")
    lmd.set_vae_model(tiny_vae)
    yield tiny_vae
    lmd.set_vae_model(None)


class _Posterior:
    def __init__(self, x):
        self.x = x

    def mode(self):
        return self.x

    def sample(self):  # must never be used: it is random
        raise AssertionError("sample() used instead of mode()")


class _StubVAE(torch.nn.Module):  # type: ignore[name-defined]  # torch comes from importorskip
    """encode = identity, decode adds Gaussian noise of a chosen std (in [-1, 1] units)."""

    def __init__(self, noise_std):
        super().__init__()
        self.p = torch.nn.Parameter(torch.zeros(1))
        self.noise_std = noise_std
        self.batch_shapes = []

    def encode(self, x):
        self.batch_shapes.append(tuple(x.shape))
        return types.SimpleNamespace(latent_dist=_Posterior(x))

    def decode(self, z):
        g = torch.Generator().manual_seed(0)
        return types.SimpleNamespace(sample=z + self.noise_std * torch.randn(z.shape, generator=g))


def test_select_tiles_native_resolution_multiple_of_8():
    rgb = _textured(700, 1000)
    boxes = lmd.select_tiles(rgb, 256, 4)
    assert len(boxes) == 4
    for y, x, h, w in boxes:
        assert (h, w) == (256, 256) and y + h <= 700 and x + w <= 1000
    small = lmd.select_tiles(_textured(100, 90), 256, 4)
    assert small == [(2, 1, 96, 88)]
    assert lmd.select_tiles(_textured(40, 300), 256, 4) == []


def test_select_tiles_prefers_textured_regions():
    rgb = np.full((512, 1024, 3), 128, np.uint8)
    rgb[:256, 768:] = _textured(256, 256)
    boxes = lmd.select_tiles(rgb, 256, 1)
    assert boxes == [(0, 768, 256, 256)]


def test_reconstruction_maps_to_probability_monotonically(monkeypatch):
    monkeypatch.setenv("TRUSTCHECK_VAE_TILE", "64")
    monkeypatch.setenv("TRUSTCHECK_VAE_MAX_TILES", "3")
    img = _png(_textured(128, 192))
    probs = []
    for noise in (0.001, 0.09, 0.3):  # ~46 dB, ~27 dB (the centre), ~16 dB
        stub = _StubVAE(noise)
        lmd.set_vae_model(stub)
        res = lmd.analyze_with_vae(img)
        assert res["vae_available"]
        assert all(s[-1] % 8 == 0 and s[-2] % 8 == 0 for s in stub.batch_shapes)
        assert stub.batch_shapes[0][0] == 3  # three 64px tiles in one batch
        probs.append(res["vae_ai_probability"])
    lmd.set_vae_model(None)
    assert probs[0] > probs[1] > probs[2]
    assert probs[0] <= 0.85  # clipped: thresholds are uncalibrated
    assert probs[2] == pytest.approx(0.42)  # one-sided: poor reconstruction is not proof of a photo


def test_reconstruction_psnr_matches_noise_level():
    x = torch.rand(2, 3, 64, 64) * 2 - 1
    rec = x + 0.02 * torch.randn_like(x)
    stats = lmd.reconstruction_stats(x, rec, patch=16, texture_std=0.0)
    # e = (0.02 / 2)^2 = 1e-4 -> 40 dB on [0, 1] pixels
    assert stats["robust_psnr_db"] == pytest.approx(40.0, abs=1.0)
    assert stats["psnr"] == pytest.approx(40.0, abs=1.0)


def test_real_tiny_vae_is_deterministic_and_handles_modes(use_vae):
    arr = _textured(150, 210, seed=3)
    a = lmd.analyze_with_vae(_png(arr))
    b = lmd.analyze_with_vae(_png(arr))
    assert a["vae_available"] and a["robust_psnr_db"] == b["robust_psnr_db"]
    assert a["kl_score"] is None
    for mode in ("L", "RGBA", "P", "CMYK"):
        buf = io.BytesIO()
        img = Image.fromarray(arr).convert(mode)
        img.save(buf, "JPEG" if mode == "CMYK" else "PNG")
        res = lmd.analyze_with_vae(buf.getvalue())
        assert res["vae_available"], (mode, res["details"])
        assert 0.0 < res["vae_ai_probability"] < 1.0


def test_vae_unavailable_paths(use_vae):
    assert not lmd.analyze_with_vae(b"garbage")["vae_available"]
    tiny = lmd.analyze_with_vae(_png(_textured(20, 20)))
    assert not tiny["vae_available"] and "too small" in tiny["details"]


def test_low_quality_jpeg_reduces_reliability(use_vae):
    buf = io.BytesIO()
    Image.fromarray(_textured(128, 128)).save(buf, "JPEG", quality=60)
    res = lmd.analyze_with_vae(buf.getvalue())
    assert res["vae_reliability"] == pytest.approx(0.5)


def test_vae_load_failure_is_cached(monkeypatch):
    lmd.set_vae_model(None)
    monkeypatch.delenv("TRUSTCHECK_DISABLE_VAE", raising=False)
    calls = {"n": 0}

    class Boom:
        @staticmethod
        def from_pretrained(*a, **k):
            calls["n"] += 1
            raise OSError("offline")

    monkeypatch.setattr(diffusers, "AutoencoderKL", Boom)
    assert lmd._load_vae() is None
    assert lmd._load_vae() is None
    assert calls["n"] == 1
    res = lmd.analyze_with_vae(_png(_textured(64, 64)))
    assert not res["vae_available"] and "offline" in res["details"]
    lmd.set_vae_model(None)


# ---------------------------------------------------------------------------
# HF classifier label parsing and calls
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw, expected",
    [
        ([{"label": "artificial", "score": 0.8}, {"label": "human", "score": 0.2}], 0.8),
        ([{"label": "human", "score": 0.7}], 0.3),  # top-1 only, real label
        ([{"label": "FAKE", "score": 0.3}, {"label": "REAL", "score": 0.6}], 0.3 / 0.9),
        ([{"label": "AI-generated", "score": 0.95}], 0.95),
        ([{"label": "not_ai", "score": 0.9}, {"label": "ai", "score": 0.1}], 0.1),
        ([[{"label": "Fake", "score": 0.6}, {"label": "Real", "score": 0.4}]], 0.6),  # nested list
        ([{"label": "LABEL_0", "score": 0.9}], None),
        ([{"label": "chair", "score": 0.9}], None),  # no substring matching
        ("[ERROR] boom", None),
        ([{"label": "artificial", "score": float("nan")}], None),
    ],
)
def test_parse_ai_probability(raw, expected):
    p = lmd.parse_ai_probability(raw)
    if expected is None:
        assert p is None
    else:
        assert p == pytest.approx(expected)


def test_parse_handles_object_items():
    item = types.SimpleNamespace(label="artificial", score=0.9)
    assert lmd.parse_ai_probability([item]) == pytest.approx(0.9)


def test_hf_skipped_without_token(monkeypatch):
    monkeypatch.setenv("HF_API_KEY", "")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    res = lmd.analyze_with_hf_classifier(b"x")
    assert res["hf_ai_score"] is None and not res["hf_available"]


def test_hf_falls_back_to_next_model(monkeypatch):
    monkeypatch.setenv("HF_API_KEY", "test-token")
    seen = []

    def fake(payload, model_id, token):
        seen.append(model_id)
        if len(seen) == 1:
            raise RuntimeError("503 loading")
        return [{"label": "human", "score": 0.9}, {"label": "artificial", "score": 0.1}]

    monkeypatch.setattr(lmd, "_hf_classify_raw", fake)
    res = lmd.analyze_with_hf_classifier(_png(_textured(32, 32)))
    assert seen == lmd._HF_MODELS[:2]
    assert res["hf_available"] and res["hf_ai_score"] == pytest.approx(0.1)
    assert res["hf_verdict"] == "likely_authentic"


def test_combined_drops_unavailable_signal(monkeypatch):
    monkeypatch.setenv("HF_API_KEY", "test-token")
    monkeypatch.setenv("TRUSTCHECK_DISABLE_VAE", "1")
    lmd.set_vae_model(None)
    monkeypatch.setattr(
        lmd,
        "_hf_classify_raw",
        lambda *a: [{"label": "artificial", "score": 0.9}, {"label": "human", "score": 0.1}],
    )
    res = lmd.analyze_math_combined(_png(_textured(64, 64)))
    assert res["fused_ai_probability"] == pytest.approx(0.9)  # not pulled towards 0.5
    assert res["fused_verdict"] == "likely_ai_generated"
    assert res["vae_available"] is False and res["hf_available"] is True


def test_combined_fuses_in_log_odds(monkeypatch):
    monkeypatch.setenv("HF_API_KEY", "test-token")
    monkeypatch.setenv("TRUSTCHECK_VAE_TILE", "64")
    stub = _StubVAE(0.001)
    lmd.set_vae_model(stub)
    monkeypatch.setattr(
        lmd,
        "_hf_classify_raw",
        lambda *a: [{"label": "artificial", "score": 0.2}, {"label": "human", "score": 0.8}],
    )
    res = lmd.analyze_math_combined(_png(_textured(64, 64)))
    lmd.set_vae_model(None)
    from forensics_math import logit, sigmoid

    p_vae = res["vae_ai_probability"]
    expected = sigmoid((0.65 * logit(0.2) + 0.35 * logit(p_vae)) / 1.0)
    assert res["fused_ai_probability"] == pytest.approx(expected, abs=1e-3)


def test_combined_with_nothing_available(monkeypatch):
    monkeypatch.setenv("HF_API_KEY", "")
    monkeypatch.setenv("TRUSTCHECK_DISABLE_VAE", "1")
    lmd.set_vae_model(None)
    res = lmd.analyze_math_combined(b"whatever")
    assert res["fused_verdict"] == "inconclusive" and res["fused_confidence"] == 0.0
    assert res["fused_risk_score"] is None
