"""
Shared fixtures. Every test runs without network access: outbound sockets and
DNS are blocked, provider keys are removed, and the heavy analyzers are
replaced by fast fakes where app/pipeline import them.
"""

import io
import os
import socket
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# Must happen before the app modules are imported (dotenv does not override).
for _key in (
    "GROQ_API_KEY",
    "DEEPSEEK_API_KEY",
    "OPENROUTER_API_KEY",
    "HF_API_KEY",
    "GOOGLE_API_KEY",
    "SUPABASE_URL",
    "SUPABASE_KEY",
    "SUPABASE_SERVICE_ROLE_KEY",
    "TRUSTCHECK_API_KEY",
):
    os.environ[_key] = ""
os.environ["PRELOAD_MODELS"] = "false"
os.environ["TRUSTCHECK_DISABLE_LLM_NARRATIVE"] = "1"


class NetworkBlocked(RuntimeError):
    pass


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    """Fail loudly if anything tries to open a real connection or resolve DNS."""

    def blocked(*args, **kwargs):
        raise NetworkBlocked("network access is disabled in tests")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)
    monkeypatch.setattr(socket, "create_connection", blocked)
    monkeypatch.setattr(socket, "getaddrinfo", blocked)
    yield


# ─────────────────────────────────────────────────────────────
# Media builders
# ─────────────────────────────────────────────────────────────


def make_jpeg(size=(64, 48), color=(200, 100, 50), exif: bytes = b"") -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    img = Image.new("RGB", size, color)
    if exif:
        img.save(buf, "JPEG", exif=exif)
    else:
        img.save(buf, "JPEG")
    return buf.getvalue()


def make_png(size=(32, 32)) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGBA", size, (10, 20, 30, 255)).save(buf, "PNG")
    return buf.getvalue()


def make_wav(seconds: float = 0.1) -> bytes:
    import struct
    import wave

    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(struct.pack("<h", 0) * int(8000 * seconds))
    return buf.getvalue()


def make_mp4_header() -> bytes:
    return b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2" + b"\x00" * 64


def gps_exif(lat: float, lon: float) -> bytes:
    import piexif

    def dms(value):
        value = abs(value)
        d = int(value)
        m = int((value - d) * 60)
        s = round(((value - d) * 60 - m) * 60 * 100)
        return ((d, 1), (m, 1), (s, 100))

    gps = {
        piexif.GPSIFD.GPSLatitudeRef: b"N" if lat >= 0 else b"S",
        piexif.GPSIFD.GPSLatitude: dms(lat),
        piexif.GPSIFD.GPSLongitudeRef: b"E" if lon >= 0 else b"W",
        piexif.GPSIFD.GPSLongitude: dms(lon),
    }
    zeroth = {
        piexif.ImageIFD.Make: b"Apple",
        piexif.ImageIFD.Model: b"iPhone 15",
        piexif.ImageIFD.Software: b"Adobe Photoshop 25.0",
    }
    return piexif.dump({"0th": zeroth, "Exif": {}, "GPS": gps, "1st": {}, "thumbnail": None})


@pytest.fixture
def jpeg_bytes():
    return make_jpeg()


# ─────────────────────────────────────────────────────────────
# Fake analyzers
# ─────────────────────────────────────────────────────────────


class Calls:
    def __init__(self):
        self.counts = {}
        self.args = {}

    def hit(self, name, *args):
        self.counts[name] = self.counts.get(name, 0) + 1
        self.args[name] = args


@pytest.fixture
def fakes(monkeypatch):
    """Replace every analyzer and persistence call the pipeline uses."""
    import pipeline

    calls = Calls()

    def authenticity(image_bytes):
        calls.hit("authenticity", image_bytes)
        return {
            "verdict": "likely_ai_generated",
            "confidence": 0.9,
            "details": "fake detector",
            "model_used": "fake",
            "fused_risk_score": 0.9,
            "llm_risk_score": 0.9,
            "math_risk_score": 0.85,
        }

    def heatmap(image_bytes):
        calls.hit("heatmap", image_bytes)
        return {
            "heatmap_image_bytes": b"\x89PNGfake",
            "grid_scores": [[0.1]],
            "overall_assessment": "clean",
            "hotspots": [],
            "ela_mean": 0.02,
            "ela_max": 0.1,
            "method": "ela_local",
        }

    def geolocation(image_bytes, claimed_location=""):
        calls.hit("geolocation", image_bytes, claimed_location)
        return {
            "has_gps": False,
            "verdict": "no_gps_data",
            "camera_info": {},
            "forensic_signals": [],
            "details": "none",
        }

    def context(image_bytes, claim):
        calls.hit("context", image_bytes, claim)
        return {"match_score": 0.2, "verdict": "inconsistent", "analysis": "mismatch"}

    def fact_check(claim):
        calls.hit("fact_check", claim)
        return {
            "verdict": "likely_false",
            "score": 0.1,
            "details": "fake",
            "google_results": [],
            "llm_analysis": None,
            "source": "fake",
        }

    def credibility(source_name="", claim="", source_url="", fetch_source=None):
        calls.hit("credibility", source_name, claim, source_url, fetch_source)
        return {
            "credibility_score": 0.3,
            "verdict": "low_credibility",
            "risk_indicators": ["x"],
            "domain": "example.com",
            "source_type": "unknown",
        }

    def voice(audio_bytes, filename="audio.tmp"):
        calls.hit("voice", audio_bytes, filename)
        return {
            "verdict": "likely_ai_generated",
            "ai_score": 0.8,
            "details": "synthetic",
            "flags": ["f"],
            "evidence": [],
            "features": {"pitch_cv": 0.01},
            "interpretation": "synthetic",
        }

    def video(video_bytes, interval_sec=2.0):
        calls.hit("video", video_bytes, interval_sec)
        return {
            "overall_verdict": "likely_authentic",
            "verdict": "likely_authentic",
            "average_ai_score": 0.1,
            "aggregate_ai_score": 0.12,
            "ai_score": 0.12,
            "details": "ok",
            "frame_scores": [{"timestamp": 0.0, "ai_score": 0.1, "verdict": "likely_authentic"}],
            "timeline_image_bytes": b"chart",
            "total_frames": 1,
            "scored_frames": 1,
            "scene_cuts": 0,
            "frame_detectors": "math",
            "suspicious_segments": [{"start_frame": 0, "end_frame": 1, "start_time": 0.0, "end_time": 2.0}],
            "sha256": "ignored",
            "suspicious_frames": [{"timestamp": 0.0, "ai_score": 0.9, "image_bytes": b"frame"}],
        }

    def save_analysis(*args):
        calls.hit("save_analysis", *args)

    def save_report(*args):
        calls.hit("save_report", *args)

    monkeypatch.setattr(pipeline, "analyze_image_authenticity", authenticity)
    monkeypatch.setattr(pipeline, "generate_heatmap", heatmap)
    monkeypatch.setattr(pipeline, "analyze_geolocation", geolocation)
    monkeypatch.setattr(pipeline, "analyze_context", context)
    monkeypatch.setattr(pipeline, "fact_check_claim", fact_check)
    monkeypatch.setattr(pipeline, "analyze_credibility", credibility)
    monkeypatch.setattr(pipeline, "analyze_voice", voice)
    monkeypatch.setattr(pipeline, "analyze_video", video)
    monkeypatch.setattr(pipeline, "save_analysis", save_analysis)
    monkeypatch.setattr(pipeline, "save_report", save_report)
    return calls


# ─────────────────────────────────────────────────────────────
# App / client
# ─────────────────────────────────────────────────────────────


@pytest.fixture
def make_client():
    """Build a TestClient for an app with custom settings; closed after the test."""
    from fastapi.testclient import TestClient

    import app as app_module
    from config import Settings

    clients = []

    def factory(**overrides):
        base = dict(rate_limit_per_minute=0, preload_models=False, cache_ttl_s=300, cache_max_entries=64)
        base.update(overrides)
        application = app_module.create_app(Settings(**base))
        client = TestClient(application)
        client.__enter__()
        clients.append(client)
        return client

    yield factory
    for client in clients:
        client.__exit__(None, None, None)


@pytest.fixture
def client(make_client, fakes):
    return make_client()
