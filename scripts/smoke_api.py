"""End-to-end smoke test against a *running* TrustCheck server.

This complements the pytest suite (which uses an in-process TestClient): it
exercises a real deployment, e.g. a local uvicorn process or a Docker container.

Usage:
    python scripts/smoke_api.py                       # http://127.0.0.1:8000
    python scripts/smoke_api.py --base-url http://localhost:8080
    python scripts/smoke_api.py --only health image

Exit code is the number of failed checks (0 = all good).
"""

from __future__ import annotations

import argparse
import io
import sys
import wave
from collections.abc import Callable

import numpy as np
import requests
from PIL import Image

DEFAULT_TIMEOUT = 180  # full analysis can call several remote providers


def _jpeg(size: int = 200, color: tuple[int, int, int] = (0, 160, 80), fmt: str = "JPEG") -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (size, size), color=color).save(buf, format=fmt)
    return buf.getvalue()


def _wav(seconds: float = 1.0, rate: int = 16_000) -> bytes:
    buf = io.BytesIO()
    rng = np.random.default_rng(0)
    samples = (rng.standard_normal(int(rate * seconds)) * 1000).astype(np.int16)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(samples.tobytes())
    return buf.getvalue()


def check_health(base: str, timeout: float) -> None:
    for path in ("/health", "/status"):
        r = requests.get(f"{base}{path}", timeout=timeout)
        if r.status_code == 200:
            print(f"  {path} -> 200 {r.json()}")
            return
    raise AssertionError(f"neither /health nor /status returned 200 (last: {r.status_code})")


def check_ui(base: str, timeout: float) -> None:
    r = requests.get(f"{base}/", timeout=timeout, allow_redirects=True)
    assert r.status_code == 200, f"UI returned {r.status_code}"
    print(f"  UI served at {r.url}")


def check_image(base: str, timeout: float) -> None:
    files = {"image": ("smoke.jpg", _jpeg(), "image/jpeg")}
    data = {"claim": "Smoke test image.", "fast": "true"}
    r = requests.post(f"{base}/analyze/image", files=files, data=data, timeout=timeout)
    assert r.status_code == 200, f"{r.status_code}: {r.text[:300]}"
    body = r.json()
    print(f"  verdict={body.get('verdict')!r} risk_level={body.get('risk_level')!r}")


def check_voice(base: str, timeout: float) -> None:
    files = {"audio": ("smoke.wav", _wav(), "audio/wav")}
    r = requests.post(f"{base}/analyze/voice", files=files, timeout=timeout)
    if r.status_code == 503 and r.json().get("error", {}).get("code") == "feature_unavailable":
        print("  voice analysis not installed on this server (503 feature_unavailable)")
        return
    assert r.status_code == 200, f"{r.status_code}: {r.text[:300]}"
    body = r.json()
    print(f"  verdict={body.get('verdict')!r} risk_level={body.get('risk_level')!r}")


def check_headers(base: str, timeout: float) -> None:
    expected = {
        "X-Content-Type-Options": "nosniff",
        "X-Frame-Options": "DENY",
        "Referrer-Policy": "no-referrer",
    }
    for path in ("/health", "/ui/"):
        r = requests.get(f"{base}{path}", timeout=timeout)
        if path == "/ui/" and r.status_code == 404:
            print("  /ui/ not built, skipped")
            continue
        for name, value in expected.items():
            assert r.headers.get(name) == value, f"{path}: {name}={r.headers.get(name)!r}"
        if r.headers.get("Content-Type", "").startswith("text/html"):
            csp = r.headers.get("Content-Security-Policy", "")
            assert "frame-ancestors 'none'" in csp, f"{path}: CSP {csp!r}"
        print(f"  {path} security headers present")


def check_rejects(base: str, timeout: float) -> None:
    files = {"image": ("x.jpg", b"#!/bin/sh\necho not an image\n", "image/jpeg")}
    r = requests.post(f"{base}/analyze/image", files=files, timeout=timeout)
    assert r.status_code == 415, f"wrong type -> {r.status_code}"
    assert r.json()["error"]["code"] == "unsupported_media_type"
    limits = requests.get(f"{base}/status", timeout=timeout).json().get("limits", {})
    too_big = int((float(limits.get("max_image_mb", 15)) + 0.5) * 1024 * 1024)
    files = {"image": ("big.jpg", b"\xff\xd8\xff" + b"\x00" * too_big, "image/jpeg")}
    r = requests.post(f"{base}/analyze/image", files=files, timeout=timeout)
    assert r.status_code == 413, f"oversized -> {r.status_code}"
    assert r.json()["error"]["code"] == "payload_too_large"
    print(f"  wrong type -> 415, {too_big / 1024 / 1024:.1f} MB image -> 413")


def check_certificate(base: str, timeout: float) -> None:
    files = {"image": ("smoke.png", _jpeg(256, (255, 0, 0), "PNG"), "image/png")}
    data = {"claim": "Smoke test certificate.", "source_name": "smoke", "source_url": "https://example.com"}
    r = requests.post(f"{base}/report/certificate", files=files, data=data, timeout=timeout)
    ctype = r.headers.get("Content-Type", "")
    assert r.status_code == 200 and ctype.startswith("application/pdf"), f"{r.status_code} {ctype}"
    assert r.content.startswith(b"%PDF"), "response is not a PDF"
    print(f"  {len(r.content)} bytes, {r.headers.get('Content-Disposition')}")


CHECKS: dict[str, Callable[[str, float], None]] = {
    "health": check_health,
    "ui": check_ui,
    "image": check_image,
    "voice": check_voice,
    "certificate": check_certificate,
    "headers": check_headers,
    "rejects": check_rejects,
}


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT)
    parser.add_argument("--only", nargs="+", choices=sorted(CHECKS), help="run a subset of checks")
    args = parser.parse_args()

    base = args.base_url.rstrip("/")
    failures = 0
    for name in args.only or CHECKS:
        print(f"[{name}]")
        try:
            CHECKS[name](base, args.timeout)
            print("  OK")
        except Exception as exc:  # report and keep going
            failures += 1
            print(f"  FAIL: {exc}")
    print(f"\n{len(args.only or CHECKS) - failures} passed, {failures} failed")
    return failures


if __name__ == "__main__":
    sys.exit(main())
