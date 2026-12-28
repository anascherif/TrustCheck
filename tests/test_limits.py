"""Rate limiter, cache, settings and the streaming body-size cap."""

import threading

import pytest

from cache import TTLCache
from config import Settings
from ratelimit import TokenBucketLimiter


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def test_token_bucket_refills():
    clock = Clock()
    limiter = TokenBucketLimiter(rate_per_minute=60, burst=2, clock=clock)
    assert limiter.acquire("ip")[0]
    assert limiter.acquire("ip")[0]
    allowed, retry = limiter.acquire("ip")
    assert not allowed and retry >= 1
    clock.t += 1.0
    assert limiter.acquire("ip")[0]
    assert limiter.acquire("other")[0]  # buckets are per client


def test_token_bucket_cost_and_disabled():
    clock = Clock()
    limiter = TokenBucketLimiter(rate_per_minute=60, burst=5, clock=clock)
    assert limiter.acquire("ip", 5)[0]
    assert not limiter.acquire("ip", 1)[0]
    off = TokenBucketLimiter(rate_per_minute=0, burst=1)
    assert all(off.acquire("ip")[0] for _ in range(100))


def test_token_bucket_bounded_clients():
    limiter = TokenBucketLimiter(rate_per_minute=60, burst=1, max_clients=3)
    for i in range(10):
        limiter.acquire(f"ip{i}")
    assert len(limiter._buckets) == 3


def test_cache_ttl_lru_and_copies():
    clock = Clock()
    cache = TTLCache(max_entries=2, ttl_seconds=10, clock=clock)
    value = {"a": [1]}
    cache.set("k1", value)
    value["a"].append(2)  # caller mutation does not leak in
    got = cache.get("k1")
    assert got == {"a": [1]}
    got["a"].append(3)  # nor out
    assert cache.get("k1") == {"a": [1]}
    cache.set("k2", 2)
    cache.get("k1")  # k1 becomes most recent
    cache.set("k3", 3)  # evicts k2
    assert cache.get("k2") is None and cache.get("k1") is not None
    clock.t += 11
    assert cache.get("k1") is None
    assert len(cache) <= 2


def test_cache_disabled():
    cache = TTLCache(max_entries=0, ttl_seconds=10)
    cache.set("k", 1)
    assert cache.get("k") is None


def test_cache_thread_safety():
    cache = TTLCache(max_entries=50, ttl_seconds=60)
    errors = []

    def worker(n):
        try:
            for i in range(500):
                cache.set((n, i % 70), {"v": i})
                cache.get((n, (i * 7) % 70))
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors and len(cache) <= 50


def test_settings_from_env():
    s = Settings.from_env(
        {
            "ALLOWED_ORIGINS": "https://a.example, https://b.example/",
            "MAX_IMAGE_MB": "5",
            "RATE_LIMIT_PER_MINUTE": "abc",
            "TRUSTCHECK_API_KEY": " key ",
            "MAX_BATCH_FILES": "1000",
            "SOURCE_FETCH_ENABLED": "yes",
        }
    )
    assert s.allowed_origins == ("https://a.example", "https://b.example")
    assert s.max_image_bytes == 5 * 1024 * 1024
    assert s.rate_limit_per_minute == 30.0  # invalid value -> default
    assert s.api_key == "key" and s.auth_enabled
    assert s.max_batch_files == 100  # clamped
    assert s.source_fetch_enabled
    assert "api_key" not in s.public_dict()
    default = Settings.from_env({})
    assert "*" not in default.allowed_origins and not default.auth_enabled


def test_streaming_body_cap_without_content_length(make_client, fakes):
    client = make_client(max_image_mb=0.1, max_audio_mb=0.1, max_video_mb=0.1, max_batch_files=1)
    boundary = "XBOUNDARY"

    def body():
        yield (
            f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="a.jpg"\r\n'
            "Content-Type: image/jpeg\r\n\r\n"
        ).encode()
        yield b"\xff\xd8\xff"
        for _ in range(40):
            yield b"\x00" * 65536
        yield f"\r\n--{boundary}--\r\n".encode()

    r = client.post(
        "/analyze/image",
        content=body(),
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    assert r.status_code == 413
    assert r.json()["error"]["code"] == "payload_too_large"


@pytest.mark.parametrize("limit", [1, 3])
def test_batch_charges_rate_limit_per_image(make_client, fakes, limit):
    from conftest import make_jpeg

    client = make_client(rate_limit_per_minute=1, rate_limit_burst=limit)
    files = [("images", (f"{i}.jpg", make_jpeg(), "image/jpeg")) for i in range(3)]
    r = client.post("/analyze/batch", files=files)
    assert r.status_code == (200 if limit >= 3 else 429)
