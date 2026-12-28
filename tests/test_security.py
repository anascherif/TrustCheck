"""SSRF guard, upload sniffing and header helpers."""

import socket
from typing import ClassVar

import pytest
from conftest import make_jpeg, make_mp4_header, make_png, make_wav

import security
from security import (
    UnsafeURLError,
    UnsupportedMediaError,
    api_key_matches,
    check_upload,
    content_disposition,
    is_public_ip,
    is_sha256_hex,
    safe_fetch,
    safe_filename,
    sniff_bytes,
    validate_public_url,
)


def fake_dns(mapping):
    def getaddrinfo(host, port, *args, **kwargs):
        if host not in mapping:
            raise socket.gaierror("no such host")
        out = []
        for addr in mapping[host]:
            family = socket.AF_INET6 if ":" in addr else socket.AF_INET
            sockaddr = (addr, port, 0, 0) if family == socket.AF_INET6 else (addr, port)
            out.append((family, socket.SOCK_STREAM, 6, "", sockaddr))
        return out

    return getaddrinfo


# ── URL validation ───────────────────────────────────────────


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1/",
        "http://127.1/",
        "http://0.0.0.0/",
        "http://10.0.0.5/",
        "http://172.16.3.4/",
        "http://192.168.1.1/",
        "http://169.254.169.254/latest/meta-data/",
        "http://100.64.0.1/",
        "http://[::1]/",
        "http://[::ffff:127.0.0.1]/",
        "http://[::ffff:7f00:1]/",
        "http://[fd00::1]/",
        "http://[fe80::1]/",
        "http://[64:ff9b::a9fe:a9fe]/",
        "http://[2002:7f00:1::]/",
        "http://2130706433/",
        "http://0x7f000001/",
        "http://0177.0.0.1/",
        "http://0x7f.0.0.1/",
        "http://017700000001/",
        "http://localhost/",
        "http://LOCALHOST./",
        "http://api.localhost/",
        "http://metadata.google.internal/",
        "http://printer.local/",
        "http://intranet/",
        "http://224.0.0.1/",
        "http://255.255.255.255/",
    ],
)
def test_private_and_obfuscated_hosts_blocked(url):
    with pytest.raises(UnsafeURLError):
        validate_public_url(url, resolve=False)


@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/passwd",
        "gopher://example.com/",
        "ftp://example.com/",
        "javascript:alert(1)",
        "http://user:pass@example.com/",
        "http://example.com@127.0.0.1/",
        "http://exa mple.com/",
        "http://example.com/\r\nX: y",
        "http://example.com:99999/",
        "",
        "   ",
        "http://",
        "http://example.com\\@evil.com/",
    ],
)
def test_bad_urls_rejected(url):
    with pytest.raises(UnsafeURLError):
        validate_public_url(url, resolve=False)


def test_too_long_url_rejected():
    with pytest.raises(UnsafeURLError):
        validate_public_url("https://example.com/" + "a" * 3000, resolve=False)


def test_public_urls_allowed_and_normalised():
    v = validate_public_url("Example.COM/path?q=1#frag", resolve=False)
    assert v.url == "https://example.com/path?q=1"
    assert v.host == "example.com" and v.port == 443 and v.path == "/path?q=1"
    assert validate_public_url("http://8.8.8.8:8080/x", resolve=False).port == 8080
    assert validate_public_url("http://[2606:4700:4700::1111]/", resolve=False).host == "2606:4700:4700::1111"
    assert validate_public_url("https://bücher.de/", resolve=False).host == "xn--bcher-kva.de"


def test_dns_resolving_to_private_is_blocked(monkeypatch):
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        fake_dns(
            {
                "rebind.example.com": ["93.184.216.34", "10.0.0.1"],
                "v6.example.com": ["::1"],
                "ok.example.com": ["93.184.216.34", "2606:2800:220:1:248:1893:25c8:1946"],
            }
        ),
    )
    with pytest.raises(UnsafeURLError):
        validate_public_url("https://rebind.example.com/")
    with pytest.raises(UnsafeURLError):
        validate_public_url("https://v6.example.com/")
    with pytest.raises(UnsafeURLError):
        validate_public_url("https://nxdomain.example.com/")
    ok = validate_public_url("https://ok.example.com/a")
    assert ok.addresses[0] == "93.184.216.34"


def test_is_public_ip():
    import ipaddress

    assert is_public_ip(ipaddress.ip_address("1.1.1.1"))
    assert not is_public_ip(ipaddress.ip_address("192.0.2.1"))  # documentation range
    assert not is_public_ip(ipaddress.ip_address("::ffff:10.0.0.1"))


# ── safe_fetch: pinned IP, redirect re-validation, size cap ──


class FakeResponse:
    def __init__(self, status, headers=None, body=b""):
        self.status = status
        self.headers = headers or {}
        self._body = body

    def stream(self, n):
        for i in range(0, len(self._body), n):
            yield self._body[i : i + n]

    def release_conn(self):
        pass


class FakePool:
    created: ClassVar[list] = []
    responses: ClassVar[list] = []

    def __init__(self, host, port=None, **kwargs):
        FakePool.created.append({"host": host, "port": port, **kwargs})

    def urlopen(self, method, path, headers=None, **kwargs):
        FakePool.created[-1]["path"] = path
        FakePool.created[-1]["headers"] = headers
        return FakePool.responses.pop(0)

    def close(self):
        pass


@pytest.fixture
def fake_pools(monkeypatch):
    import urllib3

    FakePool.created, FakePool.responses = [], []
    monkeypatch.setattr(urllib3, "HTTPSConnectionPool", FakePool)
    monkeypatch.setattr(urllib3, "HTTPConnectionPool", FakePool)
    return FakePool


def test_safe_fetch_pins_resolved_ip(monkeypatch, fake_pools):
    monkeypatch.setattr(socket, "getaddrinfo", fake_dns({"news.example.com": ["93.184.216.34"]}))
    fake_pools.responses = [FakeResponse(200, {"Content-Type": "text/html"}, b"<title>Hi</title>")]
    res = safe_fetch("https://news.example.com/story")
    assert res.status == 200 and res.body == b"<title>Hi</title>"
    pool = fake_pools.created[0]
    assert pool["host"] == "93.184.216.34"
    assert pool["server_hostname"] == "news.example.com"
    assert pool["assert_hostname"] == "news.example.com"
    assert pool["headers"]["Host"] == "news.example.com"


def test_safe_fetch_blocks_redirect_to_internal(monkeypatch, fake_pools):
    monkeypatch.setattr(socket, "getaddrinfo", fake_dns({"news.example.com": ["93.184.216.34"]}))
    fake_pools.responses = [FakeResponse(302, {"Location": "http://169.254.169.254/latest/meta-data/"})]
    with pytest.raises(UnsafeURLError):
        safe_fetch("https://news.example.com/r")
    assert len(fake_pools.created) == 1


def test_safe_fetch_redirect_limit_and_size_cap(monkeypatch, fake_pools):
    monkeypatch.setattr(socket, "getaddrinfo", fake_dns({"a.example.com": ["93.184.216.34"]}))
    fake_pools.responses = [FakeResponse(301, {"Location": "/next"}) for _ in range(5)]
    with pytest.raises(UnsafeURLError):
        safe_fetch("https://a.example.com/", max_redirects=2)

    fake_pools.responses = [FakeResponse(200, {"Content-Type": "text/html"}, b"x" * 100_000)]
    res = safe_fetch("https://a.example.com/", max_bytes=1000)
    assert res.truncated and len(res.body) == 1000


# ── uploads ──────────────────────────────────────────────────


def test_sniffing():
    assert sniff_bytes(make_jpeg()).format == "jpeg"
    assert sniff_bytes(make_png()).format == "png"
    assert sniff_bytes(make_wav()).format == "wav"
    assert sniff_bytes(make_mp4_header()).format == "mp4"
    assert sniff_bytes(b"ID3\x03\x00" + b"\x00" * 20).format == "mp3"
    assert sniff_bytes(b"\x1a\x45\xdf\xa3" + b"\x00" * 20).format == "webm"
    assert sniff_bytes(b"<html>") is None
    assert sniff_bytes(b"") is None


def test_check_upload_kinds():
    assert check_upload(make_jpeg(), "image", "image/jpeg").extension == ".jpg"
    assert check_upload(make_jpeg(), "image", None).format == "jpeg"
    assert check_upload(b"\x1a\x45\xdf\xa3" + b"\x00" * 20, "audio", "video/webm").format == "webm"
    with pytest.raises(UnsupportedMediaError):
        check_upload(make_wav(), "image", "image/jpeg")  # wrong content
    with pytest.raises(UnsupportedMediaError):
        check_upload(make_jpeg(), "image", "application/x-php")  # wrong declared type
    with pytest.raises(UnsupportedMediaError):
        check_upload(make_jpeg(), "video", "video/mp4")


# ── headers / misc ───────────────────────────────────────────


def test_safe_filename():
    assert safe_filename("../../etc/passwd") == "passwd"
    assert safe_filename("C:\\Users\\x\\photo.jpg") == "photo.jpg"
    assert safe_filename("a\r\nb.jpg") == "ab.jpg"
    assert safe_filename("") == "upload"
    assert safe_filename("...") == "upload"
    assert len(safe_filename("a" * 500)) == 120


def test_content_disposition_is_header_safe():
    header = content_disposition('evil"\r\nSet-Cookie: x=1.pdf')
    assert "\r" not in header and "\n" not in header
    assert header.count('"') == 2
    assert "filename*=UTF-8''" in header
    assert content_disposition("تقرير.pdf").startswith('attachment; filename="')


def test_api_key_compare():
    assert api_key_matches("abc", "abc")
    assert not api_key_matches("abd", "abc")
    assert not api_key_matches(None, "abc")
    assert not api_key_matches("abc", None)


def test_sha256_hex():
    assert is_sha256_hex("a" * 64)
    assert not is_sha256_hex("A" * 64)
    assert not is_sha256_hex("a" * 63)


def test_module_never_resolves_without_flag(monkeypatch):
    called = []
    monkeypatch.setattr(security, "_resolve", lambda h, p: called.append(h) or ["93.184.216.34"])
    validate_public_url("https://example.org/", resolve=False)
    assert called == []
    validate_public_url("https://example.org/")
    assert called == ["example.org"]
