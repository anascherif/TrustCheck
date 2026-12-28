"""
Security primitives shared by the API and the pipelines.

* ``validate_public_url`` / ``safe_fetch``: SSRF guard for any user-supplied
  URL. Only http(s), no credentials in the URL, no internal host names, no
  numeric host forms other than canonical IPs, and every resolved address must
  be publicly routable. ``safe_fetch`` connects to the exact address that was
  validated (no second DNS lookup, so DNS rebinding cannot swap it), follows a
  small number of redirects re-validating each hop, and caps time and size.
* ``sniff_upload``: magic-byte detection for images, audio and video.
* ``safe_filename`` / ``content_disposition``: header-safe file names.
* ``api_key_matches``: constant-time API key comparison.
"""

from __future__ import annotations

import hmac
import ipaddress
import re
import socket
import unicodedata
from dataclasses import dataclass, field
from urllib.parse import quote, urljoin, urlsplit, urlunsplit

# ─────────────────────────────────────────────────────────────
# SSRF guard
# ─────────────────────────────────────────────────────────────

ALLOWED_SCHEMES = ("http", "https")
_BLOCKED_HOST_SUFFIXES = (
    ".localhost",
    ".local",
    ".internal",
    ".intranet",
    ".lan",
    ".home",
    ".corp",
    ".home.arpa",
    ".localdomain",
)
_BLOCKED_HOSTS = {
    "localhost",
    "localhost.localdomain",
    "ip6-localhost",
    "ip6-loopback",
    "metadata",
    "metadata.google.internal",
    "instance-data",
}
_NAT64 = ipaddress.ip_network("64:ff9b::/96")
_NUMERIC_LABEL = re.compile(r"^(0x[0-9a-f]*|[0-9]+)$", re.IGNORECASE)


IPAddress = ipaddress.IPv4Address | ipaddress.IPv6Address


class UnsafeURLError(ValueError):
    """Raised when a URL fails SSRF validation."""


@dataclass(frozen=True)
class ValidatedURL:
    url: str
    scheme: str
    host: str  # IDNA (ASCII) host name or IP literal, no brackets
    port: int
    path: str  # path + query, ready for the request line
    addresses: tuple[str, ...] = field(default_factory=tuple)


def is_public_ip(ip: IPAddress) -> bool:
    """True only for globally routable unicast addresses."""
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            return is_public_ip(ip.ipv4_mapped)
        if ip.sixtofour is not None:
            return is_public_ip(ip.sixtofour)
        if ip.teredo is not None:
            return False
        if ip in _NAT64:
            return is_public_ip(ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF))
    return bool(
        ip.is_global
        and not ip.is_multicast
        and not ip.is_private
        and not ip.is_loopback
        and not ip.is_link_local
        and not ip.is_reserved
        and not ip.is_unspecified
    )


def _parse_ip_literal(host: str) -> IPAddress | None:
    try:
        return ipaddress.ip_address(host.split("%", 1)[0])
    except ValueError:
        return None


def _looks_numeric(host: str) -> bool:
    """Hosts like 2130706433, 0177.0.0.1 or 0x7f.1 that inet_aton would accept."""
    labels = host.rstrip(".").split(".")
    return bool(labels) and all(_NUMERIC_LABEL.match(label) for label in labels)


def _resolve(host: str, port: int) -> list[str]:
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except (socket.gaierror, UnicodeError, OSError) as exc:
        raise UnsafeURLError("host could not be resolved") from exc
    addresses = []
    for info in infos:
        addr = str(info[4][0])
        if addr not in addresses:
            addresses.append(addr)
    if not addresses:
        raise UnsafeURLError("host could not be resolved")
    return addresses


def normalize_url(raw: str, max_chars: int = 2048) -> str:
    """Trim, add https:// when the scheme is missing, and reject junk."""
    if not isinstance(raw, str):
        raise UnsafeURLError("URL must be a string")
    url = raw.strip()
    if not url:
        raise UnsafeURLError("URL is empty")
    if len(url) > max_chars:
        raise UnsafeURLError("URL is too long")
    if any(ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in url):
        raise UnsafeURLError("URL contains whitespace or control characters")
    if "\\" in url:
        raise UnsafeURLError("URL contains a backslash")
    if "://" not in url:
        url = "https://" + url.lstrip("/")
    return url


def validate_public_url(raw: str, *, resolve: bool = True, max_chars: int = 2048) -> ValidatedURL:
    """
    Validate that ``raw`` points to a public http(s) host.

    Raises UnsafeURLError with a short, client-safe reason otherwise.
    """
    url = normalize_url(raw, max_chars)
    try:
        parts = urlsplit(url)
    except ValueError as exc:
        raise UnsafeURLError("URL could not be parsed") from exc

    scheme = (parts.scheme or "").lower()
    if scheme not in ALLOWED_SCHEMES:
        raise UnsafeURLError("only http and https URLs are allowed")
    if parts.username is not None or parts.password is not None or "@" in parts.netloc:
        raise UnsafeURLError("credentials in URLs are not allowed")
    host = parts.hostname
    if not host:
        raise UnsafeURLError("URL has no host")
    try:
        port = parts.port or (443 if scheme == "https" else 80)
    except ValueError as exc:
        raise UnsafeURLError("invalid port") from exc
    if not 0 < port < 65536:
        raise UnsafeURLError("invalid port")

    host = host.rstrip(".").lower()
    ip = _parse_ip_literal(host)
    if ip is None:
        if _looks_numeric(host):
            raise UnsafeURLError("non-canonical numeric host names are not allowed")
        try:
            host = unicodedata.normalize("NFKC", host).encode("idna").decode("ascii")
        except UnicodeError as exc:
            raise UnsafeURLError("invalid host name") from exc
        if host in _BLOCKED_HOSTS or host.endswith(_BLOCKED_HOST_SUFFIXES) or "." not in host:
            raise UnsafeURLError("internal host names are not allowed")
        if _looks_numeric(host):
            raise UnsafeURLError("non-canonical numeric host names are not allowed")
    else:
        if not is_public_ip(ip):
            raise UnsafeURLError("address is not publicly routable")
        host = str(ip)

    addresses: tuple[str, ...] = ()
    if resolve:
        if ip is not None:
            addresses = (str(ip),)
        else:
            resolved = _resolve(host, port)
            for addr in resolved:
                parsed = _parse_ip_literal(addr)
                if parsed is None or not is_public_ip(parsed):
                    raise UnsafeURLError("host resolves to a non-public address")
            addresses = tuple(resolved)

    netloc = f"[{host}]" if ":" in host else host
    if parts.port:
        netloc = f"{netloc}:{port}"
    path = parts.path or "/"
    if parts.query:
        path = f"{path}?{parts.query}"
    clean = urlunsplit((scheme, netloc, parts.path or "/", parts.query, ""))
    return ValidatedURL(url=clean, scheme=scheme, host=host, port=port, path=path, addresses=addresses)


@dataclass
class FetchResult:
    url: str
    status: int
    content_type: str
    body: bytes
    truncated: bool


def safe_fetch(
    raw_url: str,
    *,
    max_bytes: int = 512 * 1024,
    timeout: float = 8.0,
    max_redirects: int = 3,
    user_agent: str = "TrustCheck/2.1 (+source-check)",
) -> FetchResult:
    """
    GET a user-supplied URL with SSRF protection.

    The TCP connection goes to the validated IP address, while the Host header
    and TLS SNI/certificate check use the original host name.
    """
    import urllib3

    current = raw_url
    for _ in range(max_redirects + 1):
        target = validate_public_url(current)
        address = target.addresses[0]
        host_header = f"[{target.host}]" if ":" in target.host else target.host
        if target.port not in (80, 443):
            host_header = f"{host_header}:{target.port}"
        headers = {
            "Host": host_header,
            "User-Agent": user_agent,
            "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.5",
            "Accept-Encoding": "identity",
        }
        tmo = urllib3.Timeout(connect=min(timeout, 5.0), read=timeout)
        if target.scheme == "https":
            pool: urllib3.HTTPConnectionPool = urllib3.HTTPSConnectionPool(
                address,
                port=target.port,
                timeout=tmo,
                retries=False,
                maxsize=1,
                server_hostname=target.host,
                assert_hostname=target.host,
                cert_reqs="CERT_REQUIRED",
            )
        else:
            pool = urllib3.HTTPConnectionPool(
                address, port=target.port, timeout=tmo, retries=False, maxsize=1
            )
        try:
            resp = pool.urlopen(
                "GET",
                target.path,
                headers=headers,
                redirect=False,
                preload_content=False,
                assert_same_host=False,
            )
        except urllib3.exceptions.HTTPError as exc:
            pool.close()
            raise UnsafeURLError("could not fetch URL") from exc
        try:
            if resp.status in (301, 302, 303, 307, 308):
                location = resp.headers.get("Location")
                if not location:
                    raise UnsafeURLError("redirect without location")
                current = urljoin(target.url, location)
                continue
            chunks, total, truncated = [], 0, False
            for chunk in resp.stream(16 * 1024):
                chunks.append(chunk)
                total += len(chunk)
                if total >= max_bytes:
                    truncated = True
                    break
            body = b"".join(chunks)[:max_bytes]
            return FetchResult(
                url=target.url,
                status=resp.status,
                content_type=resp.headers.get("Content-Type", ""),
                body=body,
                truncated=truncated,
            )
        finally:
            resp.release_conn()
            pool.close()
    raise UnsafeURLError("too many redirects")


# ─────────────────────────────────────────────────────────────
# Upload sniffing
# ─────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class SniffResult:
    kind: str  # "image" | "audio" | "video"
    format: str  # e.g. "jpeg", "wav", "mp4"
    mime: str
    extension: str


_ISO_BMFF_AUDIO_BRANDS = {b"M4A ", b"M4B ", b"M4P ", b"F4A "}
_ISO_BMFF_IMAGE_BRANDS = {b"avif", b"avis", b"heic", b"heix", b"mif1", b"msf1", b"heim", b"heis"}


def sniff_bytes(data: bytes) -> SniffResult | None:
    """Identify a media container from its leading bytes."""
    head = data[:64]
    if head.startswith(b"\xff\xd8\xff"):
        return SniffResult("image", "jpeg", "image/jpeg", ".jpg")
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return SniffResult("image", "png", "image/png", ".png")
    if head[:6] in (b"GIF87a", b"GIF89a"):
        return SniffResult("image", "gif", "image/gif", ".gif")
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return SniffResult("image", "webp", "image/webp", ".webp")
    if head[:2] == b"BM" and len(data) > 26:
        return SniffResult("image", "bmp", "image/bmp", ".bmp")
    if head[:4] in (b"II*\x00", b"MM\x00*"):
        return SniffResult("image", "tiff", "image/tiff", ".tiff")
    if head[:4] == b"RIFF" and head[8:12] == b"WAVE":
        return SniffResult("audio", "wav", "audio/wav", ".wav")
    if head[:4] == b"RIFF" and head[8:12] == b"AVI ":
        return SniffResult("video", "avi", "video/x-msvideo", ".avi")
    if head[:4] == b"fLaC":
        return SniffResult("audio", "flac", "audio/flac", ".flac")
    if head[:4] == b"OggS":
        return SniffResult("audio", "ogg", "audio/ogg", ".ogg")
    if head[:4] == b"FORM" and head[8:12] in (b"AIFF", b"AIFC"):
        return SniffResult("audio", "aiff", "audio/aiff", ".aiff")
    if head[:3] == b"ID3" or (
        len(head) > 1 and head[0] == 0xFF and (head[1] & 0xE0) == 0xE0 and (head[1] & 0x06) != 0
    ):
        return SniffResult("audio", "mp3", "audio/mpeg", ".mp3")
    if len(head) > 1 and head[0] == 0xFF and (head[1] & 0xF6) == 0xF0:
        return SniffResult("audio", "aac", "audio/aac", ".aac")
    if head[4:8] == b"ftyp":
        brand = head[8:12]
        if brand in _ISO_BMFF_AUDIO_BRANDS:
            return SniffResult("audio", "m4a", "audio/mp4", ".m4a")
        if brand in _ISO_BMFF_IMAGE_BRANDS:
            return SniffResult("image", brand.decode("ascii", "replace").strip(), "image/heif", ".heic")
        if brand == b"qt  ":
            return SniffResult("video", "mov", "video/quicktime", ".mov")
        return SniffResult("video", "mp4", "video/mp4", ".mp4")
    if head[:4] == b"\x1a\x45\xdf\xa3":
        # Matroska / WebM: audio-only recordings are common, so this is
        # accepted for both audio and video uploads.
        return SniffResult("video", "webm", "video/webm", ".webm")
    if head[:3] == b"FLV":
        return SniffResult("video", "flv", "video/x-flv", ".flv")
    if head[:4] in (b"\x00\x00\x01\xba", b"\x00\x00\x01\xb3"):
        return SniffResult("video", "mpeg", "video/mpeg", ".mpg")
    return None


# Which detected containers each endpoint accepts.
ACCEPTED_FORMATS = {
    "image": {"jpeg", "png", "gif", "webp", "bmp", "tiff"},
    "audio": {"wav", "flac", "ogg", "aiff", "mp3", "aac", "m4a", "webm", "mp4"},
    "video": {"mp4", "mov", "webm", "avi", "flv", "mpeg"},
}
ACCEPTED_DECLARED_TYPES = {
    "image": ("image/", "application/octet-stream"),
    "audio": (
        "audio/",
        "video/webm",
        "video/mp4",
        "video/ogg",
        "application/ogg",
        "application/octet-stream",
    ),
    "video": ("video/", "application/mp4", "application/octet-stream"),
}


class UnsupportedMediaError(ValueError):
    pass


def check_upload(data: bytes, kind: str, declared_type: str | None) -> SniffResult:
    """Validate an upload for ``kind`` by declared content type and magic bytes."""
    declared = (declared_type or "").split(";", 1)[0].strip().lower()
    if declared and not declared.startswith(ACCEPTED_DECLARED_TYPES[kind]):
        raise UnsupportedMediaError(f"content type {declared!r} is not accepted for {kind} uploads")
    sniffed = sniff_bytes(data)
    if sniffed is None or sniffed.format not in ACCEPTED_FORMATS[kind]:
        raise UnsupportedMediaError(f"file content is not a supported {kind} format")
    return sniffed


# ─────────────────────────────────────────────────────────────
# Headers and credentials
# ─────────────────────────────────────────────────────────────

_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")


def safe_filename(name: str | None, default: str = "upload", max_chars: int = 120) -> str:
    """A display-safe file name: no path, no control chars, bounded length."""
    if not name:
        return default
    name = str(name).replace("\\", "/").rsplit("/", 1)[-1]
    name = "".join(ch for ch in name if ord(ch) >= 0x20 and ord(ch) != 0x7F).strip().strip(".")
    if not name:
        return default
    return name[:max_chars]


def content_disposition(filename: str) -> str:
    """RFC 6266 attachment header with an ASCII fallback and a UTF-8 form."""
    ascii_name = (
        _SAFE_NAME.sub(
            "_", unicodedata.normalize("NFKD", filename).encode("ascii", "ignore").decode("ascii")
        ).strip("._")
        or "download"
    )
    return f"attachment; filename=\"{ascii_name[:150]}\"; filename*=UTF-8''{quote(filename[:150], safe='')}"


def api_key_matches(provided: str | None, expected: str | None) -> bool:
    if not expected or not provided:
        return False
    return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))


_HEX64 = re.compile(r"^[0-9a-f]{64}$")


def is_sha256_hex(value: str) -> bool:
    return bool(isinstance(value, str) and _HEX64.match(value))
