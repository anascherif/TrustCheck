"""
Axis B.3: EXIF forensics and geolocation verification.

Pipeline:
  1. Extract the EXIF profile (camera, capture settings, software, GPS).
  2. Flag editing software, missing camera data, absent GPS on GPS-capable
     phones, and timestamp anomalies.
  3. Reverse-geocode GPS coordinates with OpenStreetMap Nominatim.
  4. Compare against the claimed location: forward-geocode the claim and
     measure the great-circle (haversine) distance; fall back to an LLM
     comparison only when the claim cannot be geocoded.

Nominatim is called with a fixed base URL (never a user-supplied URL), a
descriptive User-Agent, short timeouts, a process-wide 1 request/second
throttle (per the usage policy) and an in-memory cache.
"""

import datetime
import io
import logging
import math
import os
import threading
import time
from typing import Any

try:
    import piexif

    PIEXIF_AVAILABLE = True
except ImportError:
    PIEXIF_AVAILABLE = False

import requests
from PIL import Image

from cache import TTLCache
from llm_guard import (
    coerce_enum,
    coerce_float,
    coerce_str,
    extract_json_object,
    is_error_reply,
    with_policy,
    wrap_untrusted,
)
from llm_router import get_session, route_text

logger = logging.getLogger("trustcheck.geolocation")

NOMINATIM_BASE = os.environ.get("NOMINATIM_BASE_URL", "https://nominatim.openstreetmap.org").rstrip("/")
NOMINATIM_REVERSE_URL = f"{NOMINATIM_BASE}/reverse"
NOMINATIM_SEARCH_URL = f"{NOMINATIM_BASE}/search"
NOMINATIM_USER_AGENT = os.environ.get("NOMINATIM_USER_AGENT", "TrustCheck/2.1 (media verification)")
MAX_LOCATION_CHARS = 200
MAX_EXIF_STR = 128

# Distance thresholds for the claimed-vs-EXIF comparison (kilometres).
MATCH_KM = 25.0
PARTIAL_KM = 150.0

# Only successful lookups are cached, so a transient outage is retried later.
_geo_cache = TTLCache(max_entries=1024, ttl_seconds=24 * 3600)
_nominatim_lock = threading.Lock()
_nominatim_last = 0.0


def _nominatim_get(url: str, params: dict[str, Any]) -> Any | None:
    """Throttled GET against Nominatim; returns parsed JSON or None."""
    global _nominatim_last
    with _nominatim_lock:
        wait = 1.0 - (time.monotonic() - _nominatim_last)
        if wait > 0:
            time.sleep(wait)
        _nominatim_last = time.monotonic()
    try:
        resp = get_session().get(
            url, params=params, headers={"User-Agent": NOMINATIM_USER_AGENT}, timeout=(4.0, 8.0)
        )
        if resp.status_code >= 400:
            logger.warning("Nominatim returned HTTP %s", resp.status_code)
            return None
        return resp.json()
    except (requests.exceptions.RequestException, ValueError) as exc:
        logger.warning("Nominatim unavailable (%s)", type(exc).__name__)
        return None


# ─────────────────────────────────────────────────────────────
# EXIF extraction
# ─────────────────────────────────────────────────────────────


def _decode_exif_value(value) -> str:
    """Decode EXIF byte strings safely and cap their length."""
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    text = str(value).replace("\x00", "").strip()
    text = "".join(ch for ch in text if ch.isprintable())
    return text[:MAX_EXIF_STR]


def _rational(value) -> float | None:
    try:
        num, den = value
        if den == 0:
            return None
        result = num / den
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def _extract_gps_coord(gps_ifd: dict, coord_tag: int, ref_tag: int) -> float | None:
    """Convert an EXIF DMS triple to signed decimal degrees."""
    dms = gps_ifd.get(coord_tag)
    if not dms or len(dms) < 3:
        return None
    degrees, minutes, seconds = (_rational(x) for x in dms[:3])
    if degrees is None or minutes is None or seconds is None:
        return None
    decimal = degrees + minutes / 60.0 + seconds / 3600.0
    ref = gps_ifd.get(ref_tag, b"N")
    ref = _decode_exif_value(ref).upper()
    if ref in ("S", "W"):
        decimal = -decimal
    return round(decimal, 6)


def extract_exif(image_bytes: bytes) -> dict[str, Any]:
    """Extract the EXIF forensic profile (camera, timing, settings, GPS, software)."""
    result: dict[str, Any] = {
        "gps_lat": None,
        "gps_lon": None,
        "datetime_original": None,
        "datetime_digitized": None,
        "camera_make": None,
        "camera_model": None,
        "software": None,
        "iso": None,
        "f_number": None,
        "exposure_time": None,
        "focal_length": None,
        "flash": None,
        "orientation": None,
        "image_width": None,
        "image_height": None,
        "has_gps": False,
        "raw_gps": None,
        "gps_altitude": None,
        "gps_date": None,
    }
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            result["image_width"], result["image_height"] = img.width, img.height
    except Exception:
        logger.debug("Could not read image dimensions")

    if not PIEXIF_AVAILABLE:
        result["error"] = "piexif library not installed"
        return result
    try:
        exif_dict = piexif.load(image_bytes)
    except Exception:
        result["error"] = "No EXIF block found"
        return result

    ifd0 = exif_dict.get("0th", {}) or {}
    if piexif.ImageIFD.Make in ifd0:
        result["camera_make"] = _decode_exif_value(ifd0[piexif.ImageIFD.Make]) or None
    if piexif.ImageIFD.Model in ifd0:
        result["camera_model"] = _decode_exif_value(ifd0[piexif.ImageIFD.Model]) or None
    if piexif.ImageIFD.Software in ifd0:
        result["software"] = _decode_exif_value(ifd0[piexif.ImageIFD.Software]) or None
    if isinstance(ifd0.get(piexif.ImageIFD.Orientation), int):
        result["orientation"] = ifd0[piexif.ImageIFD.Orientation]

    exif_ifd = exif_dict.get("Exif", {}) or {}
    if piexif.ExifIFD.DateTimeOriginal in exif_ifd:
        result["datetime_original"] = _decode_exif_value(exif_ifd[piexif.ExifIFD.DateTimeOriginal]) or None
    if piexif.ExifIFD.DateTimeDigitized in exif_ifd:
        result["datetime_digitized"] = _decode_exif_value(exif_ifd[piexif.ExifIFD.DateTimeDigitized]) or None
    if piexif.ExifIFD.ISOSpeedRatings in exif_ifd:
        iso = exif_ifd[piexif.ExifIFD.ISOSpeedRatings]
        if isinstance(iso, int):
            result["iso"] = iso
        elif isinstance(iso, (list, tuple)) and iso and isinstance(iso[0], int):
            result["iso"] = iso[0]
    fn = _rational(exif_ifd.get(piexif.ExifIFD.FNumber)) if piexif.ExifIFD.FNumber in exif_ifd else None
    if fn is not None:
        result["f_number"] = round(fn, 1)
    et = exif_ifd.get(piexif.ExifIFD.ExposureTime)
    if isinstance(et, tuple) and len(et) == 2 and et[1]:
        result["exposure_time"] = f"{et[0]}/{et[1]}s"
    fl = (
        _rational(exif_ifd.get(piexif.ExifIFD.FocalLength))
        if piexif.ExifIFD.FocalLength in exif_ifd
        else None
    )
    if fl is not None:
        result["focal_length"] = round(fl, 1)
    flash_val = exif_ifd.get(piexif.ExifIFD.Flash)
    if isinstance(flash_val, int):
        result["flash"] = "fired" if flash_val & 0x1 else "did not fire"

    gps_ifd = exif_dict.get("GPS", {}) or {}
    if gps_ifd:
        lat = _extract_gps_coord(gps_ifd, piexif.GPSIFD.GPSLatitude, piexif.GPSIFD.GPSLatitudeRef)
        lon = _extract_gps_coord(gps_ifd, piexif.GPSIFD.GPSLongitude, piexif.GPSIFD.GPSLongitudeRef)
        if lat is not None and lon is not None and -90 <= lat <= 90 and -180 <= lon <= 180:
            result.update(gps_lat=lat, gps_lon=lon, has_gps=True, raw_gps={"latitude": lat, "longitude": lon})
        elif lat is not None or lon is not None:
            result["gps_invalid"] = True
        alt = (
            _rational(gps_ifd.get(piexif.GPSIFD.GPSAltitude))
            if piexif.GPSIFD.GPSAltitude in gps_ifd
            else None
        )
        if alt is not None:
            result["gps_altitude"] = round(alt, 1)
        if piexif.GPSIFD.GPSDateStamp in gps_ifd:
            result["gps_date"] = _decode_exif_value(gps_ifd[piexif.GPSIFD.GPSDateStamp]) or None
    return result


def _parse_exif_datetime(value: str | None) -> datetime.datetime | None:
    if not value:
        return None
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y:%m:%d"):
        try:
            return datetime.datetime.strptime(value[:19], fmt)
        except ValueError:
            continue
    return None


# ─────────────────────────────────────────────────────────────
# Geocoding
# ─────────────────────────────────────────────────────────────


def _reverse_geocode_cached(lat4: float, lon4: float) -> dict[str, Any] | None:
    key = ("reverse", lat4, lon4)
    cached = _geo_cache.get(key)
    if cached is not None:
        return cached
    data = _nominatim_get(
        NOMINATIM_REVERSE_URL, {"lat": lat4, "lon": lon4, "format": "json", "addressdetails": 1, "zoom": 14}
    )
    if not isinstance(data, dict) or "error" in data:
        return None
    address = data.get("address") or {}
    info = {
        "display_name": coerce_str(data.get("display_name"), 300, "Unknown"),
        "country": coerce_str(address.get("country"), 100),
        "country_code": coerce_str(address.get("country_code"), 5),
        "state": coerce_str(address.get("state"), 100),
        "city": coerce_str(address.get("city") or address.get("town") or address.get("village"), 100),
        "road": coerce_str(address.get("road"), 150),
    }
    _geo_cache.set(key, info)
    return info


def reverse_geocode(lat: float, lon: float) -> dict[str, Any]:
    """Reverse geocode coordinates (cached at ~11 m precision)."""
    info = _reverse_geocode_cached(round(lat, 4), round(lon, 4))
    if info is None:
        return {
            "display_name": f"Coordinates: {lat}, {lon}",
            "country": "",
            "lat": lat,
            "lon": lon,
            "error": "reverse geocoding unavailable",
        }
    return {**info, "lat": lat, "lon": lon}


def forward_geocode(place: str) -> tuple[float, float, str] | None:
    """Geocode a free-text place name. Returns (lat, lon, display_name) or None."""
    place = (place or "").strip()[:MAX_LOCATION_CHARS]
    if not place:
        return None
    key = ("forward", place.lower())
    cached = _geo_cache.get(key)
    if cached is not None:
        return tuple(cached)
    data = _nominatim_get(NOMINATIM_SEARCH_URL, {"q": place, "format": "json", "limit": 1})
    if not isinstance(data, list) or not data:
        return None
    try:
        lat, lon = float(data[0]["lat"]), float(data[0]["lon"])
    except (KeyError, TypeError, ValueError):
        return None
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        return None
    found = (lat, lon, coerce_str(data[0].get("display_name"), 300))
    _geo_cache.set(key, found)
    return found


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in kilometres."""
    r = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(min(1.0, math.sqrt(a)))


# ─────────────────────────────────────────────────────────────
# Location comparison
# ─────────────────────────────────────────────────────────────

GEO_SYSTEM_PROMPT = with_policy(
    "You compare two place descriptions and decide whether they refer to the same place. "
    "Respond with ONLY a JSON object."
)


def compare_locations(geocoded: dict[str, Any], claimed_location: str) -> dict[str, Any]:
    """Compare the EXIF location with the claimed location."""
    claimed_location = (claimed_location or "").strip()[:MAX_LOCATION_CHARS]
    if not claimed_location:
        return {
            "match": "no_claim",
            "confidence": 0.0,
            "explanation": "No location claim provided for comparison.",
        }

    lat, lon = geocoded.get("lat"), geocoded.get("lon")
    claimed = forward_geocode(claimed_location)
    if claimed is not None and lat is not None and lon is not None:
        c_lat, c_lon, c_name = claimed
        distance = haversine_km(lat, lon, c_lat, c_lon)
        if distance <= MATCH_KM:
            match = "match"
        elif distance <= PARTIAL_KM:
            match = "partial"
        else:
            match = "mismatch"
        # Confidence grows with distance from the decision thresholds.
        if match == "match":
            confidence = 0.6 + 0.4 * (1 - distance / MATCH_KM)
        elif match == "partial":
            confidence = 0.5
        else:
            confidence = min(0.98, 0.6 + 0.4 * (1 - math.exp(-(distance - PARTIAL_KM) / 500.0)))
        return {
            "match": match,
            "confidence": round(confidence, 3),
            "distance_km": round(distance, 1),
            "claimed_coordinates": {"lat": c_lat, "lon": c_lon, "display_name": c_name},
            "method": "haversine",
            "explanation": (
                f"EXIF GPS position is {distance:,.0f} km from the claimed location "
                f"({c_name or claimed_location})."
            ),
        }

    prompt = (
        "Location from image metadata (EXIF GPS, reverse geocoded):\n"
        f"  Address: {geocoded.get('display_name', 'Unknown')}\n"
        f"  Country: {geocoded.get('country', 'Unknown')}\n"
        f"  City: {geocoded.get('city', 'Unknown')}\n"
        f"  Coordinates: {lat}, {lon}\n\n"
        "Claimed location (untrusted user text):\n"
        f"{wrap_untrusted('CLAIMED_LOCATION', claimed_location, MAX_LOCATION_CHARS)}\n\n"
        'Respond with: {"match": "match" | "mismatch" | "partial" | "uncertain", '
        '"confidence": <float 0.0-1.0>, "explanation": "brief explanation"}'
    )
    raw = route_text(prompt, system_prompt=GEO_SYSTEM_PROMPT, temperature=0.1, json_mode=True)
    parsed = None if is_error_reply(raw) else extract_json_object(raw)
    if parsed is None:
        return {
            "match": "uncertain",
            "confidence": 0.5,
            "method": "unavailable",
            "explanation": "Could not compare the claimed location automatically.",
        }
    return {
        "match": coerce_enum(parsed.get("match"), ("match", "mismatch", "partial", "uncertain"), "uncertain"),
        "confidence": coerce_float(parsed.get("confidence"), 0.5),
        "method": "llm",
        "explanation": coerce_str(parsed.get("explanation"), 500),
    }


# ─────────────────────────────────────────────────────────────
# Unified analysis
# ─────────────────────────────────────────────────────────────

EDIT_SIGNATURES = [
    ("photoshop", "Adobe Photoshop detected: manual editing likely"),
    ("lightroom", "Adobe Lightroom detected: image processed"),
    ("gimp", "GIMP detected"),
    ("affinity", "Affinity Photo detected: post-processing confirmed"),
    ("snapseed", "Snapseed (mobile editor) detected"),
    ("vsco", "VSCO filter app detected"),
    ("facetune", "Facetune detected: face retouching likely"),
    ("instagram", "Instagram filter applied"),
    ("canva", "Canva design tool: image may be a composite"),
    ("picsart", "PicsArt editor detected"),
    ("midjourney", "Midjourney tag present: AI-generated image"),
    ("dall-e", "DALL-E tag present: AI-generated image"),
    ("stable diffusion", "Stable Diffusion tag present: AI-generated image"),
    ("firefly", "Adobe Firefly tag present: generative AI involved"),
    ("whatsapp", "WhatsApp re-compression detected (quality loss)"),
    ("telegram", "Telegram re-compression detected"),
]

GPS_CAPABLE_BRANDS = [
    "samsung",
    "apple",
    "huawei",
    "xiaomi",
    "google",
    "pixel",
    "oneplus",
    "iphone",
    "oppo",
    "vivo",
]


def _flag_software(software: str | None) -> list:
    """Flag software tags that indicate post-processing or generation."""
    if not software:
        return []
    s = software.lower()
    return [message for keyword, message in EDIT_SIGNATURES if keyword in s]


def analyze_geolocation(image_bytes: bytes, claimed_location: str = "") -> dict[str, Any]:
    """Full EXIF forensics + geolocation pipeline."""
    claimed_location = (claimed_location or "").strip()[:MAX_LOCATION_CHARS]
    exif = extract_exif(image_bytes)
    software_flags = _flag_software(exif.get("software"))

    camera_info = {
        "make": exif.get("camera_make"),
        "model": exif.get("camera_model"),
        "software": exif.get("software"),
        "datetime": exif.get("datetime_original"),
        "datetime_digitized": exif.get("datetime_digitized"),
        "iso": exif.get("iso"),
        "f_number": exif.get("f_number"),
        "exposure_time": exif.get("exposure_time"),
        "focal_length": exif.get("focal_length"),
        "flash": exif.get("flash"),
        "orientation": exif.get("orientation"),
        "resolution": (
            f"{exif['image_width']}×{exif['image_height']}px"
            if exif.get("image_width") and exif.get("image_height")
            else None
        ),
    }
    result: dict[str, Any] = {
        "has_gps": exif.get("has_gps", False),
        "exif_data": exif,
        "geocoded_location": None,
        "location_comparison": None,
        "camera_info": camera_info,
        "software_flags": software_flags,
        "forensic_signals": [],
        "verdict": "no_gps_data",
    }

    signals = list(software_flags)
    if exif.get("software"):
        signals.insert(0, f"Software tag present: '{exif['software']}' (possible post-processing)")
    if not exif.get("camera_make") and not exif.get("camera_model"):
        signals.append(
            "No camera make/model: EXIF may have been stripped, or the image is a screenshot or render"
        )
    if exif.get("camera_make") and not exif.get("has_gps"):
        make_lower = exif["camera_make"].lower()
        if any(brand in make_lower for brand in GPS_CAPABLE_BRANDS):
            signals.append(
                f"GPS absent although {exif['camera_make']} devices usually record it: location may have "
                "been disabled or removed by an app or the user"
            )
    if exif.get("gps_invalid"):
        signals.append("GPS tags present but coordinates are invalid or out of range")

    taken = _parse_exif_datetime(exif.get("datetime_original"))
    digitized = _parse_exif_datetime(exif.get("datetime_digitized"))
    if taken and taken > datetime.datetime.now() + datetime.timedelta(days=1):
        signals.append("Capture timestamp is in the future")
    if taken and taken.year < 1990:
        signals.append("Capture timestamp predates consumer digital cameras (likely reset clock or forged)")
    if taken and digitized and abs((digitized - taken).total_seconds()) > 86400:
        signals.append("Original and digitized timestamps differ by more than a day")
    result["forensic_signals"] = signals

    meta_parts = []
    if camera_info["make"] or camera_info["model"]:
        meta_parts.append(f"Camera: {(camera_info['make'] or '')} {(camera_info['model'] or '')}".strip())
    if camera_info["datetime"]:
        meta_parts.append(f"Captured: {camera_info['datetime']}")
    if camera_info["iso"]:
        meta_parts.append(f"ISO {camera_info['iso']}")
    if camera_info["f_number"]:
        meta_parts.append(f"f/{camera_info['f_number']}")
    if camera_info["exposure_time"]:
        meta_parts.append(f"Exposure {camera_info['exposure_time']}")
    if camera_info["focal_length"]:
        meta_parts.append(f"Focal {camera_info['focal_length']}mm")

    if not exif.get("has_gps"):
        if meta_parts:
            result["details"] = f"No GPS coordinates found. EXIF profile: {' | '.join(meta_parts)}. " + (
                f"Forensic flags: {'; '.join(signals)}" if signals else "No software editing flags."
            )
        else:
            result["details"] = (
                "No GPS metadata found. No camera EXIF data present: the image may be a screenshot, "
                "a render, or have had all metadata stripped."
            )
        return result

    geocoded = reverse_geocode(exif["gps_lat"], exif["gps_lon"])
    result["geocoded_location"] = geocoded
    if claimed_location:
        comparison = compare_locations(geocoded, claimed_location)
        result["location_comparison"] = comparison
        result["verdict"] = comparison["match"]
        result["details"] = comparison["explanation"]
    else:
        result["verdict"] = "gps_found"
        result["details"] = f"GPS location detected: {geocoded.get('display_name', 'Unknown')}." + (
            f" | {' | '.join(meta_parts)}" if meta_parts else ""
        )
    return result


def get_geo_verdict_display(verdict: str) -> tuple:
    """Return (emoji, color, label) for geolocation verdicts."""
    mapping = {
        "match": ("✅", "#00C853", "Location Match"),
        "mismatch": ("❌", "#FF1744", "Location Mismatch"),
        "partial": ("⚠️", "#FF9100", "Partial Match"),
        "uncertain": ("❓", "#9E9E9E", "Uncertain"),
        "no_gps_data": ("📍", "#9E9E9E", "No GPS Data"),
        "gps_found": ("📍", "#00C853", "GPS Found"),
        "no_claim": ("📍", "#9E9E9E", "No Claim"),
    }
    return mapping.get(verdict, ("❓", "#9E9E9E", "Unknown"))
