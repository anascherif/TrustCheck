"""
Supabase persistence layer.

Tables (see supabase_schema.sql):
  analyses  every analysis run with its JSON results
  reports   generated PDF certificate metadata

Storage bucket:
  reports   generated PDF certificates (private; objects keyed by file hash)

The server authenticates with the service-role key, which bypasses Row Level
Security. That key must only ever live on the server: RLS is enabled with no
anon/authenticated policies, so a leaked anon key cannot read or write data.

Every function degrades gracefully: when Supabase is not configured or a call
fails, reads return empty results and writes return None.
"""

import datetime
import logging
import os
import re
import threading
import time
import uuid
from typing import Any

logger = logging.getLogger("trustcheck.database")

MAX_FILENAME_CHARS = 255
MAX_RESULTS_STRING_CHARS = 20_000  # long strings (e.g. base64 images) are dropped
HISTORY_MAX_LIMIT = 100
ANALYSIS_TYPES = {"image", "video", "batch", "audio"}
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_RETRY_AFTER_FAILURE_S = 60.0

_supabase_client = None
_client_lock = threading.Lock()
_last_failure = 0.0


def _credentials() -> tuple:
    url = (os.environ.get("SUPABASE_URL") or "").strip()
    key = (os.environ.get("SUPABASE_SERVICE_ROLE_KEY") or os.environ.get("SUPABASE_KEY") or "").strip()
    return url, key


def get_supabase():
    """Lazily create the Supabase client; None when unconfigured or unavailable."""
    global _supabase_client, _last_failure
    if _supabase_client is not None:
        return _supabase_client
    url, key = _credentials()
    if not url or not key or "your-project" in url:
        return None
    if time.monotonic() - _last_failure < _RETRY_AFTER_FAILURE_S and _last_failure:
        return None
    with _client_lock:
        if _supabase_client is not None:
            return _supabase_client
        try:
            from supabase import create_client

            _supabase_client = create_client(url, key)
            logger.info("Supabase client initialised.")
        except Exception as exc:
            _last_failure = time.monotonic()
            logger.error("Failed to initialise Supabase client (%s)", type(exc).__name__)
            return None
    return _supabase_client


def is_configured() -> bool:
    url, key = _credentials()
    return bool(url and key and "your-project" not in url)


def is_connected() -> bool:
    """True when a client could be created (does not perform a network call)."""
    return get_supabase() is not None


def _now_iso() -> str:
    return datetime.datetime.now(datetime.UTC).isoformat()


def _clean_filename(filename: str | None) -> str:
    name = (filename or "unknown").replace("\x00", "").strip()
    return name[:MAX_FILENAME_CHARS] or "unknown"


# ─────────────────────────────────────────────────────────────
# Analyses
# ─────────────────────────────────────────────────────────────


def save_analysis(file_hash: str, filename: str, analysis_type: str, results: dict[str, Any]) -> dict | None:
    """Insert one analysis row. Returns the inserted row or None."""
    if not _HEX64.match(file_hash or "") or analysis_type not in ANALYSIS_TYPES:
        logger.warning("save_analysis skipped: invalid hash or analysis type")
        return None
    sb = get_supabase()
    if not sb:
        return None
    row = {
        "file_hash": file_hash,
        "filename": _clean_filename(filename),
        "analysis_type": analysis_type,
        "results": prepare_results(results),  # stored as a JSONB object, not a string
        "created_at": _now_iso(),
    }
    try:
        response = sb.table("analyses").insert(row).execute()
        if response.data:
            logger.info("Analysis saved: %s... (%s)", file_hash[:12], analysis_type)
            return response.data[0]
    except Exception as exc:
        logger.error("Failed to save analysis (%s)", type(exc).__name__)
    return None


def _decode_results(value: Any) -> Any:
    # Rows written by older versions stored results as a JSON string.
    if isinstance(value, str):
        import json

        try:
            return json.loads(value)
        except ValueError:
            return {}
    return value


def get_analysis(file_hash: str) -> dict | None:
    """Most recent analysis for a SHA-256 hash, or None."""
    if not _HEX64.match(file_hash or ""):
        return None
    sb = get_supabase()
    if not sb:
        return None
    try:
        response = (
            sb.table("analyses")
            .select("id, file_hash, filename, analysis_type, results, created_at")
            .eq("file_hash", file_hash)
            .order("created_at", desc=True)
            .limit(1)
            .execute()
        )
        if response.data:
            row = dict(response.data[0])
            row["results"] = _decode_results(row.get("results"))
            return row
    except Exception as exc:
        logger.error("Failed to retrieve analysis (%s)", type(exc).__name__)
    return None


def get_recent_analyses(limit: int = 20) -> list[dict]:
    """Recent analyses (summary columns only) for the history view."""
    sb = get_supabase()
    if not sb:
        return []
    limit = max(1, min(int(limit), HISTORY_MAX_LIMIT))
    columns_with_summary = (
        "id, file_hash, filename, analysis_type, created_at, "
        "verdict:results->>verdict, risk_level:results->>risk_level, trust_score:results->>trust_score"
    )
    for columns in (columns_with_summary, "id, file_hash, filename, analysis_type, created_at"):
        try:
            response = (
                sb.table("analyses").select(columns).order("created_at", desc=True).limit(limit).execute()
            )
            return list(response.data or [])
        except Exception as exc:
            logger.warning("History query failed (%s)", type(exc).__name__)
    return []


# ─────────────────────────────────────────────────────────────
# Storage and reports
# ─────────────────────────────────────────────────────────────


def upload_file(
    bucket: str, path: str, file_bytes: bytes, content_type: str = "application/octet-stream"
) -> str | None:
    """Upload to Supabase Storage. Returns the object path, or None."""
    sb = get_supabase()
    if not sb:
        return None
    if ".." in path or path.startswith("/"):
        logger.warning("Refusing storage path with traversal")
        return None
    try:
        sb.storage.from_(bucket).upload(path, file_bytes, file_options={"content-type": content_type})
        logger.info("File uploaded to %s/%s", bucket, path)
        return path
    except Exception as exc:
        logger.error("Storage upload failed (%s)", type(exc).__name__)
        return None


def get_signed_url(bucket: str, path: str, expires_in: int = 3600) -> str | None:
    """Time-limited URL for a private object."""
    sb = get_supabase()
    if not sb:
        return None
    try:
        res = sb.storage.from_(bucket).create_signed_url(path, expires_in)
        if isinstance(res, dict):
            return res.get("signedURL") or res.get("signed_url") or res.get("signedUrl")
        return getattr(res, "signed_url", None)
    except Exception as exc:
        logger.error("Signed URL creation failed (%s)", type(exc).__name__)
        return None


def save_report(file_hash: str, filename: str, pdf_bytes: bytes) -> dict | None:
    """Store a PDF certificate and record it in the reports table."""
    if not _HEX64.match(file_hash or ""):
        return None
    sb = get_supabase()
    if not sb:
        return None
    # The object key never contains user input (no traversal, no collisions).
    storage_path = f"{file_hash}/{uuid.uuid4().hex}.pdf"
    stored = upload_file("reports", storage_path, pdf_bytes, "application/pdf")
    row = {
        "file_hash": file_hash,
        "filename": _clean_filename(filename),
        "report_path": stored or "",
        "created_at": _now_iso(),
    }
    legacy_row = {k: v for k, v in row.items() if k != "report_path"}
    legacy_row["report_url"] = stored or ""
    # Older deployments only have the report_url column.
    for candidate in (row, legacy_row):
        try:
            response = sb.table("reports").insert(candidate).execute()
            if response.data:
                logger.info("Report saved: %s...", file_hash[:12])
                return response.data[0]
            return None
        except Exception as exc:
            logger.error("Failed to save report (%s)", type(exc).__name__)
    return None


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────


def prepare_results(obj: Any, _depth: int = 0) -> Any:
    """
    Make a results tree storable: drop raw bytes and very long strings (base64
    images), replace non-finite floats with None, and bound nesting depth.
    """
    if _depth > 20:
        return None
    if isinstance(obj, dict):
        return {str(k)[:200]: prepare_results(v, _depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [prepare_results(v, _depth + 1) for v in obj[:500]]
    if isinstance(obj, (bytes, bytearray, memoryview)):
        return f"[binary {len(obj)} bytes]"
    if isinstance(obj, str):
        return obj if len(obj) <= MAX_RESULTS_STRING_CHARS else f"[omitted {len(obj)} chars]"
    if isinstance(obj, float):
        return obj if obj == obj and obj not in (float("inf"), float("-inf")) else None
    if obj is None or isinstance(obj, (bool, int)):
        return obj
    try:
        import numpy as np

        if isinstance(obj, np.generic):
            return prepare_results(obj.item(), _depth + 1)
        if isinstance(obj, np.ndarray):
            return prepare_results(obj.tolist()[:500], _depth + 1)
    except ImportError:  # pragma: no cover
        pass
    return str(obj)[:1000]


# Kept for backwards compatibility with older imports.
_strip_bytes = prepare_results
