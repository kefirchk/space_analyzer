"""Canonical schema and normalization helpers for astronomy media records."""
from __future__ import annotations

from datetime import date, datetime, timezone
from html import unescape
import hashlib
import re
import unicodedata
from typing import Any

from backend.app.schemas.asset import validate_asset_record

SCHEMA_VERSION = "1.0"


def clean_text(value: Any) -> str:
    """Convert strings/HTML-like values to normalized plain text, preserving meaning."""
    if value is None:
        return ""
    if isinstance(value, dict):
        value = value.get("rendered") or value.get("raw") or ""
    if isinstance(value, (list, tuple, set)):
        value = ", ".join(str(item) for item in value if item is not None)
    text = unescape(unicodedata.normalize("NFKC", str(value)))
    text = re.sub(r"<script\b[^>]*>.*?</script>", " ", text, flags=re.I | re.S)
    text = re.sub(r"<style\b[^>]*>.*?</style>", " ", text, flags=re.I | re.S)
    text = re.sub(r"<[^>]+>", " ", text)
    text = text.replace("&nbsp;", " ").replace("&amp;", "&")
    return re.sub(r"\s+", " ", text).strip()


def normalize_date(value: Any) -> str | None:
    """Return ISO date when parseable; preserve unknown values as None."""
    text = clean_text(value)
    if not text:
        return None
    for candidate in (text[:10], text):
        try:
            return date.fromisoformat(candidate).isoformat()
        except ValueError:
            pass
    for fmt in ("%d %B %Y, %H:%M", "%d %b %Y, %H:%M", "%d %B %Y", "%d %b %Y", "%Y/%m/%d"):
        try:
            return datetime.strptime(text, fmt).date().isoformat()
        except ValueError:
            continue
    return None


def make_sample_id(source: str, source_id: str) -> str:
    safe_source = re.sub(r"[^a-z0-9_-]+", "_", source.lower()).strip("_")
    digest = hashlib.sha1(f"{source}:{source_id}".encode("utf-8")).hexdigest()[:10]
    return f"{safe_source}_{digest}"


def normalize_record(
    *,
    source: str,
    source_id: str,
    title: Any,
    description: Any,
    source_page_url: str,
    image_url: str,
    local_path: str,
    image_format: str,
    image_width: int,
    image_height: int,
    image_sha256: str,
    created_at: Any = None,
    keywords: Any = None,
    credit: Any = None,
    category: Any = None,
    object_name: Any = None,
    resource_type: Any = None,
    license_name: Any = None,
    raw_metadata_path: str | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Map source-specific fields into the project's stable common structure."""
    if isinstance(keywords, str):
        keyword_list = [clean_text(part) for part in re.split(r"[,;|]", keywords)]
    elif isinstance(keywords, (list, tuple, set)):
        keyword_list = [clean_text(item) for item in keywords]
    else:
        keyword_list = []
    keyword_list = list(dict.fromkeys(item for item in keyword_list if item))

    record = {
        "schema_version": SCHEMA_VERSION,
        "sample_id": make_sample_id(source, str(source_id)),
        "source": source,
        "source_id": str(source_id),
        "title": clean_text(title),
        "description_original": str(description) if description is not None else "",
        "description": clean_text(description),
        "date": normalize_date(created_at),
        "language": "en",  # Source descriptions are primarily published in English.
        "keywords": keyword_list,
        "media_type": "image",
        "source_page_url": clean_text(source_page_url),
        "image": {
            "original_url": clean_text(image_url),
            "local_path": clean_text(local_path),
            "format": clean_text(image_format).upper(),
            "width": int(image_width),
            "height": int(image_height),
            "sha256": clean_text(image_sha256),
        },
        "metadata": {
            "credit": clean_text(credit),
            "category": clean_text(category),
            "object_name": clean_text(object_name),
            "resource_type": clean_text(resource_type),
            "license": clean_text(license_name),
            "raw_metadata_path": raw_metadata_path,
            **(extra_metadata or {}),
        },
        "quality": {
            "image_valid": True,
            "description_valid": bool(clean_text(description)),
            "pair_valid": None,  # This requires human review; never infer it automatically.
            "duplicate_sha256": False,
            "review_required": True,
        },
        "collected_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    return validate_asset_record(record)
