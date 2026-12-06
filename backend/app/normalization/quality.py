"""Data-quality checks for normalized image/text samples."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

from backend.app.ml.categories import classify_theme, theme_labels

STATUS_PRE_APPROVED = "pre_approved"
STATUS_NEEDS_REVIEW = "needs_review"
STATUS_PROBLEM = "problem_detected"

STATUS_LABELS = {
    STATUS_PRE_APPROVED: "предварительно подходит",
    STATUS_NEEDS_REVIEW: "требуется ручная проверка",
    STATUS_PROBLEM: "обнаружена вероятная проблема",
}

HARD_ISSUES = {
    "local_image_file_missing",
    "local_image_invalid",
    "missing_description",
    "missing_local_image",
    "not_image_media_type",
}

MIN_IMAGE_SIDE = 64
MAX_IMAGE_PIXELS = 80_000_000
ALLOWED_FORMATS = {"JPEG", "JPG", "PNG", "WEBP", "TIFF", "TIF", "BMP", "GIF"}


def assess_record(record: dict[str, Any], root_dir: Path) -> list[str]:
    issues: list[str] = []
    title = str(record.get("title") or "").strip()
    description = str(record.get("description") or "").strip()
    image = record.get("image") or {}

    if not title:
        issues.append("missing_title")
    if not description:
        issues.append("missing_description")
    elif len(description) < 100 or len(description.split()) < 15:
        issues.append("short_description_review")
    if not record.get("source_page_url"):
        issues.append("missing_source_page_url")
    if not image.get("original_url"):
        issues.append("missing_image_url")
    if not image.get("local_path"):
        issues.append("missing_local_image")
    else:
        path = Path(root_dir) / str(image["local_path"])
        if not path.exists():
            issues.append("local_image_file_missing")
        else:
            try:
                with Image.open(path) as img:
                    img.verify()
            except (UnidentifiedImageError, OSError, ValueError):
                issues.append("local_image_invalid")
    if record.get("media_type") != "image":
        issues.append("not_image_media_type")

    image_path = Path(root_dir) / str(image.get("local_path") or "")
    if image_path.is_file():
        try:
            with Image.open(image_path) as img:
                width, height = img.size
                fmt = (img.format or str(image.get("format") or "")).upper()
            if fmt and fmt not in ALLOWED_FORMATS:
                issues.append("unsupported_image_format")
            if min(width, height) < MIN_IMAGE_SIDE:
                issues.append("low_resolution_image")
            if width * height > MAX_IMAGE_PIXELS:
                issues.append("excessive_image_resolution")
            size_bytes = image_path.stat().st_size
            record.setdefault("image", {})
            record["image"]["width"] = record["image"].get("width") or width
            record["image"]["height"] = record["image"].get("height") or height
            record["quality"] = record.get("quality") or {}
            record["quality"]["image_bytes"] = size_bytes
        except (UnidentifiedImageError, OSError, ValueError):
            if "local_image_invalid" not in issues:
                issues.append("local_image_invalid")

    low = description.lower()
    generic_phrases = (
        "artist's concept",
        "artist's impression",
        "artist impression",
        "illustration of",
        "image of space",
        "this image shows",
    )
    if any(phrase in low for phrase in generic_phrases):
        issues.append("possibly_generic_or_illustrative_description")

    metadata = record.get("metadata") or {}
    if record.get("source") == "esa_hubble":
        resource_type = str(metadata.get("resource_type") or "").lower()
        if any(term in resource_type for term in ("artwork", "collage", "simulation", "chart")):
            issues.append("non_photographic_resource_type")
        if not metadata.get("credit"):
            issues.append("missing_required_credit_review")

    # Pair semantic relevance cannot be reliably determined by a simple rule.
    pair_valid = record.get("quality", {}).get("pair_valid")
    if pair_valid is None:
        issues.append("pair_requires_manual_review")
    elif pair_valid is False:
        issues.append("pair_marked_not_suitable")
    return issues


def add_exact_duplicate_flags(records: list[dict[str, Any]]) -> list[list[str]]:
    groups: dict[str, list[str]] = defaultdict(list)
    for record in records:
        digest = str((record.get("image") or {}).get("sha256") or "")
        if digest:
            groups[digest].append(str(record.get("sample_id")))
    duplicates = [ids for ids in groups.values() if len(ids) > 1]
    duplicate_ids = {sample_id for group in duplicates for sample_id in group}
    for record in records:
        if record.get("sample_id") in duplicate_ids:
            record.setdefault("quality", {})["duplicate_sha256"] = True
    return duplicates


def find_perceptual_duplicate_candidates(
    records: list[dict[str, Any]], root_dir: Path, max_distance: int = 5
) -> list[dict[str, Any]]:
    """Return visually similar image pairs; candidates are for human review, not deletion."""
    try:
        import imagehash  # type: ignore
    except ImportError:
        return []
    hashes: list[tuple[str, str, Any]] = []
    for record in records:
        relative = (record.get("image") or {}).get("local_path")
        if not relative:
            continue
        path = Path(root_dir) / str(relative)
        if not path.exists():
            continue
        try:
            with Image.open(path) as image:
                hashes.append(
                    (
                        str(record.get("sample_id")),
                        str(record.get("source")),
                        imagehash.phash(image.convert("RGB")),
                    )
                )
        except (UnidentifiedImageError, OSError, ValueError):
            continue
    candidates = []
    for index, left in enumerate(hashes):
        for right in hashes[index + 1 :]:
            distance = left[2] - right[2]
            if distance <= max_distance:
                candidates.append(
                    {
                        "sample_id_a": left[0],
                        "source_a": left[1],
                        "sample_id_b": right[0],
                        "source_b": right[1],
                        "phash_distance": int(distance),
                    }
                )
    return candidates


def assign_status(issues: list[str], clip_pair_score: float | None = None) -> str:
    if any(item in HARD_ISSUES for item in issues):
        return STATUS_PROBLEM
    if clip_pair_score is not None and clip_pair_score < 0.12:
        return STATUS_PROBLEM
    review_markers = {
        "short_description_review",
        "pair_requires_manual_review",
        "possibly_generic_or_illustrative_description",
        "non_photographic_resource_type",
        "missing_required_credit_review",
        "low_resolution_image",
        "unsupported_image_format",
        "duplicate_sha256",
    }
    if any(item in review_markers for item in issues):
        return STATUS_NEEDS_REVIEW
    if clip_pair_score is not None and clip_pair_score < 0.20:
        return STATUS_NEEDS_REVIEW
    if issues:
        return STATUS_NEEDS_REVIEW
    return STATUS_PRE_APPROVED


def enrich_quality(
    record: dict[str, Any],
    root_dir: Path,
    *,
    clip_pair_score: float | None = None,
) -> dict[str, Any]:
    """Attach status, theme and issues. Never deletes the original record."""
    issues = assess_record(record, root_dir)
    quality = record.setdefault("quality", {})
    if quality.get("duplicate_sha256"):
        issues.append("duplicate_sha256")
    theme = classify_theme(
        title=str(record.get("title") or ""),
        description=str(record.get("description") or ""),
        keywords=list(record.get("keywords") or []),
        source_category=str((record.get("metadata") or {}).get("category") or ""),
    )
    if clip_pair_score is not None:
        quality["clip_pair_score"] = float(clip_pair_score)
        if clip_pair_score < 0.20:
            issues.append("low_clip_image_text_similarity")
    status = assign_status(issues, clip_pair_score)
    quality["issues"] = issues
    quality["status"] = status
    quality["status_label"] = STATUS_LABELS[status]
    quality["theme"] = theme
    quality["review_required"] = status != STATUS_PRE_APPROVED
    quality["image_valid"] = not any(
        item in issues
        for item in ("local_image_file_missing", "local_image_invalid", "missing_local_image")
    )
    quality["description_valid"] = "missing_description" not in issues
    record["category"] = theme
    return record


def theme_catalog() -> list[str]:
    return theme_labels()
