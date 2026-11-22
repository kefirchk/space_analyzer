"""Data-quality checks for normalized image/text samples."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError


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

    low = description.lower()
    generic_phrases = (
        "artist's concept", "artist's impression", "artist impression",
        "illustration of", "image of space", "this image shows",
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


def find_perceptual_duplicate_candidates(records: list[dict[str, Any]], root_dir: Path, max_distance: int = 5) -> list[dict[str, Any]]:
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
                hashes.append((str(record.get("sample_id")), str(record.get("source")), imagehash.phash(image.convert("RGB"))))
        except (UnidentifiedImageError, OSError, ValueError):
            continue
    candidates = []
    for index, left in enumerate(hashes):
        for right in hashes[index + 1:]:
            distance = left[2] - right[2]
            if distance <= max_distance:
                candidates.append({
                    "sample_id_a": left[0], "source_a": left[1],
                    "sample_id_b": right[0], "source_b": right[1],
                    "phash_distance": int(distance),
                })
    return candidates
