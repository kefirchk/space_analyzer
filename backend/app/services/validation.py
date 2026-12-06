from __future__ import annotations

import csv
import json
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from PIL import Image

from backend.app.core.config import PROJECT_ROOT
from backend.app.core.logging_setup import configure_logging
from backend.app.normalization.quality import (
    add_exact_duplicate_flags,
    enrich_quality,
    find_perceptual_duplicate_candidates,
)
from backend.app.services.catalog import list_materials, resolve_image_path
from backend.app.services.mongo_access import try_repository

logger = configure_logging("space_analyzer.validation")

REPORT_JSON = PROJECT_ROOT / "data" / "processed" / "quality_validation.json"
REPORT_CSV = PROJECT_ROOT / "data" / "processed" / "quality_validation.csv"


def _load_all_records() -> list[dict[str, Any]]:
    payload = list_materials(limit=1000, skip=0)
    records = list(payload.get("records") or [])
    total = int(payload.get("total") or len(records))
    skip = len(records)
    while skip < total:
        more = list_materials(limit=1000, skip=skip)
        batch = list(more.get("records") or [])
        if not batch:
            break
        records.extend(batch)
        skip += len(batch)
    if records:
        return records
    samples = PROJECT_ROOT / "data" / "processed" / "space_samples.json"
    if samples.is_file():
        return list(json.loads(samples.read_text(encoding="utf-8")).get("records") or [])
    return []


def run_validation(
    *,
    use_clip: bool = False,
    model_id: str | None = None,
    model_version: str = "pretrained",
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    stop_flag: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    records = _load_all_records()
    add_exact_duplicate_flags(records)
    perceptual = find_perceptual_duplicate_candidates(records, PROJECT_ROOT)
    encoder = None
    if use_clip:
        from backend.app.ml.clip_encoder import load_clip_encoder

        encoder = load_clip_encoder(model_id=model_id, version=model_version)

    rows = []
    status_counts: dict[str, int] = {}
    theme_counts: dict[str, int] = {}
    for index, record in enumerate(records):
        if stop_flag and stop_flag():
            break
        if progress_callback and index % 5 == 0:
            progress_callback({"processed": index, "total": len(records)})
        clip_score = None
        if encoder is not None:
            path = resolve_image_path(record)
            description = str(record.get("description") or record.get("title") or "")
            if path is not None and description:
                try:
                    with Image.open(path) as image:
                        clip_score = encoder.pair_score(image.convert("RGB"), description)
                except OSError:
                    clip_score = None
        enrich_quality(record, PROJECT_ROOT, clip_pair_score=clip_score)
        quality = record.get("quality") or {}
        status = str(quality.get("status") or "needs_review")
        theme = str(quality.get("theme") or "прочие изображения")
        status_counts[status] = status_counts.get(status, 0) + 1
        theme_counts[theme] = theme_counts.get(theme, 0) + 1
        rows.append(
            {
                "sample_id": record.get("sample_id"),
                "source": record.get("source"),
                "title": record.get("title"),
                "status": status,
                "status_label": quality.get("status_label"),
                "theme": theme,
                "clip_pair_score": quality.get("clip_pair_score"),
                "issues": ";".join(quality.get("issues") or []),
            }
        )
        repo = try_repository()
        if repo is not None and record.get("sample_id"):
            try:
                repo.update_material(
                    str(record["sample_id"]),
                    {"quality": quality, "category": record.get("category")},
                )
            except Exception as exc:
                logger.warning("Could not persist quality for %s: %s", record.get("sample_id"), exc)

    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "record_count": len(records),
        "status_counts": status_counts,
        "theme_counts": theme_counts,
        "perceptual_duplicates": perceptual,
        "used_clip": bool(encoder),
        "rows": rows,
    }
    REPORT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    with REPORT_CSV.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "sample_id",
                "source",
                "title",
                "status",
                "status_label",
                "theme",
                "clip_pair_score",
                "issues",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)
    return {
        "record_count": len(records),
        "status_counts": status_counts,
        "theme_counts": theme_counts,
        "json_path": REPORT_JSON.as_posix(),
        "csv_path": REPORT_CSV.as_posix(),
        "perceptual_duplicate_count": len(perceptual),
        "used_clip": bool(encoder),
    }


def latest_report() -> dict[str, Any] | None:
    if not REPORT_JSON.is_file():
        return None
    return json.loads(REPORT_JSON.read_text(encoding="utf-8"))
