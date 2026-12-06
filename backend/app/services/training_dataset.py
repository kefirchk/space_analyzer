"""Export manually approved catalogue pairs into a versioned Colab-ready dataset."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from typing import Any

from backend.app.core.config import PROJECT_ROOT
from backend.app.services.mongo_access import try_repository

DATASET_ROOT = PROJECT_ROOT / "data" / "datasets" / "space_analyzer_curated"


def _split(sample_id: str) -> str:
    value = int(hashlib.sha1(sample_id.encode("utf-8")).hexdigest()[:8], 16) % 100
    return "test" if value < 10 else ("validation" if value < 20 else "train")


def export_approved_dataset(
    *, include_review_queue: bool = True, progress_callback=None, stop_flag=None
) -> dict[str, Any]:
    repo = try_repository()
    if repo is None:
        raise RuntimeError("MongoDB is required to export the curated dataset")
    DATASET_ROOT.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    offset = 0
    while True:
        batch = repo.list_materials(limit=1000, skip=offset)
        if not batch:
            break
        records.extend(batch)
        offset += len(batch)
        if len(batch) < 1000:
            break

    feedback_by_id: dict[str, list[dict[str, Any]]] = {}
    for item in repo.list_feedback(limit=50000):
        feedback_by_id.setdefault(str(item.get("sample_id")), []).append(item)

    splits: dict[str, list[dict[str, Any]]] = {"train": [], "validation": [], "test": []}
    review_queue: list[dict[str, Any]] = []
    skipped: dict[str, int] = {}
    for record in records:
        sample_id = str(record.get("sample_id") or "")
        quality = record.get("quality") or {}
        image = record.get("image") or {}
        decisions = feedback_by_id.get(sample_id, [])
        accepted = any(item.get("decision") == "accepted" for item in decisions)
        rejected = any(item.get("decision") == "rejected" for item in decisions)
        caption = str(record.get("description") or "").strip()
        local_path = str(image.get("local_path") or image.get("storage_path") or "").strip()
        reason = None
        if rejected:
            reason = "human_rejected"
        elif not accepted:
            reason = "awaiting_human_approval"
        elif not caption:
            reason = "missing_caption"
        elif not local_path or not (PROJECT_ROOT / local_path).is_file():
            reason = "missing_image_file"
        elif quality.get("pair_valid") is False:
            reason = "image_text_pair_marked_invalid"
        if reason:
            skipped[reason] = skipped.get(reason, 0) + 1
            if include_review_queue and not rejected:
                review_queue.append(
                    {
                        "sample_id": sample_id,
                        "source": record.get("source"),
                        "title": record.get("title"),
                        "caption_original": caption,
                        "image_path": local_path,
                        "quality": quality,
                        "source_page_url": record.get("source_page_url"),
                        "license": (record.get("metadata") or {}).get("license"),
                        "review_status": "needs_human_approval",
                    }
                )
            continue

        metadata = record.get("metadata") or {}
        row = {
            "sample_id": sample_id,
            "image": local_path,
            "caption": caption,
            "caption_original": caption,
            "caption_enriched": " ".join(
                part
                for part in [
                    str(record.get("title") or "").strip(),
                    caption,
                    " ".join(str(x) for x in (record.get("keywords") or []) if x),
                ]
                if part
            ),
            "source": record.get("source"),
            "source_id": record.get("source_id"),
            "source_page_url": record.get("source_page_url"),
            "image_url": image.get("original_url"),
            "license": metadata.get("license"),
            "credit": metadata.get("credit"),
            "human_review": "accepted",
            "exported_at_utc": datetime.now(UTC).isoformat(),
        }
        split_key = str(image.get("sha256") or sample_id)
        splits[_split(split_key)].append(row)

    for name, rows in splits.items():
        path = DATASET_ROOT / f"{name}.jsonl"
        path.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\\n" for row in rows), encoding="utf-8"
        )
    if include_review_queue:
        (DATASET_ROOT / "review_queue.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\\n" for row in review_queue),
            encoding="utf-8",
        )
    manifest = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "source_catalogue": "MongoDB materials",
        "approval_rule": "Only records with explicit accepted human feedback are exported",
        "split_rule": "Deterministic sample_id hash: 80/10/10",
        "counts": {name: len(rows) for name, rows in splits.items()},
        "review_queue_count": len(review_queue),
        "skipped": skipped,
        "image_paths_are_relative_to_project_root": True,
        "note": "Unknown licenses remain unknown; verify source terms before redistribution. Predicted CLIP labels are not used as ground-truth captions.",
    }
    (DATASET_ROOT / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {"dataset_dir": str(DATASET_ROOT), **manifest}
