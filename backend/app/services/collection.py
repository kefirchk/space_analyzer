from __future__ import annotations

import os
import uuid
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from backend.app.collectors.common import write_json
from backend.app.collectors.esa_hubble import ESAHubbleCollector
from backend.app.collectors.nasa_sources import DEFAULT_KEYWORDS, NASACollector
from backend.app.collectors.rss_atom import collect_feed
from backend.app.core.config import PROJECT_ROOT
from backend.app.core.logging_setup import configure_logging
from backend.app.database.file_storage import LocalImageStorage
from backend.app.normalization.quality import add_exact_duplicate_flags, assess_record
from backend.app.services.mongo_access import try_repository

logger = configure_logging("space_analyzer.collect")

SAMPLES_PATH = PROJECT_ROOT / "data" / "processed" / "space_samples.json"


def _existing_ids() -> set[str]:
    ids: set[str] = set()
    repo = try_repository()
    if repo is not None:
        offset = 0
        while True:
            page = repo.list_materials(limit=1000, skip=offset)
            for doc in page:
                if doc.get("sample_id"):
                    ids.add(str(doc["sample_id"]))
            if len(page) < 1000:
                break
            offset += len(page)
        return ids
    if SAMPLES_PATH.is_file():
        import json

        payload = json.loads(SAMPLES_PATH.read_text(encoding="utf-8"))
        for record in payload.get("records", []):
            if record.get("sample_id"):
                ids.add(str(record["sample_id"]))
    return ids


def collect_sources(
    *,
    library_count: int = 10,
    apod_count: int = 8,
    esa_count: int = 8,
    skip_library: bool = False,
    skip_apod: bool = False,
    skip_esa: bool = False,
    page_size: int = 10,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    stop_flag: Callable[[], bool] | None = None,
    configured_sources: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    nasa = NASACollector(PROJECT_ROOT)
    esa = ESAHubbleCollector(PROJECT_ROOT)
    errors: list[dict[str, str]] = []
    records: list[dict[str, Any]] = []
    actual: Counter[str] = Counter()
    before = _existing_ids()

    def notify(stage: str, extra: dict[str, Any] | None = None) -> None:
        if progress_callback:
            progress_callback({"stage": stage, **(extra or {})})

    def run(name: str, action) -> list[dict[str, Any]]:
        if stop_flag and stop_flag():
            return []
        notify("collecting", {"source": name})
        try:
            collected = action()
            logger.info("%s collected %s records", name, len(collected))
            return collected
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            logger.exception("Source %s failed", name)
            errors.append({"source": name, "error": message})
            return []

    if not skip_library and library_count > 0:
        keywords = tuple(
            item.strip()
            for item in os.getenv("NASA_SEARCH_KEYWORDS", ",".join(DEFAULT_KEYWORDS)).split(",")
            if item.strip()
        )
        result = run(
            "nasa_image_library",
            lambda: nasa.collect_library(
                keywords=keywords,
                per_keyword=max(10, library_count),
                target=library_count,
                exclude_sample_ids=before,
            ),
        )
        records.extend(result)
        actual["nasa_image_library"] = len(result)

    if not skip_apod and apod_count > 0:
        result = run(
            "nasa_apod", lambda: nasa.collect_apod(limit=apod_count, exclude_sample_ids=before)
        )
        records.extend(result)
        actual["nasa_apod"] = len(result)

    if not skip_esa and esa_count > 0:
        esa_keywords = tuple(
            item.strip()
            for item in os.getenv("ESA_SEARCH_KEYWORDS", "galaxy,nebula,star cluster").split(",")
            if item.strip()
        )
        result = run(
            "esa_hubble",
            lambda: esa.collect(
                keywords=esa_keywords,
                target=esa_count,
                per_keyword=max(10, esa_count),
                exclude_sample_ids=before,
            ),
        )
        records.extend(result)
        actual["esa_hubble"] = len(result)

    # User-added RSS/Atom feeds use the same normalized storage pipeline.
    for source in configured_sources or []:
        if source.get("type") != "rss_atom" or not source.get("enabled"):
            continue
        limit = max(0, min(1000, int(source.get("limit", 0))))
        if not limit or (stop_flag and stop_flag()):
            continue
        result = run(
            source.get("name", source["id"]),
            lambda src=source, n=limit: collect_feed(
                PROJECT_ROOT, src, n, exclude_sample_ids=before
            ),
        )
        records.extend(result)
        actual[source["id"]] = len(result)

    collected_at = datetime.now(UTC).isoformat()
    collection_batch_id = uuid.uuid4().hex
    for record in records:
        record.setdefault("collected_at_utc", collected_at)
        if str(record.get("sample_id") or "") not in before:
            record["collection_batch_id"] = collection_batch_id

    duplicate_groups = add_exact_duplicate_flags(records)
    issues = []
    for record in records:
        record_issues = assess_record(record, PROJECT_ROOT)
        issues.append(
            {
                "sample_id": record.get("sample_id"),
                "source": record.get("source"),
                "issues": record_issues,
            }
        )

    payload = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "project": "space_analyzer",
        "schema_version": "1.0",
        "targets": {
            "nasa_image_library": 0 if skip_library else library_count,
            "nasa_apod": 0 if skip_apod else apod_count,
            "esa_hubble": 0 if skip_esa else esa_count,
            **{
                x["id"]: int(x.get("limit", 0)) if x.get("enabled") else 0
                for x in (configured_sources or [])
                if x.get("type") == "rss_atom"
            },
        },
        "actual": {**dict(actual), "total": len(records)},
        "collection_errors": errors,
        "records": records,
    }
    # Keep a cumulative local catalogue; each run adds or refreshes records by stable sample_id.
    import json

    previous_records: dict[str, dict[str, Any]] = {}
    if SAMPLES_PATH.is_file():
        try:
            previous_payload = json.loads(SAMPLES_PATH.read_text(encoding="utf-8"))
            previous_records = {
                str(item.get("sample_id")): item
                for item in previous_payload.get("records", [])
                if item.get("sample_id")
            }
        except (OSError, json.JSONDecodeError, TypeError):
            logger.warning(
                "Could not read previous local catalogue; starting a fresh JSON catalogue"
            )
    for record in records:
        key = str(record.get("sample_id") or "")
        if key:
            previous_records[key] = {**previous_records.get(key, {}), **record}
    cumulative_records = sorted(
        previous_records.values(),
        key=lambda item: str(item.get("collected_at_utc") or ""),
        reverse=True,
    )
    payload["records"] = cumulative_records
    payload["catalog_total"] = len(cumulative_records)
    write_json(SAMPLES_PATH, payload)
    write_json(
        PROJECT_ROOT / "data/processed/quality_report.json",
        {
            "generated_at_utc": payload["generated_at_utc"],
            "record_count": len(records),
            "source_counts": dict(Counter(record.get("source", "unknown") for record in records)),
            "duplicate_sha256_groups": duplicate_groups,
            "records_with_quality_flags": sum(bool(item["issues"]) for item in issues),
            "collection_errors": errors,
            "records": issues,
        },
    )

    new_ids = [
        record.get("sample_id") for record in records if record.get("sample_id") not in before
    ]
    existing_ids = [
        record.get("sample_id") for record in records if record.get("sample_id") in before
    ]
    synced = _sync_to_mongo(records)
    post_processing = None
    if new_ids and synced.get("ok"):
        notify(
            "post_collection_processing",
            {"new": len(new_ids), "stage": "quality_embeddings_classification"},
        )
        try:
            from backend.app.services.post_collection import process_new_materials

            post_processing = process_new_materials(
                sample_ids=[str(value) for value in new_ids if value],
                progress_callback=progress_callback,
                stop_flag=stop_flag,
            )
        except Exception as exc:
            logger.exception("Automatic post-collection processing failed")
            post_processing = {"errors": [f"{type(exc).__name__}: {exc}"]}
    batch_analytics = None
    if new_ids and synced.get("ok"):
        try:
            from backend.app.services.batch_analytics import classification_analytics_for_query

            batch_analytics = classification_analytics_for_query(
                {"collection_batch_id": collection_batch_id}
            )
        except Exception as exc:
            logger.exception("Could not build collection batch analytics")
            batch_analytics = {"available": False, "reason": f"{type(exc).__name__}: {exc}"}
    notify(
        "done",
        {
            "new": len(new_ids),
            "existing": len(existing_ids),
            "collection_batch_id": collection_batch_id,
        },
    )
    return {
        "collection_batch_id": collection_batch_id,
        "batch_analytics": batch_analytics,
        "new_count": len(new_ids),
        "new_sample_ids": new_ids[:100],
        "existing_count": len(existing_ids),
        "errors": errors,
        "actual": payload["actual"],
        "targets": payload["targets"],
        "mongo_sync": synced,
        "post_processing": post_processing,
        "samples_path": SAMPLES_PATH.as_posix(),
    }


def _sync_to_mongo(records: list[dict[str, Any]]) -> dict[str, Any]:
    repo = try_repository()
    if repo is None:
        return {"ok": False, "reason": "MongoDB unavailable"}
    storage = LocalImageStorage(PROJECT_ROOT)
    stored = 0
    skipped = 0
    for record in records:
        try:
            image = record.get("image") or {}
            local_path = image.get("local_path")
            if local_path:
                stored_file = storage.store(
                    local_path,
                    expected_sha256=image.get("sha256"),
                    image_format=image.get("format"),
                )
                record = {
                    **record,
                    "image": {
                        **image,
                        "storage_path": stored_file["path"],
                        "sha256": stored_file["sha256"],
                    },
                }
            repo.upsert_raw_material(
                source=str(record.get("source")),
                source_id=str(record.get("source_id")),
                payload_type="normalized_snapshot",
                payload=record,
                source_page_url=record.get("source_page_url"),
            )
            repo.upsert_material(record)
            stored += 1
        except Exception as exc:
            logger.warning("Could not sync %s: %s", record.get("sample_id"), exc)
            skipped += 1
    return {"ok": True, "stored": stored, "skipped": skipped}
