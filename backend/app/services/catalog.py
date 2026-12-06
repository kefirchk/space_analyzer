from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from backend.app.core.config import PROJECT_ROOT
from backend.app.core.serialize import public_material
from backend.app.services.mongo_access import try_repository

SAMPLES_PATH = PROJECT_ROOT / "data" / "processed" / "space_samples.json"


def _json_records() -> list[dict[str, Any]]:
    if not SAMPLES_PATH.is_file():
        return []
    try:
        payload = json.loads(SAMPLES_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    return list(payload.get("records") or [])


def list_materials(
    *,
    source: str | None = None,
    category: str | None = None,
    status: str | None = None,
    query: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    limit: int = 50,
    skip: int = 0,
    sort: str = "date_desc",
) -> dict[str, Any]:
    repo = try_repository()
    if repo is not None:
        mongo_query: dict[str, Any] = {}
        if source:
            mongo_query["source"] = source
        if category:
            mongo_query["$or"] = [
                {"category": category},
                {"quality.theme": category},
                {"metadata.category": category},
            ]
        if status:
            mongo_query["quality.status"] = status
        if date_from or date_to:
            date_filter: dict[str, Any] = {}
            if date_from:
                date_filter["$gte"] = date_from
            if date_to:
                date_filter["$lte"] = date_to
            mongo_query["date"] = date_filter
        if query and query.strip():
            records = [
                public_material(doc) for doc in repo.search_materials(query.strip(), limit=limit)
            ]
            records = [item for item in records if item]
            total = len(records)
        else:
            total = repo.count_materials(mongo_query)
            records = [
                public_material(doc)
                for doc in repo.list_materials(mongo_query, limit=limit, skip=skip)
            ]
            records = [item for item in records if item]
        return {"total": total, "count": len(records), "records": records, "backend": "mongodb"}

    records = _json_records()
    if source:
        records = [item for item in records if item.get("source") == source]
    if category:
        records = [
            item
            for item in records
            if category
            in {
                item.get("category"),
                (item.get("quality") or {}).get("theme"),
                (item.get("metadata") or {}).get("category"),
            }
        ]
    if status:
        records = [item for item in records if (item.get("quality") or {}).get("status") == status]
    if query and query.strip():
        needle = query.strip().lower()
        records = [
            item
            for item in records
            if needle in str(item.get("title") or "").lower()
            or needle in str(item.get("description") or "").lower()
        ]
    if date_from:
        records = [item for item in records if str(item.get("date") or "") >= date_from]
    if date_to:
        records = [item for item in records if str(item.get("date") or "") <= date_to]
    reverse = sort != "date_asc"
    sort_key = "collected_at_utc" if sort in {"collected_desc", "collected_asc"} else "date"
    if sort == "collected_asc":
        reverse = False
    records = sorted(
        records, key=lambda item: str(item.get(sort_key) or item.get("date") or ""), reverse=reverse
    )
    total = len(records)
    sliced = records[skip : skip + limit]
    return {"total": total, "count": len(sliced), "records": sliced, "backend": "json"}


def get_material(sample_id: str) -> dict[str, Any] | None:
    repo = try_repository()
    if repo is not None:
        return public_material(repo.get_material(sample_id))
    for record in _json_records():
        if record.get("sample_id") == sample_id:
            return record
    return None


def resolve_image_path(record: dict[str, Any]) -> Path | None:
    image = record.get("image") or {}
    for key in ("storage_path", "local_path"):
        value = image.get(key)
        if not value:
            continue
        path = Path(value)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        if path.is_file():
            return path
    return None


def system_stats() -> dict[str, Any]:
    from backend.app.services.mongo_access import mongo_status

    repo = try_repository()
    json_records = _json_records()
    if repo is not None:
        materials = repo.count_materials()
        embeddings = repo.count_embeddings()
        sources = repo.source_counts()
        active = public_material(repo.get_active_model())
        processed = repo.count_materials({"quality.image_valid": True})
    else:
        materials = len(json_records)
        embeddings = 0
        sources: dict[str, int] = {}
        for record in json_records:
            sources[str(record.get("source") or "unknown")] = (
                sources.get(str(record.get("source") or "unknown"), 0) + 1
            )
        active = None
        processed = sum(
            1 for item in json_records if (item.get("quality") or {}).get("image_valid", True)
        )
    return {
        "materials": materials,
        "processed_images": processed,
        "embeddings": embeddings,
        "sources": sources,
        "active_model": active,
        "mongodb": mongo_status(),
        "samples_file_exists": SAMPLES_PATH.is_file(),
    }
