"""Analytics helpers for an individual collection batch and the full catalogue."""

from __future__ import annotations

from typing import Any

from backend.app.core.config import settings
from backend.app.services.mongo_access import try_repository


def classification_analytics_for_query(extra_query: dict[str, Any] | None = None) -> dict[str, Any]:
    repo = try_repository()
    if repo is None:
        return {
            "available": False,
            "reason": "MongoDB unavailable",
            "total": 0,
            "classified": 0,
            "unclassified": 0,
            "classes": {},
            "by_source": {},
        }
    base = dict(extra_query or {})
    classified_query = {
        "$and": [
            base,
            {
                "classification.method": "clip_zero_shot",
                "classification.model_id": settings.clip_model_id,
                "classification.model_version": settings.clip_model_version,
            },
            {
                "$or": [
                    {"classification.status": "completed"},
                    {"classification.status": {"$exists": False}},
                ]
            },
        ]
    }
    total = repo.count_materials(base)
    classified = repo.count_materials(classified_query)
    classes = {
        str(x["_id"]): int(x["count"])
        for x in repo.materials.aggregate(
            [
                {"$match": classified_query},
                {"$group": {"_id": "$classification.top_label", "count": {"$sum": 1}}},
                {"$sort": {"count": -1}},
            ]
        )
    }
    by_source = {
        str(x["_id"]): int(x["count"])
        for x in repo.materials.aggregate(
            [
                {"$match": classified_query},
                {"$group": {"_id": "$source", "count": {"$sum": 1}}},
                {"$sort": {"count": -1}},
            ]
        )
    }
    sample = (
        repo.materials.find_one(
            classified_query,
            {
                "classification.model_id": 1,
                "classification.model_version": 1,
                "classification.classified_at": 1,
            },
        )
        or {}
    )
    cls = sample.get("classification") or {}
    return {
        "available": True,
        "total": total,
        "classified": classified,
        "unclassified": max(0, total - classified),
        "classes": classes,
        "by_source": by_source,
        "model_id": cls.get("model_id"),
        "model_version": cls.get("model_version"),
        "last_classified_at": cls.get("classified_at"),
        "score_note": "Softmax scores are relative to the selected class list, not calibrated probabilities.",
    }
