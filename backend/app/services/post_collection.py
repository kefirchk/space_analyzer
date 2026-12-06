"""Automatic processing for newly collected catalogue materials."""

from __future__ import annotations

from typing import Any

from backend.app.core.config import PROJECT_ROOT
from backend.app.core.logging_setup import configure_logging
from backend.app.normalization.quality import enrich_quality
from backend.app.services.mongo_access import try_repository

logger = configure_logging("space_analyzer.post_collection")


def process_new_materials(
    *, sample_ids: list[str], progress_callback=None, stop_flag=None
) -> dict[str, Any]:
    ids = {str(value) for value in sample_ids if value}
    repo = try_repository()
    if not ids:
        return {
            "requested": 0,
            "quality_updated": 0,
            "embeddings": None,
            "classification": None,
            "errors": [],
        }
    if repo is None:
        return {
            "requested": len(ids),
            "quality_updated": 0,
            "embeddings": None,
            "classification": None,
            "errors": ["MongoDB unavailable"],
        }
    errors: list[str] = []
    quality_updated = 0
    for index, sample_id in enumerate(sorted(ids)):
        if stop_flag and stop_flag():
            break
        try:
            record = repo.get_material(sample_id)
            if not record:
                continue
            enriched = enrich_quality(record, PROJECT_ROOT)
            repo.update_material(
                sample_id,
                {
                    "quality": enriched.get("quality", {}),
                    "category": enriched.get("category"),
                    "metadata.training_candidate": bool(
                        enriched.get("quality", {}).get("status") == "pre_approved"
                        and enriched.get("quality", {}).get("pair_valid") is True
                    ),
                },
            )
            quality_updated += 1
        except Exception as exc:
            errors.append(f"quality {sample_id}: {type(exc).__name__}: {exc}")
            logger.exception("Quality processing failed for %s", sample_id)

    embeddings_result = None
    if not (stop_flag and stop_flag()):
        try:
            from backend.app.services.embeddings import compute_embeddings

            embeddings_result = compute_embeddings(
                batch_size=2,
                activate=False,
                sample_ids=ids,
                model_version=__import__(
                    "backend.app.core.config", fromlist=["settings"]
                ).settings.clip_model_version,
                artifact_path=__import__(
                    "backend.app.core.config", fromlist=["settings"]
                ).settings.clip_artifact_path,
            )
        except Exception as exc:
            errors.append(f"embeddings: {type(exc).__name__}: {exc}")
            logger.exception("Embedding generation failed for new materials")

    classification_result = None
    if not (stop_flag and stop_flag()):
        try:
            from backend.app.services.classification import classify_catalog

            classification_result = classify_catalog(
                batch_size=2,
                sample_ids=ids,
            )
        except Exception as exc:
            errors.append(f"classification: {type(exc).__name__}: {exc}")
            logger.exception("Classification failed for new materials")

    return {
        "requested": len(ids),
        "quality_updated": quality_updated,
        "embeddings": embeddings_result,
        "classification": classification_result,
        "errors": errors,
        "cancelled": bool(stop_flag and stop_flag()),
    }
