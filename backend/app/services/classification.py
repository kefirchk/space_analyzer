"""Persistent batch zero-shot CLIP classification for the local catalogue."""

from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import numpy as np
from PIL import Image

from backend.app.core.config import settings
from backend.app.ml.clip_encoder import load_clip_encoder
from backend.app.services.catalog import list_materials, resolve_image_path
from backend.app.services.mongo_access import try_repository

DEFAULT_LABELS = [
    "galaxy",
    "spiral galaxy",
    "elliptical galaxy",
    "nebula",
    "planetary nebula",
    "star",
    "star cluster",
    "planet",
    "moon",
    "asteroid",
    "comet",
    "supernova",
    "black hole",
    "quasar",
    "meteor",
    "aurora",
    "spacecraft",
    "astronaut",
    "telescope",
    "astronomical chart or scientific visualization",
    "artist illustration",
]
_CLASSIFICATION_LOCK = threading.Lock()


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _load_catalogue() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    offset = 0
    while True:
        page = list_materials(limit=500, skip=offset, sort="collected_desc")
        batch = page.get("records") or []
        if not batch:
            break
        records.extend(batch)
        offset += len(batch)
        if offset >= int(page.get("total") or offset):
            break
    return records


def classify_catalog(
    *,
    labels: list[str] | None = None,
    batch_size: int = 4,
    force: bool = False,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    stop_flag: Callable[[], bool] | None = None,
    sample_ids: set[str] | None = None,
) -> dict[str, Any]:
    if not _CLASSIFICATION_LOCK.acquire(blocking=False):
        raise RuntimeError("Классификация уже выполняется. Дождитесь завершения текущего задания.")
    try:
        return _classify_catalog_impl(
            labels=labels,
            batch_size=batch_size,
            force=force,
            progress_callback=progress_callback,
            stop_flag=stop_flag,
            sample_ids=sample_ids,
        )
    finally:
        _CLASSIFICATION_LOCK.release()


def _classify_catalog_impl(
    *,
    labels: list[str] | None,
    batch_size: int,
    force: bool,
    progress_callback: Callable[[dict[str, Any]], None] | None,
    stop_flag: Callable[[], bool] | None,
    sample_ids: set[str] | None,
) -> dict[str, Any]:
    repo = try_repository()
    if repo is None:
        raise RuntimeError("MongoDB is required for catalogue classification")
    labels = [str(x).strip() for x in (labels or DEFAULT_LABELS) if str(x).strip()]
    if not labels:
        raise ValueError("At least one class label is required")
    labels_fingerprint = hashlib.sha256(
        json.dumps(labels, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()[:16]
    encoder = load_clip_encoder(
        model_id=settings.clip_model_id,
        version=settings.clip_model_version,
        artifact_path=settings.clip_artifact_path,
    )
    prompts = [f"An astronomical image of {label}." for label in labels]
    text_vectors = encoder.encode_texts(prompts, batch_size=max(8, batch_size))
    records = _load_catalogue()
    if sample_ids is not None:
        records = [r for r in records if str(r.get("sample_id") or "") in sample_ids]

    processed = skipped = failed = 0
    images: list[Image.Image] = []
    pending: list[dict[str, Any]] = []

    def mark(record: dict[str, Any], status: str, **extra: Any) -> None:
        current = dict(record.get("classification") or {})
        current.update(
            {
                "status": status,
                "model_id": encoder.model_id,
                "model_version": encoder.version,
                "labels_fingerprint": labels_fingerprint,
                "updated_at": _now(),
                **extra,
            }
        )
        repo.update_material(str(record["sample_id"]), {"classification": current})
        record["classification"] = current

    def flush() -> None:
        nonlocal processed, failed, images, pending
        if not images:
            return
        try:
            vectors = encoder.encode_images(images, batch_size=batch_size)
            for record, vector in zip(pending, vectors):
                similarities = (text_vectors @ vector).astype(np.float64)
                shifted = similarities - similarities.max()
                probs = np.exp(shifted) / np.exp(shifted).sum()
                order = np.argsort(probs)[::-1][:5]
                results = [
                    {
                        "label": labels[int(i)],
                        "score": float(probs[int(i)]),
                        "similarity": float(similarities[int(i)]),
                    }
                    for i in order
                ]
                mark(
                    record,
                    "completed",
                    method="clip_zero_shot",
                    labels=labels,
                    top_label=results[0]["label"],
                    top_score=results[0]["score"],
                    results=results,
                    classified_at=_now(),
                    error=None,
                    score_semantics="relative_softmax_not_calibrated_probability",
                )
                processed += 1
        except Exception as exc:
            for record in pending:
                mark(record, "failed", error=f"{type(exc).__name__}: {exc}", failed_at=_now())
                failed += 1
        finally:
            images, pending = [], []

    total = len(records)
    for index, record in enumerate(records):
        if stop_flag and stop_flag():
            break
        sample_id = str(record.get("sample_id") or "")
        if not sample_id:
            skipped += 1
            continue
        old = record.get("classification") or {}
        current_result = (
            old.get("model_id") == encoder.model_id
            and old.get("model_version") == encoder.version
            and old.get("labels_fingerprint") == labels_fingerprint
            and old.get("status", "completed") == "completed"
        )
        if not force and current_result:
            skipped += 1
            continue
        # Any stale `processing` status is safe to retry: this job owns the record now.
        mark(record, "processing", started_at=_now(), error=None)
        path = resolve_image_path(record)
        if path is None:
            mark(record, "failed", error="Локальный файл изображения не найден", failed_at=_now())
            failed += 1
            continue
        try:
            with Image.open(path) as image:
                image.load()
                if image.width * image.height > 40_000_000:
                    raise ValueError("Изображение превышает допустимый размер 40 Мп")
                images.append(image.convert("RGB").copy())
                pending.append(record)
        except Exception as exc:
            mark(record, "failed", error=f"{type(exc).__name__}: {exc}", failed_at=_now())
            failed += 1
            continue
        if len(images) >= max(1, batch_size):
            flush()
        if progress_callback and (index % 10 == 0 or index + 1 == total):
            progress_callback(
                {
                    "stage": "zero_shot_classification",
                    "processed": processed,
                    "skipped": skipped,
                    "failed": failed,
                    "total": total,
                }
            )
    flush()
    return {
        "processed": processed,
        "skipped": skipped,
        "failed": failed,
        "total": total,
        "model_id": encoder.model_id,
        "model_version": encoder.version,
        "labels_fingerprint": labels_fingerprint,
        "labels": labels,
        "interrupted": bool(stop_flag and stop_flag()),
    }
