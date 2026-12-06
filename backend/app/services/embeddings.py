from __future__ import annotations

from collections.abc import Callable
from typing import Any

from backend.app.core.config import PROJECT_ROOT, settings
from backend.app.core.logging_setup import configure_logging
from backend.app.ml.clip_encoder import load_clip_encoder
from backend.app.services.catalog import list_materials, resolve_image_path
from backend.app.services.mongo_access import try_repository

logger = configure_logging("space_analyzer.embeddings")


def compute_embeddings(
    *,
    model_id: str | None = None,
    model_version: str = "pretrained",
    artifact_path: str | None = None,
    batch_size: int = 8,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    stop_flag: Callable[[], bool] | None = None,
    activate: bool = True,
    sample_ids: set[str] | None = None,
) -> dict[str, Any]:
    repo = try_repository()
    if repo is None:
        raise RuntimeError("MongoDB is required to store embeddings")
    encoder = load_clip_encoder(
        model_id=model_id or settings.clip_model_id,
        version=model_version,
        artifact_path=artifact_path,
    )
    records: list[dict[str, Any]] = []
    offset = 0
    while True:
        page = list_materials(limit=1000, skip=offset)
        batch = list(page.get("records") or [])
        if not batch:
            break
        records.extend(batch)
        offset += len(batch)
        if len(records) >= int(page.get("total") or 0):
            break
    encoded = 0
    skipped = 0
    image_existing = {
        str(item.get("sample_id"))
        for item in repo.list_embeddings(
            model_name=encoder.model_id,
            model_version=encoder.version,
            modality="image",
            limit=50000,
        )
    }
    text_existing = {
        str(item.get("sample_id"))
        for item in repo.list_embeddings(
            model_name=encoder.model_id, model_version=encoder.version, modality="text", limit=50000
        )
    }
    existing = image_existing & text_existing
    batch_records: list[dict[str, Any]] = []
    batch_images = []
    texts = []

    def flush() -> None:
        nonlocal encoded, skipped, batch_records, batch_images, texts
        if not batch_records:
            return
        image_vectors = encoder.encode_images(batch_images, batch_size=batch_size)
        text_vectors = encoder.encode_texts(texts, batch_size=max(8, batch_size))
        for record, image_vec, text_vec in zip(batch_records, image_vectors, text_vectors):
            sample_id = str(record["sample_id"])
            repo.upsert_embedding(
                sample_id=sample_id,
                model_name=encoder.model_id,
                model_version=encoder.version,
                modality="image",
                vector=image_vec.tolist(),
            )
            repo.upsert_embedding(
                sample_id=sample_id,
                model_name=encoder.model_id,
                model_version=encoder.version,
                modality="text",
                vector=text_vec.tolist(),
            )
            encoded += 1
            existing.add(sample_id)
        batch_records, batch_images, texts = [], [], []

    from PIL import Image

    for index, record in enumerate(records):
        if stop_flag and stop_flag():
            break
        if progress_callback and index % 4 == 0:
            progress_callback({"processed": index, "total": len(records), "encoded": encoded})
        sample_id = str(record.get("sample_id") or "")
        if sample_ids is not None and sample_id not in sample_ids:
            continue
        if sample_id in existing:
            skipped += 1
            continue
        path = resolve_image_path(record)
        text = str(record.get("description") or record.get("title") or "")
        if path is None or not text:
            skipped += 1
            continue
        try:
            with Image.open(path) as image:
                batch_images.append(image.convert("RGB").copy())
            texts.append(text)
            batch_records.append(record)
        except OSError:
            skipped += 1
            continue
        if len(batch_records) >= batch_size:
            flush()
    flush()
    repo.upsert_model_version(
        model_name=encoder.model_id,
        version=encoder.version,
        status="registered",
        artifact_path=str(artifact_path) if artifact_path else None,
        config={"device": encoder.device},
        notes="CLIP embeddings generated from catalog materials",
    )
    if activate and encoded > 0:
        repo.set_active_model(encoder.model_id, encoder.version)
    return {
        "encoded": encoded,
        "skipped": skipped,
        "model_id": encoder.model_id,
        "model_version": encoder.version,
        "device": encoder.device,
        "project_root": str(PROJECT_ROOT),
    }
