from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, UnidentifiedImageError

from backend.app.core.config import PROJECT_ROOT, settings
from backend.app.ml.clip_encoder import load_clip_encoder
from backend.app.ml.vectors import cosine_similarity, top_k_indices
from backend.app.services.catalog import get_material
from backend.app.services.mongo_access import try_repository


class SearchError(RuntimeError):
    pass


def _active_model() -> dict[str, Any]:
    repo = try_repository()
    active = repo.get_active_model() if repo is not None else None
    if active:
        return active
    return {
        "model_name": settings.clip_model_id,
        "version": settings.clip_model_version,
        "artifact_path": settings.clip_artifact_path,
    }


def _load_active_encoder():
    active = _active_model()
    model_id = str(active.get("model_name") or settings.clip_model_id)
    version = str(active.get("version") or settings.clip_model_version)
    artifact = active.get("artifact_path") or None
    if artifact and not Path(str(artifact)).is_absolute():
        artifact = str((PROJECT_ROOT / str(artifact)).resolve())
    if not artifact and version == settings.clip_model_version:
        artifact = settings.clip_artifact_path
    return active, load_clip_encoder(model_id=model_id, version=version, artifact_path=artifact)


def _load_gallery(modality: str, model_id: str, model_version: str) -> tuple[list[str], np.ndarray]:
    repo = try_repository()
    if repo is None:
        raise SearchError("MongoDB is required for semantic search")
    docs = repo.list_embeddings(model_name=model_id, model_version=model_version, modality=modality)
    ids, vectors = [], []
    for doc in docs:
        vector = doc.get("vector")
        if vector is None:
            continue
        ids.append(str(doc["sample_id"]))
        vectors.append(np.asarray(vector, dtype=np.float32))
    if not vectors:
        raise SearchError(
            f"No {modality} embeddings found for model {model_id}:{model_version}. Run scripts/build_embeddings.py first."
        )
    return ids, np.stack(vectors, axis=0)


def _pack_results(ids: list[str], scores: np.ndarray, k: int) -> list[dict[str, Any]]:
    results = []
    for index in top_k_indices(scores, k):
        sample_id = ids[int(index)]
        material = get_material(sample_id) or {"sample_id": sample_id}
        results.append(
            {
                "sample_id": sample_id,
                "score": float(scores[int(index)]),
                "title": material.get("title"),
                "description": material.get("description"),
                "source": material.get("source"),
                "date": material.get("date"),
                "image": material.get("image"),
                "source_page_url": material.get("source_page_url"),
                "material": material,
            }
        )
    return results


def search_text(query: str, *, k: int = 8) -> dict[str, Any]:
    if not query.strip():
        raise ValueError("Text query must not be empty")
    active, encoder = _load_active_encoder()
    query_vec = encoder.encode_texts([query.strip()])[0]
    ids, gallery = _load_gallery("image", encoder.model_id, encoder.version)
    scores = cosine_similarity(query_vec, gallery)
    return {
        "direction": "text_to_image",
        "query": query.strip(),
        "model_id": encoder.model_id,
        "model_version": encoder.version,
        "results": _pack_results(ids, scores, k),
    }


def search_image_bytes(content: bytes, *, k: int = 8) -> dict[str, Any]:
    if not content:
        raise ValueError("Uploaded image is empty")
    active, encoder = _load_active_encoder()
    try:
        with Image.open(BytesIO(content)) as image:
            image.load()
            if image.width * image.height > 40_000_000:
                raise ValueError("Image is too large (over 40 megapixels)")
            query_vec = encoder.encode_images([image.convert("RGB")])[0]
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("Uploaded file is not a valid image") from exc
    # Image-to-image similarity must compare image embeddings, not text embeddings.
    ids, gallery = _load_gallery("image", encoder.model_id, encoder.version)
    scores = cosine_similarity(query_vec, gallery)
    return {
        "direction": "image_to_image",
        "model_id": encoder.model_id,
        "model_version": encoder.version,
        "results": _pack_results(ids, scores, k),
    }


def search_similar(sample_id: str, *, k: int = 8) -> dict[str, Any]:
    active, encoder = _load_active_encoder()
    repo = try_repository()
    if repo is None:
        raise SearchError("MongoDB is required for similar-image search")
    docs = repo.get_embeddings(sample_id, model_name=encoder.model_id)
    image_doc = next(
        (
            doc
            for doc in docs
            if doc.get("modality") == "image" and doc.get("model_version") == encoder.version
        ),
        None,
    )
    if image_doc is None or not image_doc.get("vector"):
        raise SearchError(
            "No image embedding for this material and active model. Rebuild embeddings first."
        )
    ids, gallery = _load_gallery("image", encoder.model_id, encoder.version)
    scores = cosine_similarity(np.asarray(image_doc["vector"], dtype=np.float32), gallery)
    packed = [item for item in _pack_results(ids, scores, k + 1) if item["sample_id"] != sample_id][
        :k
    ]
    return {
        "direction": "image_to_image",
        "sample_id": sample_id,
        "model_id": encoder.model_id,
        "model_version": encoder.version,
        "results": packed,
    }


def classify_image_bytes(
    content: bytes, labels: list[str] | None = None, *, top_k: int = 5
) -> dict[str, Any]:
    if not content:
        raise ValueError("Uploaded image is empty")
    labels = labels or [
        "galaxy",
        "nebula",
        "star cluster",
        "planet",
        "moon",
        "asteroid",
        "comet",
        "supernova",
        "spacecraft",
        "star",
    ]
    labels = [str(label).strip() for label in labels if str(label).strip()]
    if not labels:
        raise ValueError("At least one class label is required")
    active, encoder = _load_active_encoder()
    try:
        with Image.open(BytesIO(content)) as image:
            image.load()
            if image.width * image.height > 40_000_000:
                raise ValueError("Image is too large (over 40 megapixels)")
            image = image.convert("RGB")
            image_vector = encoder.encode_images([image])[0]
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("Uploaded file is not a valid image") from exc
    prompts = [f"An astronomical image of {label}." for label in labels]
    text_vectors = encoder.encode_texts(prompts)
    scores = (text_vectors @ image_vector).astype(np.float64)
    shifted = scores - scores.max()
    probabilities = np.exp(shifted) / np.exp(shifted).sum()
    order = np.argsort(probabilities)[::-1][: max(1, min(top_k, len(labels)))]
    return {
        "model_id": encoder.model_id,
        "model_version": encoder.version,
        "warning": "Scores are relative to the supplied class list, not calibrated probabilities.",
        "results": [
            {
                "label": labels[int(i)],
                "score": float(probabilities[int(i)]),
                "similarity": float(scores[int(i)]),
            }
            for i in order
        ],
    }
