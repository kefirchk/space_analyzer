"""Evaluate a CLIP encoder on a held-out jsonl split. Test data is never used for training."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from backend.app.ml.clip_encoder import ClipEncoder
from backend.app.ml.metrics import retrieval_report


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def encode_split(
    encoder: ClipEncoder, records: list[dict[str, Any]], dataset_dir: Path, batch_size: int = 8
) -> dict[str, Any]:
    images = []
    texts = []
    kept = []
    for record in records:
        relative = record.get("local_path")
        caption = str(
            record.get("clip_text") or record.get("caption") or record.get("description") or ""
        )
        if not relative or not caption:
            continue
        path = dataset_dir / str(relative)
        if not path.is_file():
            continue
        try:
            with Image.open(path) as image:
                images.append(image.convert("RGB").copy())
            texts.append(caption)
            kept.append(record)
        except OSError:
            continue
    if not images:
        raise FileNotFoundError("No readable image/text pairs found in the evaluation split")
    image_vectors = encoder.encode_images(images, batch_size=batch_size)
    text_vectors = encoder.encode_texts(texts, batch_size=max(8, batch_size))
    return {
        "records": kept,
        "image_vectors": image_vectors,
        "text_vectors": text_vectors,
        "n": len(kept),
    }


def evaluate_split(
    encoder: ClipEncoder, split_path: Path, dataset_dir: Path | None = None, batch_size: int = 8
) -> dict[str, Any]:
    dataset_dir = dataset_dir or split_path.parent
    records = load_jsonl(split_path)
    encoded = encode_split(encoder, records, dataset_dir, batch_size=batch_size)
    metrics = retrieval_report(encoded["image_vectors"], encoded["text_vectors"], ks=(1, 5))
    return {
        "split_path": split_path.as_posix(),
        "model_id": encoder.model_id,
        "model_version": encoder.version,
        "device": encoder.device,
        "metrics": metrics,
        "n_evaluated": encoded["n"],
        "n_listed": len(records),
    }


def pairwise_numpy_evaluate(
    image_vectors: np.ndarray, text_vectors: np.ndarray
) -> dict[str, float]:
    return retrieval_report(image_vectors, text_vectors, ks=(1, 5))
