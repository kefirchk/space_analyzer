"""Retrieval metrics for CLIP experiments: Recall@K and MRR."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from backend.app.ml.vectors import cosine_similarity, l2_normalize


def recall_at_k(ranks: Sequence[int], k: int) -> float:
    if not ranks:
        return 0.0
    return float(sum(1 for rank in ranks if 1 <= rank <= k) / len(ranks))


def mean_reciprocal_rank(ranks: Sequence[int]) -> float:
    if not ranks:
        return 0.0
    return float(sum(1.0 / rank for rank in ranks if rank >= 1) / len(ranks))


def ranks_from_similarity(query_matrix: np.ndarray, gallery_matrix: np.ndarray) -> list[int]:
    """Assume row i of the query should retrieve gallery row i (paired evaluation)."""
    queries = l2_normalize(query_matrix)
    gallery = l2_normalize(gallery_matrix)
    scores = queries @ gallery.T
    ranks: list[int] = []
    for index, row in enumerate(scores):
        order = np.argsort(-row)
        position = int(np.where(order == index)[0][0]) + 1
        ranks.append(position)
    return ranks


def retrieval_report(
    image_vectors: np.ndarray, text_vectors: np.ndarray, ks: Sequence[int] = (1, 5)
) -> dict[str, float]:
    text_to_image_ranks = ranks_from_similarity(text_vectors, image_vectors)
    image_to_text_ranks = ranks_from_similarity(image_vectors, text_vectors)
    report: dict[str, float] = {}
    for k in ks:
        report[f"text_to_image_recall@{k}"] = recall_at_k(text_to_image_ranks, k)
        report[f"image_to_text_recall@{k}"] = recall_at_k(image_to_text_ranks, k)
    report["text_to_image_mrr"] = mean_reciprocal_rank(text_to_image_ranks)
    report["image_to_text_mrr"] = mean_reciprocal_rank(image_to_text_ranks)
    report["n_pairs"] = float(len(text_to_image_ranks))
    return report


# cosine_similarity re-export keeps call sites stable
__all__ = [
    "cosine_similarity",
    "recall_at_k",
    "mean_reciprocal_rank",
    "ranks_from_similarity",
    "retrieval_report",
]
