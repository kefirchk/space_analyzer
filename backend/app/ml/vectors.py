"""Vector helpers for CLIP embeddings. NumPy is the default similarity backend."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def l2_normalize(matrix: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    vectors = np.asarray(matrix, dtype=np.float32)
    if vectors.ndim == 1:
        vectors = vectors.reshape(1, -1)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norms, eps)


def cosine_similarity(query: Sequence[float] | np.ndarray, matrix: np.ndarray) -> np.ndarray:
    query_vec = l2_normalize(np.asarray(query, dtype=np.float32))
    catalog = l2_normalize(np.asarray(matrix, dtype=np.float32))
    return (catalog @ query_vec.T).ravel()


def top_k_indices(scores: np.ndarray, k: int) -> np.ndarray:
    if scores.size == 0:
        return np.array([], dtype=np.int64)
    k = max(1, min(int(k), scores.size))
    if k == scores.size:
        return np.argsort(-scores)
    part = np.argpartition(-scores, kth=k - 1)[:k]
    return part[np.argsort(-scores[part])]
