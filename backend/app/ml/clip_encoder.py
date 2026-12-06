"""CLIP ViT-B/32 encoder with CPU fallback and safe Transformers output handling."""

from __future__ import annotations

import threading
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from PIL import Image, UnidentifiedImageError

from backend.app.core.config import settings
from backend.app.ml.device import resolve_device
from backend.app.ml.vectors import l2_normalize

DEFAULT_MODEL_ID = "openai/clip-vit-base-patch32"


def _project_clip_output(output: Any, projection: Any, modality: str, torch: Any) -> Any:
    """Normalize Transformers CLIP outputs across tensor/ModelOutput API versions.

    The active encoder uses the vision/text towers directly, but this helper is
    retained for compatibility with callers and tests using get_*_features().
    """
    projected_name = "image_embeds" if modality == "image" else "text_embeds"
    projected = getattr(output, projected_name, None)
    if projected is not None:
        features = projected
    elif isinstance(output, torch.Tensor):
        features = output
    else:
        pooled = getattr(output, "pooler_output", None)
        if pooled is None:
            raise ValueError(f"CLIP {modality} output has no projected embeddings or pooler_output")
        features = projection(pooled)
    return torch.nn.functional.normalize(features, p=2, dim=-1)


class ClipBackend(Protocol):
    model_id: str
    version: str
    device: str

    def encode_images(self, images: list[Image.Image]) -> np.ndarray: ...
    def encode_texts(self, texts: list[str]) -> np.ndarray: ...


class TransformersClipBackend:
    def __init__(
        self, model_id: str, version: str, device: str, model: Any, processor: Any
    ) -> None:
        self.model_id = model_id
        self.version = version
        self.device = device
        self.model = model
        self.processor = processor

    def encode_images(self, images: list[Image.Image]) -> np.ndarray:
        import torch

        rgb = [image.convert("RGB") for image in images]
        inputs = self.processor(images=rgb, return_tensors="pt", padding=True)
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with torch.no_grad():
            # Call the vision tower directly. get_image_features() changed its
            # return contract across Transformers versions and may already
            # return projected 512-d features wrapped in ModelOutput.
            vision_outputs = self.model.vision_model(pixel_values=inputs["pixel_values"])
            pooled = vision_outputs.pooler_output
            features = self.model.visual_projection(pooled)
            features = torch.nn.functional.normalize(features, p=2, dim=-1)
        return features.detach().cpu().numpy().astype(np.float32)

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        import torch

        cleaned = [text if text.strip() else "astronomy image" for text in texts]
        inputs = self.processor(
            text=cleaned, return_tensors="pt", padding=True, truncation=True, max_length=77
        )
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with torch.no_grad():
            # Use the unprojected pooled output from the text tower and apply
            # text_projection exactly once, matching CLIP's image feature path.
            text_outputs = self.model.text_model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs.get("attention_mask"),
            )
            pooled = text_outputs.pooler_output
            features = self.model.text_projection(pooled)
            features = torch.nn.functional.normalize(features, p=2, dim=-1)
        return features.detach().cpu().numpy().astype(np.float32)


class NumpyHashBackend:
    """Deterministic stand-in used in tests. Not a substitute for CLIP metrics."""

    def __init__(self, dim: int = 32, version: str = "hash-v1") -> None:
        self.model_id = "numpy-hash"
        self.version = version
        self.device = "cpu"
        self.dim = dim

    def _embed(self, seeds: list[str]) -> np.ndarray:
        rows = []
        for seed in seeds:
            rng = np.random.default_rng(abs(hash(seed)) % (2**32))
            rows.append(rng.normal(size=self.dim).astype(np.float32))
        return l2_normalize(np.stack(rows, axis=0))

    def encode_images(self, images: list[Image.Image]) -> np.ndarray:
        seeds = [f"{image.size}:{image.mode}:{image.tobytes()[:64]!r}" for image in images]
        return self._embed(seeds)

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        return self._embed(texts)


class ClipEncoder:
    def __init__(self, backend: ClipBackend) -> None:
        self.backend = backend

    @property
    def model_id(self) -> str:
        return self.backend.model_id

    @property
    def version(self) -> str:
        return self.backend.version

    @property
    def device(self) -> str:
        return self.backend.device

    def encode_images(self, images: list[Image.Image], batch_size: int = 8) -> np.ndarray:
        if not images:
            return np.zeros((0, 0), dtype=np.float32)
        chunks = []
        for start in range(0, len(images), max(1, batch_size)):
            chunks.append(self.backend.encode_images(images[start : start + batch_size]))
        return np.concatenate(chunks, axis=0)

    def encode_texts(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        chunks = []
        for start in range(0, len(texts), max(1, batch_size)):
            chunks.append(self.backend.encode_texts(texts[start : start + batch_size]))
        return np.concatenate(chunks, axis=0)

    def encode_image_paths(
        self, paths: Iterable[Path], batch_size: int = 8
    ) -> tuple[np.ndarray, list[int]]:
        images: list[Image.Image] = []
        kept: list[int] = []
        path_list = list(paths)
        for index, path in enumerate(path_list):
            try:
                with Image.open(path) as image:
                    images.append(image.convert("RGB").copy())
                kept.append(index)
            except (UnidentifiedImageError, OSError, ValueError):
                continue
        if not images:
            return np.zeros((0, 0), dtype=np.float32), kept
        return self.encode_images(images, batch_size=batch_size), kept

    def pair_score(self, image: Image.Image, text: str) -> float:
        image_vec = self.encode_images([image])
        text_vec = self.encode_texts([text])
        return float((image_vec @ text_vec.T)[0, 0])


_ENCODER_CACHE: dict[tuple[str, str, str, str], ClipEncoder] = {}
_ENCODER_LOCK = threading.RLock()


def load_clip_encoder(
    model_id: str | None = None,
    version: str = "pretrained",
    device: str | None = None,
    artifact_path: str | Path | None = None,
) -> ClipEncoder:
    model_id = model_id or settings.clip_model_id or DEFAULT_MODEL_ID
    if artifact_path is None and version == settings.clip_model_version:
        configured_path = Path(settings.clip_artifact_path)
        if not configured_path.is_absolute():
            configured_path = Path(__file__).resolve().parents[3] / configured_path
        if (configured_path / "config.json").is_file():
            artifact_path = configured_path
    device_name = resolve_device(device or settings.device)
    resolved_artifact = str(Path(artifact_path).resolve()) if artifact_path else ""
    cache_key = (model_id, version, resolved_artifact, device_name)

    # Keep one model instance per process, including when two requests arrive
    # at the same time. The lock prevents duplicate model downloads/initialization.
    with _ENCODER_LOCK:
        cached = _ENCODER_CACHE.get(cache_key)
        if cached is not None:
            return cached

        from transformers import CLIPModel, CLIPProcessor

        source = str(Path(artifact_path).resolve()) if artifact_path else model_id
        # Colab export contains both model weights and the matching processor/tokenizer.
        processor_source = source if artifact_path else model_id
        processor = CLIPProcessor.from_pretrained(processor_source)
        model = CLIPModel.from_pretrained(source, use_safetensors=True)
        model.to(device_name)
        model.eval()
        if device_name == "cpu":
            model.float()
        backend = TransformersClipBackend(
            model_id=model_id, version=version, device=device_name, model=model, processor=processor
        )
        encoder = ClipEncoder(backend)
        _ENCODER_CACHE[cache_key] = encoder
        return encoder


def clear_encoder_cache() -> None:
    with _ENCODER_LOCK:
        _ENCODER_CACHE.clear()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass
