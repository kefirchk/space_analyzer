"""Contrastive (InfoNCE) fine-tuning of CLIP. Training never reads the test split."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from PIL import Image

from backend.app.core.config import PROJECT_ROOT
from backend.app.ml.device import resolve_device
from backend.app.ml.evaluator import load_jsonl


@dataclass
class TrainConfig:
    model_id: str = "openai/clip-vit-base-patch32"
    version: str = "finetuned"
    dataset_dir: str = "data/datasets/astrollava_clip"
    epochs: int = 3
    batch_size: int = 8
    learning_rate: float = 5e-6
    weight_decay: float = 0.01
    temperature: float | None = None
    train_projections_only: bool = True
    max_train_samples: int | None = None
    max_val_samples: int | None = None
    seed: int = 42
    device: str = "auto"

    def validate(self) -> None:
        if self.epochs < 1:
            raise ValueError("epochs must be >= 1")
        if self.batch_size < 2:
            raise ValueError("batch_size must be >= 2 for contrastive learning")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")


class PairDataset:
    def __init__(self, records: list[dict[str, Any]], dataset_dir: Path) -> None:
        self.items: list[tuple[Path, str]] = []
        for record in records:
            path = dataset_dir / str(record.get("local_path") or "")
            text = str(record.get("clip_text") or record.get("caption") or "")
            if path.is_file() and text.strip():
                self.items.append((path, text))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> tuple[Image.Image, str]:
        path, text = self.items[index]
        with Image.open(path) as image:
            return image.convert("RGB").copy(), text


def infonce_loss(image_features, text_features, logit_scale):
    import torch
    import torch.nn.functional as F

    image_features = F.normalize(image_features, dim=-1)
    text_features = F.normalize(text_features, dim=-1)
    logits = logit_scale.exp() * image_features @ text_features.T
    labels = torch.arange(image_features.size(0), device=image_features.device)
    loss_i = F.cross_entropy(logits, labels)
    loss_t = F.cross_entropy(logits.T, labels)
    return (loss_i + loss_t) / 2


def _freeze_except_projections(model) -> None:
    for name, param in model.named_parameters():
        trainable = any(
            token in name for token in ("visual_projection", "text_projection", "logit_scale")
        )
        param.requires_grad = trainable


def train_clip(
    config: TrainConfig,
    *,
    output_dir: Path | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    stop_flag: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    config.validate()
    import torch
    from torch.utils.data import DataLoader
    from transformers import CLIPModel, CLIPProcessor

    dataset_dir = Path(config.dataset_dir)
    if not dataset_dir.is_absolute():
        dataset_dir = PROJECT_ROOT / dataset_dir
    train_path = dataset_dir / "train.jsonl"
    val_path = dataset_dir / "validation.jsonl"
    if not train_path.is_file():
        raise FileNotFoundError(f"Train split not found: {train_path}")
    if not val_path.is_file():
        raise FileNotFoundError(f"Validation split not found: {val_path}")

    train_records = load_jsonl(train_path)
    val_records = load_jsonl(val_path)
    if config.max_train_samples:
        train_records = train_records[: config.max_train_samples]
    if config.max_val_samples:
        val_records = val_records[: config.max_val_samples]

    train_data = PairDataset(train_records, dataset_dir)
    val_data = PairDataset(val_records, dataset_dir)
    if len(train_data) < config.batch_size:
        raise ValueError("Not enough training pairs for the requested batch size")

    device = resolve_device(config.device)
    processor = CLIPProcessor.from_pretrained(config.model_id)
    model = CLIPModel.from_pretrained(config.model_id)
    if config.train_projections_only:
        _freeze_except_projections(model)
    model.to(device)
    if device == "cpu":
        model.float()

    torch.manual_seed(config.seed)
    generator = torch.Generator()
    generator.manual_seed(config.seed)

    def collate(batch):
        images, texts = zip(*batch)
        encoded = processor(
            text=list(texts),
            images=list(images),
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=77,
        )
        return encoded

    train_loader = DataLoader(
        train_data,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=collate,
        generator=generator,
    )
    val_loader = DataLoader(
        val_data, batch_size=config.batch_size, shuffle=False, collate_fn=collate
    )

    params = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=config.learning_rate, weight_decay=config.weight_decay)

    version_dir = output_dir or (PROJECT_ROOT / "models" / "clip" / config.version)
    version_dir.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, Any]] = []
    best_val = float("inf")
    best_path = version_dir / "best"

    def run_epoch(loader, train: bool) -> float:
        model.train(train)
        total = 0.0
        count = 0
        for batch in loader:
            if stop_flag and stop_flag():
                break
            batch = {key: value.to(device) for key, value in batch.items()}
            outputs = model(**batch)
            image_features = outputs.image_embeds
            text_features = outputs.text_embeds
            scale = model.logit_scale
            if config.temperature:
                import math

                scale = torch.ones_like(model.logit_scale) * math.log(1.0 / config.temperature)
            loss = infonce_loss(image_features, text_features, scale)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total += float(loss.detach().cpu())
            count += 1
        return total / max(count, 1)

    for epoch in range(1, config.epochs + 1):
        if stop_flag and stop_flag():
            break
        train_loss = run_epoch(train_loader, train=True)
        val_loss = run_epoch(val_loader, train=False) if len(val_data) else None
        row = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss}
        history.append(row)
        if progress_callback:
            progress_callback({"event": "epoch", **row})
        if val_loss is not None and val_loss < best_val:
            best_val = val_loss
            model.save_pretrained(best_path)
            processor.save_pretrained(best_path)

    final_dir = version_dir / "final"
    model.save_pretrained(final_dir)
    processor.save_pretrained(final_dir)
    if not best_path.exists():
        model.save_pretrained(best_path)
        processor.save_pretrained(best_path)

    report = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "config": asdict(config),
        "device": device,
        "n_train": len(train_data),
        "n_validation": len(val_data),
        "history": history,
        "best_val_loss": best_val if best_val != float("inf") else None,
        "artifact_path": best_path.as_posix(),
        "final_path": final_dir.as_posix(),
        "test_split_used": False,
        "loss": "InfoNCE / symmetric cross-entropy",
    }
    (version_dir / "training_history.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report
