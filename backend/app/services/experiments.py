from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from backend.app.core.config import PROJECT_ROOT, settings
from backend.app.ml.clip_encoder import load_clip_encoder
from backend.app.ml.evaluator import evaluate_split
from backend.app.ml.trainer import TrainConfig, train_clip
from backend.app.services.mongo_access import try_repository

DEFAULT_DATASET = PROJECT_ROOT / "data" / "datasets" / "astrollava_clip"
EXPERIMENT_DIR = PROJECT_ROOT / "data" / "processed" / "experiments"


def run_training(
    *,
    version: str = "finetuned",
    epochs: int = 3,
    batch_size: int = 8,
    learning_rate: float = 5e-6,
    train_projections_only: bool = True,
    max_train_samples: int | None = None,
    max_val_samples: int | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    stop_flag: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    config = TrainConfig(
        model_id=settings.clip_model_id,
        version=version,
        dataset_dir=str(DEFAULT_DATASET),
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        train_projections_only=train_projections_only,
        max_train_samples=max_train_samples,
        max_val_samples=max_val_samples,
        device=settings.device,
    )
    report = train_clip(config, progress_callback=progress_callback, stop_flag=stop_flag)
    repo = try_repository()
    if repo is not None:
        repo.upsert_model_version(
            model_name=config.model_id,
            version=version,
            status="trained",
            metrics={"best_val_loss": report.get("best_val_loss")},
            artifact_path=report.get("artifact_path"),
            config=report.get("config"),
            notes="Fine-tuned with InfoNCE on AstroLLaVA train/validation splits. Test split was not used.",
        )
    return report


def run_evaluation(
    *,
    model_id: str | None = None,
    version: str = "pretrained",
    artifact_path: str | None = None,
    split: str = "test",
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    stop_flag: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    if progress_callback:
        progress_callback({"stage": "loading_model", "version": version})
    encoder = load_clip_encoder(
        model_id=model_id or settings.clip_model_id, version=version, artifact_path=artifact_path
    )
    split_path = DEFAULT_DATASET / f"{split}.jsonl"
    if not split_path.is_file():
        raise FileNotFoundError(
            f"Split not found: {split_path}. Build the AstroLLaVA CLIP dataset first."
        )
    if stop_flag and stop_flag():
        return {"cancelled": True}
    result = evaluate_split(encoder, split_path, DEFAULT_DATASET)
    EXPERIMENT_DIR.mkdir(parents=True, exist_ok=True)
    filename = (
        EXPERIMENT_DIR
        / f"{version}_{split}_{datetime.now(UTC).strftime('%Y%m%dT%H%M%S')}.json"
    )
    filename.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    repo = try_repository()
    if repo is not None:
        existing = repo.get_model_version(encoder.model_id, version) or {}
        metrics = dict(existing.get("metrics") or {})
        metrics[f"{split}_retrieval"] = result.get("metrics")
        repo.upsert_model_version(
            model_name=encoder.model_id,
            version=version,
            status=existing.get("status") or "evaluated",
            metrics=metrics,
            artifact_path=artifact_path or existing.get("artifact_path"),
            config=existing.get("config") or {},
            notes=existing.get("notes"),
        )
    result["report_path"] = filename.as_posix()
    return result


def comparison_table() -> list[dict[str, Any]]:
    repo = try_repository()
    rows: list[dict[str, Any]] = []
    if repo is not None:
        for doc in repo.list_model_versions():
            metrics = doc.get("metrics") or {}
            retrieval = metrics.get("test_retrieval") or {}
            rows.append(
                {
                    "model_name": doc.get("model_name"),
                    "version": doc.get("version"),
                    "status": doc.get("status"),
                    "is_active": bool(doc.get("is_active")),
                    "best_val_loss": metrics.get("best_val_loss"),
                    **retrieval,
                }
            )
    for path in sorted(EXPERIMENT_DIR.glob("*.json")) if EXPERIMENT_DIR.is_dir() else []:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        metrics = payload.get("metrics") or {}
        rows.append(
            {
                "model_name": payload.get("model_id"),
                "version": payload.get("model_version"),
                "status": "file",
                "report": path.name,
                **metrics,
            }
        )
    return rows
