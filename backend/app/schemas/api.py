from __future__ import annotations

from pydantic import BaseModel, Field


class CollectRequest(BaseModel):
    library_count: int = Field(default=10, ge=0, le=100)
    apod_count: int = Field(default=8, ge=0, le=100)
    esa_count: int = Field(default=8, ge=0, le=100)
    skip_library: bool = False
    skip_apod: bool = False
    skip_esa: bool = False
    page_size: int = Field(default=10, ge=1, le=50)


class ValidationRequest(BaseModel):
    use_clip: bool = False
    model_version: str = "pretrained"


class EmbeddingRequest(BaseModel):
    model_id: str | None = None
    model_version: str = "pretrained"
    artifact_path: str | None = None
    batch_size: int = Field(default=8, ge=1, le=64)


class SearchTextRequest(BaseModel):
    query: str = Field(min_length=1)
    k: int = Field(default=8, ge=1, le=50)
    model_id: str | None = None
    model_version: str | None = None


class SimilarSearchRequest(BaseModel):
    sample_id: str
    k: int = Field(default=8, ge=1, le=50)
    model_id: str | None = None
    model_version: str | None = None


class FeedbackRequest(BaseModel):
    sample_id: str
    decision: str
    comment: str | None = None
    reviewer_id: str = "local_user"


class TrainingRequest(BaseModel):
    version: str = "finetuned"
    epochs: int = Field(default=3, ge=1, le=20)
    batch_size: int = Field(default=4, ge=2, le=32)
    learning_rate: float = Field(default=5e-6, gt=0)
    train_projections_only: bool = True
    max_train_samples: int | None = Field(default=None, ge=2)
    max_val_samples: int | None = Field(default=None, ge=2)


class EvaluationRequest(BaseModel):
    version: str = "pretrained"
    artifact_path: str | None = None
    split: str = Field(default="test", pattern="^(test|validation)$")


class ActivateModelRequest(BaseModel):
    model_name: str
    version: str
