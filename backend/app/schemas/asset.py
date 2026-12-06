"""Pydantic schema for the unified astronomy image/text record."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ImageInfo(BaseModel):
    original_url: str
    local_path: str
    format: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    sha256: str


class AssetMetadata(BaseModel):
    model_config = ConfigDict(extra="allow")
    credit: str = ""
    category: str = ""
    object_name: str = ""
    resource_type: str = ""
    license: str = ""
    raw_metadata_path: str | None = None


class QualityInfo(BaseModel):
    model_config = ConfigDict(extra="allow")
    image_valid: bool = True
    description_valid: bool = False
    pair_valid: bool | None = None
    duplicate_sha256: bool = False
    review_required: bool = True
    pair_valid_manual: str | None = None
    pair_review_notes: str | None = None
    status: str | None = None
    status_label: str | None = None
    issues: list[str] = Field(default_factory=list)
    theme: str | None = None
    clip_pair_score: float | None = None


class AstronomyAsset(BaseModel):
    schema_version: str = "1.0"
    sample_id: str
    source: str
    source_id: str
    title: str
    description_original: str = ""
    description: str = ""
    date: str | None = None
    language: str = "en"
    keywords: list[str] = Field(default_factory=list)
    media_type: str = "image"
    source_page_url: str
    image: ImageInfo
    metadata: AssetMetadata
    quality: QualityInfo = Field(default_factory=QualityInfo)
    collected_at_utc: str


def validate_asset_record(record: dict[str, Any]) -> dict[str, Any]:
    """Validate and return a plain dict, compatible with Pydantic v1/v2."""
    validator = getattr(AstronomyAsset, "model_validate", None)
    model = validator(record) if validator else AstronomyAsset.parse_obj(record)
    dumper = getattr(model, "model_dump", None)
    return dumper(mode="json") if dumper else model.dict()
