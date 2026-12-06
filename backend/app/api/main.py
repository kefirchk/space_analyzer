"""FastAPI application for the Space Analyzer platform."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.app.api.routes.materials import router as materials_router
from backend.app.core.config import PROJECT_ROOT, settings
from backend.app.core.serialize import public_material
from backend.app.services.batch_analytics import classification_analytics_for_query
from backend.app.services.catalog import get_material, list_materials, system_stats
from backend.app.services.classification import DEFAULT_LABELS, classify_catalog
from backend.app.services.collection import collect_sources
from backend.app.services.jobs import get_job, list_jobs, submit
from backend.app.services.mongo_access import try_repository
from backend.app.services.search import (
    SearchError,
    classify_image_bytes,
    search_image_bytes,
    search_similar,
    search_text,
)
from backend.app.services.source_registry import add_rss_source, list_sources, save_sources
from backend.app.services.training_dataset import export_approved_dataset

MAX_UPLOAD_SIZE = 20 * 1024 * 1024

app = FastAPI(
    title="Space Analyzer API",
    version="1.0.0",
    description="API for collecting, cataloguing and multimodal analysis of astronomical materials.",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(materials_router)


class SourcesPayload(BaseModel):
    """Source configuration submitted by the web client."""

    sources: list[dict[str, Any]]


class CollectionPayload(BaseModel):
    """Optional collection request parameters."""

    keywords: list[str] = Field(default_factory=list)


class AddRSSPayload(BaseModel):
    """RSS/Atom source registration request."""

    name: str = Field(min_length=1, max_length=100)
    url: str = Field(min_length=8, max_length=2000)


async def read_upload(file: UploadFile) -> bytes:
    """Read an uploaded image while enforcing the API size limit."""
    content = await file.read(MAX_UPLOAD_SIZE + 1)
    if len(content) > MAX_UPLOAD_SIZE:
        raise HTTPException(status_code=413, detail="Image exceeds 20 MB limit")
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded image is empty")
    return content


@app.get("/api/health", tags=["System"])
def health() -> dict[str, str]:
    return {"status": "ok", "service": "space-analyzer-api", "version": app.version}


@app.get("/api/overview", tags=["System"])
def overview() -> dict[str, Any]:
    return system_stats()


@app.get("/api/search/text", tags=["Search"])
def text_search(q: str = Query(min_length=1), limit: int = Query(default=12, ge=1, le=50)) -> Any:
    try:
        return search_text(q, k=limit)
    except SearchError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except (RuntimeError, ValueError, OSError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/search/image", tags=["Search"])
async def image_search(
    file: UploadFile = File(...), limit: int = Query(default=12, ge=1, le=50)
) -> Any:
    content = await read_upload(file)
    try:
        return search_image_bytes(content, k=limit)
    except SearchError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=400, detail=f"Could not process image: {exc}") from exc


@app.post("/api/classify/image", tags=["Classification"])
async def classify_image(
    file: UploadFile = File(...), top_k: int = Query(default=5, ge=1, le=20)
) -> Any:
    content = await read_upload(file)
    try:
        return classify_image_bytes(content, top_k=top_k)
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=400, detail=f"Could not classify image: {exc}") from exc


@app.get("/api/materials/{sample_id}/similar", tags=["Search"])
def similar_materials(sample_id: str, limit: int = Query(default=12, ge=1, le=50)) -> Any:
    try:
        return search_similar(sample_id, k=limit)
    except SearchError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/api/model/status", tags=["Model"])
def model_status() -> dict[str, Any]:
    repository = try_repository()
    active_model = repository.get_active_model() if repository is not None else None
    artifact = Path(settings.clip_artifact_path)
    artifact_path = (artifact if artifact.is_absolute() else PROJECT_ROOT / artifact).resolve()
    return {
        "configured_model_id": settings.clip_model_id,
        "configured_model_version": settings.clip_model_version,
        "configured_artifact_path": str(artifact_path),
        "artifact_available": (artifact_path / "config.json").is_file(),
        "active_model": public_material(active_model),
        "mongodb_available": repository is not None,
    }


# Compatibility endpoints used by the legacy Streamlit client.
@app.get("/api/samples", include_in_schema=False)
def legacy_samples(source: str | None = None, limit: int = Query(default=100, ge=1, le=500)) -> Any:
    return list_materials(source=source, limit=limit)


@app.get("/api/samples/{sample_id}", include_in_schema=False)
def legacy_sample_detail(sample_id: str) -> Any:
    record = get_material(sample_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Sample not found")
    return record


@app.get("/api/sources", tags=["Collection"])
def get_sources() -> dict[str, Any]:
    return {"sources": list_sources()}


@app.put("/api/sources", tags=["Collection"])
def put_sources(payload: SourcesPayload) -> dict[str, Any]:
    return {"sources": save_sources(payload.sources)}


@app.post("/api/sources/rss", tags=["Collection"])
def post_rss_source(payload: AddRSSPayload) -> dict[str, Any]:
    try:
        source = add_rss_source(payload.name, payload.url)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"source": source, "sources": list_sources()}


@app.post("/api/collection/start", tags=["Collection"])
def start_collection(payload: CollectionPayload | None = None) -> Any:
    # The payload is retained for compatibility; source limits are configured separately.
    del payload
    configured = {item["id"]: item for item in list_sources()}

    def enabled_limit(source_id: str) -> int:
        source = configured.get(source_id, {})
        return int(source.get("limit", 0)) if source.get("enabled") else 0

    rss_sources = [item for item in configured.values() if item.get("type") == "rss_atom"]
    return submit(
        "collection",
        collect_sources,
        library_count=enabled_limit("nasa_image_library"),
        apod_count=enabled_limit("nasa_apod"),
        esa_count=enabled_limit("esa_hubble"),
        configured_sources=rss_sources,
    )


@app.get("/api/jobs", tags=["Jobs"])
def jobs() -> dict[str, Any]:
    return {"jobs": list_jobs()}


@app.get("/api/jobs/{job_id}", tags=["Jobs"])
def job(job_id: str) -> Any:
    item = get_job(job_id)
    if item is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return item


@app.post("/api/classification/catalog", tags=["Classification"])
def start_catalog_classification(
    force: bool = False, batch_size: int = Query(default=2, ge=1, le=16)
) -> Any:
    return submit(
        "zero_shot_classification",
        classify_catalog,
        force=force,
        batch_size=batch_size,
        labels=DEFAULT_LABELS,
    )


@app.get("/api/analytics/classification", tags=["Analytics"])
def classification_analytics(batch_id: str | None = Query(default=None)) -> dict[str, Any]:
    query = {"collection_batch_id": batch_id} if batch_id else None
    result = classification_analytics_for_query(query)
    result["scope"] = "batch" if batch_id else "catalog"
    result["collection_batch_id"] = batch_id
    return result


@app.get("/api/analytics/collection/latest", tags=["Analytics"])
def latest_collection_analytics() -> dict[str, Any]:
    repository = try_repository()
    if repository is None:
        raise HTTPException(status_code=503, detail="MongoDB unavailable")
    latest = repository.materials.find_one(
        {"collection_batch_id": {"$exists": True}},
        {"collection_batch_id": 1},
        sort=[("collected_at_utc", -1)],
    )
    if not latest:
        return {"available": False, "reason": "No collection batches found"}
    batch_id = latest.get("collection_batch_id")
    result = classification_analytics_for_query({"collection_batch_id": batch_id})
    result["scope"] = "batch"
    result["collection_batch_id"] = batch_id
    return result


@app.post("/api/dataset/export", tags=["Training"])
def start_curated_dataset_export() -> Any:
    return submit("curated_dataset_export", export_approved_dataset)
