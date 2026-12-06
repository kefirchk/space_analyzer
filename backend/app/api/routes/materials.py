from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse

from backend.app.services.catalog import (
    get_material,
    list_materials,
    resolve_image_path,
    system_stats,
)

router = APIRouter()


@router.get("/api/materials")
def materials(
    source: str | None = None,
    category: str | None = None,
    status: str | None = None,
    q: str | None = Query(default=None),
    date_from: str | None = None,
    date_to: str | None = None,
    limit: int = Query(default=50, ge=1, le=500),
    skip: int = Query(default=0, ge=0),
    sort: str = "date_desc",
):
    return list_materials(
        source=source,
        category=category,
        status=status,
        query=q,
        date_from=date_from,
        date_to=date_to,
        limit=limit,
        skip=skip,
        sort=sort,
    )


@router.get("/api/materials/{sample_id}")
def material_detail(sample_id: str):
    record = get_material(sample_id)
    if not record:
        raise HTTPException(status_code=404, detail="Material not found")
    return record


@router.get("/api/materials/{sample_id}/image")
def material_image(sample_id: str):
    record = get_material(sample_id)
    if not record:
        raise HTTPException(status_code=404, detail="Material not found")
    path = resolve_image_path(record)
    if path is None:
        raise HTTPException(status_code=404, detail="Image file is not available")
    return FileResponse(path)


@router.get("/api/stats")
def stats():
    return system_stats()
