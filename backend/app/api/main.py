"""Read-only API for the Streamlit frontend during the MVP."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "space_samples.json"

app = FastAPI(title="space_analyzer API", version="0.1.0")


def _load_payload() -> dict[str, Any]:
    if not DATASET_PATH.exists():
        return {"records": [], "actual": {"total": 0}}
    try:
        return json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=500, detail="Could not read processed sample file") from exc


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "space_analyzer"}


@app.get("/api/samples")
def list_samples(source: str | None = None, limit: int = Query(default=100, ge=1, le=500)) -> dict[str, Any]:
    payload = _load_payload()
    records = payload.get("records", [])
    if source:
        records = [record for record in records if record.get("source") == source]
    return {"count": len(records[:limit]), "total_before_limit": len(records), "records": records[:limit]}


@app.get("/api/samples/{sample_id}")
def get_sample(sample_id: str) -> dict[str, Any]:
    records = _load_payload().get("records", [])
    for record in records:
        if record.get("sample_id") == sample_id:
            return record
    raise HTTPException(status_code=404, detail="Sample not found")
