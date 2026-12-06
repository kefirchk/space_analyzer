from __future__ import annotations

from fastapi import HTTPException

from backend.app.database.mongo import MongoRepository
from backend.app.services.mongo_access import try_repository


def require_mongo() -> MongoRepository:
    repo = try_repository()
    if repo is None:
        raise HTTPException(status_code=503, detail="MongoDB is unavailable")
    return repo
