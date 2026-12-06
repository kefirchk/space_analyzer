from __future__ import annotations

from typing import Any

from backend.app.core.logging_setup import configure_logging
from backend.app.database.mongo import MongoRepository

logger = configure_logging("space_analyzer.mongo")
_REPO: MongoRepository | None = None
_LAST_ERROR: str | None = None


def mongo_status() -> dict[str, Any]:
    try:
        repo = get_repository()
        repo.ping()
        return {"ok": True, "database": repo.database.name, "error": None}
    except Exception as exc:
        return {"ok": False, "database": None, "error": f"{type(exc).__name__}: {exc}"}


def get_repository() -> MongoRepository:
    global _REPO, _LAST_ERROR
    if _REPO is not None:
        try:
            _REPO.ping()
            return _REPO
        except Exception:
            _REPO = None
    try:
        _REPO = MongoRepository.connect()
        _LAST_ERROR = None
        return _REPO
    except Exception as exc:
        _LAST_ERROR = str(exc)
        logger.warning("MongoDB is unavailable: %s", exc)
        raise


def try_repository() -> MongoRepository | None:
    try:
        return get_repository()
    except Exception:
        return None
