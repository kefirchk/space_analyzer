"""In-process background jobs. Long CLIP/collection work must not run on page open."""

from __future__ import annotations

import threading
import traceback
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from typing import Any

from backend.app.core.logging_setup import configure_logging

logger = configure_logging("space_analyzer.jobs")

_LOCK = threading.Lock()
_JOBS: dict[str, dict[str, Any]] = {}
_EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="space-analyzer-job")
_CANCEL: dict[str, bool] = {}


def _now() -> str:
    return datetime.now(UTC).isoformat()


def list_jobs() -> list[dict[str, Any]]:
    with _LOCK:
        return sorted(_JOBS.values(), key=lambda item: item.get("created_at", ""), reverse=True)


def get_job(job_id: str) -> dict[str, Any] | None:
    with _LOCK:
        job = _JOBS.get(job_id)
        return dict(job) if job else None


def submit(kind: str, fn: Callable[..., Any], **kwargs: Any) -> dict[str, Any]:
    job_id = uuid.uuid4().hex[:12]
    record = {
        "job_id": job_id,
        "kind": kind,
        "status": "queued",
        "created_at": _now(),
        "updated_at": _now(),
        "progress": {},
        "result": None,
        "error": None,
    }
    with _LOCK:
        _JOBS[job_id] = record
        _CANCEL[job_id] = False

    def runner() -> None:
        _update(job_id, status="running")
        try:

            def progress(payload: dict[str, Any]) -> None:
                _update(job_id, progress=payload)

            def stop_flag() -> bool:
                return _CANCEL.get(job_id, False)

            result = fn(progress_callback=progress, stop_flag=stop_flag, **kwargs)
            _update(job_id, status="completed", result=result)
        except Exception as exc:
            logger.exception("Job %s (%s) failed", job_id, kind)
            _update(
                job_id,
                status="failed",
                error=f"{type(exc).__name__}: {exc}",
                traceback=traceback.format_exc(),
            )

    _EXECUTOR.submit(runner)
    return dict(record)


def _update(job_id: str, **fields: Any) -> None:
    with _LOCK:
        job = _JOBS.get(job_id)
        if not job:
            return
        job.update(fields)
        job["updated_at"] = _now()
