from __future__ import annotations

from datetime import date, datetime
from typing import Any


def public_document(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, dict):
        return {
            str(key): public_document(item) for key, item in value.items() if key != "_id" or True
        }
    if isinstance(value, list):
        return [public_document(item) for item in value]
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if hasattr(value, "__class__") and value.__class__.__name__ == "ObjectId":
        return str(value)
    return value


def public_material(document: dict[str, Any] | None) -> dict[str, Any] | None:
    if document is None:
        return None
    payload = public_document(dict(document))
    if "_id" in payload:
        payload["_id"] = str(payload["_id"])
    return payload
