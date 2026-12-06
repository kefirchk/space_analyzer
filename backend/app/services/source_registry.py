from __future__ import annotations

import json
import re
from urllib.parse import urlparse

from backend.app.core.config import PROJECT_ROOT

PATH = PROJECT_ROOT / "data" / "processed" / "sources.json"
DEFAULTS = [
    {
        "id": "nasa_image_library",
        "name": "NASA Image Library",
        "type": "nasa_image_library",
        "enabled": True,
        "limit": 100,
    },
    {"id": "nasa_apod", "name": "NASA APOD", "type": "nasa_apod", "enabled": True, "limit": 30},
    {
        "id": "esa_hubble",
        "name": "ESA / Hubble",
        "type": "esa_hubble",
        "enabled": True,
        "limit": 30,
    },
]


def list_sources():
    if PATH.exists():
        try:
            data = json.loads(PATH.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return data
        except (OSError, json.JSONDecodeError):
            pass
    return [dict(x) for x in DEFAULTS]


def save_sources(items):
    old = {x["id"]: x for x in list_sources()}
    clean = []
    for item in items:
        sid = str(item.get("id", ""))
        base = next((x for x in DEFAULTS if x["id"] == sid), old.get(sid))
        # A newly submitted RSS source is not in the old registry yet. Preserve
        # its submitted definition instead of silently dropping it.
        if base is None and item.get("type") == "rss_atom":
            url = str(item.get("url", "")).strip()
            parsed = urlparse(url)
            if parsed.scheme not in {"http", "https"} or not parsed.netloc:
                raise ValueError("Укажите корректный URL RSS/Atom")
            base = {
                "id": sid,
                "name": str(item.get("name", "RSS/Atom"))[:100],
                "type": "rss_atom",
                "url": url,
                "enabled": True,
                "limit": 20,
            }
        if not base:
            continue
        entry = {
            **base,
            "name": str(item.get("name", base["name"]))[:100],
            "enabled": bool(item.get("enabled", base["enabled"])),
            "limit": max(0, min(1000, int(item.get("limit", base["limit"])))),
        }
        if entry.get("type") == "rss_atom":
            entry["url"] = str(item.get("url", base.get("url", ""))).strip()
        clean.append(entry)
    PATH.parent.mkdir(parents=True, exist_ok=True)
    PATH.write_text(json.dumps(clean, ensure_ascii=False, indent=2), encoding="utf-8")
    return clean


def add_rss_source(name: str, url: str):
    name = name.strip()[:100]
    url = url.strip()
    parsed = urlparse(url)
    if not name:
        raise ValueError("Укажите название источника")
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("Укажите корректный URL RSS/Atom")
    sources = list_sources()
    sid = "rss_" + re.sub(r"[^a-z0-9]+", "_", (parsed.netloc + parsed.path).lower()).strip("_")[:48]
    if any(x["id"] == sid for x in sources):
        raise ValueError("Этот RSS/Atom источник уже добавлен")
    item = {"id": sid, "name": name, "type": "rss_atom", "url": url, "enabled": True, "limit": 20}
    sources.append(item)
    save_sources(sources)
    return item
