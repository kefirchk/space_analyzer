"""Collectors for NASA Image and Video Library and NASA APOD Basic."""

from __future__ import annotations

import os
import re
import time
from collections.abc import Iterable
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import requests

from backend.app.collectors.common import (
    make_session,
    request_with_retry,
    verify_and_save_image,
    write_json,
)
from backend.app.normalization.records import clean_text, make_sample_id, normalize_record

NASA_LIBRARY_API = "https://images-api.nasa.gov"
APOD_BASIC_API = "https://science.nasa.gov/wp-json/wp/v2/apod-basic"
DEFAULT_KEYWORDS = ("galaxy", "nebula", "asteroid", "comet", "planet")


class _ImageParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.urls: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() == "img":
            values = dict(attrs)
            for name in ("src", "data-src", "data-original"):
                if values.get(name):
                    self.urls.append(str(values[name]))


def _extract_html_image(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    parser = _ImageParser()
    try:
        parser.feed(value)
    except Exception:
        return ""
    return parser.urls[0] if parser.urls else ""


def _first_value(data: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        value = data.get(key)
        if value not in (None, ""):
            return value
    return None


class NASACollector:
    def __init__(
        self, root_dir: Path, timeout: int = 30, session: requests.Session | None = None
    ) -> None:
        self.root_dir = Path(root_dir).resolve()
        self.timeout = int(os.getenv("REQUEST_TIMEOUT", str(timeout)))
        self.library_api = os.getenv("NASA_LIBRARY_API_BASE", NASA_LIBRARY_API).rstrip("/")
        self.apod_api = os.getenv("NASA_APOD_API_BASE", APOD_BASIC_API).rstrip("/")
        self.session = session or make_session()

    def _get_json(self, url: str, params: dict[str, Any] | None = None) -> Any:
        response = request_with_retry(self.session, url, params=params, timeout=self.timeout)
        return response.json()

    def search_library(
        self, keyword: str, page_size: int = 10, page: int = 1
    ) -> list[dict[str, Any]]:
        payload = self._get_json(
            f"{self.library_api}/search",
            params={"q": keyword, "media_type": "image", "page": page, "page_size": page_size},
        )
        return payload.get("collection", {}).get("items", [])

    def _library_image_url(self, nasa_id: str) -> tuple[str, dict[str, Any]]:
        manifest = self._get_json(f"{self.library_api}/asset/{nasa_id}")
        items = manifest.get("collection", {}).get("items", [])
        candidate_urls = [str(item.get("href", "")) for item in items if item.get("href")]
        candidate_urls = [
            url
            for url in candidate_urls
            if not any(
                token in url.lower()
                for token in ("metadata.json", ".fits", ".mp4", ".mov", ".srt", ".txt")
            )
        ]
        # Prefer a manageable raster image. Some manifests provide ~orig, ~large and ~small.
        for marker in ("~large", "~medium", "~orig", "~small", "~thumb"):
            match = next((url for url in candidate_urls if marker in url.lower()), None)
            if match:
                return match, manifest
        return (candidate_urls[0] if candidate_urls else ""), manifest

    def collect_library(
        self,
        keywords: Iterable[str] = DEFAULT_KEYWORDS,
        per_keyword: int = 10,
        target: int = 20,
        exclude_sample_ids: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        seen_source_ids: set[str] = set()
        exclude_sample_ids = exclude_sample_ids or set()
        for keyword in keywords:
            if len(records) >= target:
                break
            items = self.search_library(keyword, page_size=max(1, per_keyword))
            write_json(self.root_dir / "data/raw/nasa_library" / f"search_{keyword}.json", items)
            for item in items:
                if len(records) >= target:
                    break
                data_list = item.get("data") or []
                if not data_list:
                    continue
                data = data_list[0]
                nasa_id = clean_text(data.get("nasa_id"))
                media_type = clean_text(data.get("media_type")).lower()
                if not nasa_id or media_type != "image" or nasa_id in seen_source_ids:
                    continue
                seen_source_ids.add(nasa_id)
                if make_sample_id("nasa_image_library", nasa_id) in exclude_sample_ids:
                    continue
                image_url, manifest = self._library_image_url(nasa_id)
                manifest_path = write_json(
                    self.root_dir / "data/raw/nasa_library" / f"{nasa_id}_manifest.json", manifest
                )
                if not image_url:
                    continue
                verified = verify_and_save_image(
                    self.session, image_url, self.root_dir, "nasa_library", nasa_id, self.timeout
                )
                if not verified:
                    continue
                links = item.get("links") or []
                page_url = next(
                    (link.get("href", "") for link in links if link.get("rel") == "preview"), ""
                )
                keywords_value = data.get("keywords") or []
                if isinstance(keywords_value, str):
                    keywords_value = re.split(r"[,;]", keywords_value)
                raw_path = write_json(
                    self.root_dir / "data/raw/nasa_library" / f"{nasa_id}_record.json", item
                )
                record = normalize_record(
                    source="nasa_image_library",
                    source_id=nasa_id,
                    title=data.get("title"),
                    description=_first_value(data, "description", "description_508"),
                    created_at=data.get("date_created"),
                    keywords=keywords_value,
                    source_page_url=page_url or f"https://images.nasa.gov/details/{nasa_id}",
                    image_url=image_url,
                    local_path=verified["local_path"],
                    image_format=verified["format"],
                    image_width=verified["width"],
                    image_height=verified["height"],
                    image_sha256=verified["sha256"],
                    credit=data.get("photographer") or data.get("secondary_creator"),
                    category=data.get("center"),
                    object_name=data.get("title"),
                    resource_type=data.get("media_type"),
                    license_name="Check item-specific NASA media usage information",
                    raw_metadata_path=raw_path,
                    extra_metadata={
                        "search_keyword": keyword,
                        "manifest_path": Path(manifest_path).relative_to(self.root_dir).as_posix(),
                    },
                )
                records.append(record)
            time.sleep(0.15)
        return records

    def collect_apod(
        self, limit: int = 5, per_page: int = 25, exclude_sample_ids: set[str] | None = None
    ) -> list[dict[str, Any]]:
        payload = self._get_json(
            self.apod_api, params={"page": 1, "per_page": min(max(1, per_page), 25)}
        )
        if isinstance(payload, dict):
            items = payload.get("results") or payload.get("items") or [payload]
        elif isinstance(payload, list):
            items = payload
        else:
            items = []

        records: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        exclude_sample_ids = exclude_sample_ids or set()
        for item in items:
            if not isinstance(item, dict) or clean_text(item.get("media_type")).lower() != "image":
                continue
            title = clean_text(item.get("title"))
            date_value = clean_text(item.get("date"))
            source_id = str(item.get("post_id") or date_value or title)
            image_url = clean_text(item.get("hdurl"))
            if not image_url:
                image_url = _extract_html_image(item.get("basic_html", ""))
            if not source_id or source_id in seen_ids or not image_url:
                continue
            seen_ids.add(source_id)
            if make_sample_id("nasa_apod", source_id) in exclude_sample_ids:
                continue
            verified = verify_and_save_image(
                self.session,
                image_url,
                self.root_dir,
                "apod",
                f"apod_{date_value}_{source_id}",
                self.timeout,
            )
            if not verified:
                continue
            raw_path = write_json(
                self.root_dir / "data/raw/apod" / f"{source_id}_record.json", item
            )
            records.append(
                normalize_record(
                    source="nasa_apod",
                    source_id=source_id,
                    title=title,
                    description=item.get("explanation"),
                    created_at=date_value,
                    keywords=[],
                    source_page_url=item.get("permalink") or item.get("url"),
                    image_url=image_url,
                    local_path=verified["local_path"],
                    image_format=verified["format"],
                    image_width=verified["width"],
                    image_height=verified["height"],
                    image_sha256=verified["sha256"],
                    credit=item.get("credit") or item.get("copyright"),
                    category=None,
                    object_name=title,
                    resource_type="APOD image",
                    license_name="Check APOD item-specific copyright/credit information",
                    raw_metadata_path=raw_path,
                    extra_metadata={
                        "alt_text": clean_text(item.get("alt")),
                        "basic_html_url": item.get("basic_html_url"),
                    },
                )
            )
            if len(records) >= limit:
                break
        return records
