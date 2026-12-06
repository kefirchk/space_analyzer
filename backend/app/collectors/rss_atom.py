from __future__ import annotations

import hashlib
import re
from pathlib import Path
from urllib.parse import urljoin

from bs4 import BeautifulSoup

from backend.app.collectors.common import (
    make_session,
    request_with_retry,
    verify_and_save_image,
    write_json,
)
from backend.app.normalization.records import clean_text, make_sample_id, normalize_record


def collect_feed(
    root: Path, source: dict, limit: int, exclude_sample_ids: set[str] | None = None
) -> list[dict]:
    if limit <= 0:
        return []
    session = make_session("SpaceAnalyzer/1.0 RSS astronomy collector")
    exclude_sample_ids = exclude_sample_ids or set()
    response = request_with_retry(session, source["url"], timeout=30)
    soup = BeautifulSoup(response.content, "html.parser")
    entries = soup.find_all(["item", "entry"])
    results = []
    seen = set()
    for entry in entries:
        if len(results) >= limit:
            break
        title = entry.find("title")
        desc = entry.find(["description", "summary", "content:encoded", "content"])
        link = entry.find("link")
        page = (link.get("href") or link.get_text(" ", strip=True)) if link else ""
        if page:
            page = urljoin(response.url, page)
        image_url = ""
        for node in entry.find_all(True):
            if node.name.lower().endswith("content") or node.name.lower() in {
                "enclosure",
                "thumbnail",
            }:
                candidate = node.get("url") or node.get("href")
                if candidate and re.search(r"\.(jpg|jpeg|png|webp)(?:[?#]|$)", candidate, re.I):
                    image_url = urljoin(response.url, candidate)
                    break
        if not image_url and desc:
            frag = BeautifulSoup(desc.decode_contents(), "html.parser")
            img = frag.find("img", src=True)
            if img:
                image_url = urljoin(response.url, img["src"])
        if not image_url:
            continue
        title_text = clean_text(title.get_text(" ", strip=True)) if title else "Untitled"
        desc_text = desc.get_text(" ", strip=True) if desc else ""
        guid = entry.find(["guid", "id"])
        source_id = clean_text(guid.get_text(" ", strip=True)) if guid else (page or title_text)
        if not source_id or source_id in seen:
            continue
        seen.add(source_id)
        if make_sample_id(source["id"], source_id) in exclude_sample_ids:
            continue
        verified = verify_and_save_image(
            session,
            image_url,
            root,
            "rss_feeds",
            hashlib.sha1(source_id.encode()).hexdigest()[:20],
            30,
        )
        if not verified:
            continue
        raw = write_json(
            root / "data/raw/rss_feeds" / (hashlib.sha1(source_id.encode()).hexdigest() + ".json"),
            {"title": title_text, "description": desc_text, "page": page, "image_url": image_url},
        )
        results.append(
            normalize_record(
                source=source["id"],
                source_id=source_id,
                title=title_text,
                description=desc_text,
                source_page_url=page or response.url,
                image_url=image_url,
                local_path=verified["local_path"],
                image_format=verified["format"],
                image_width=verified["width"],
                image_height=verified["height"],
                image_sha256=verified["sha256"],
                created_at=(
                    entry.find(["pubDate", "published", "updated"]).get_text(" ", strip=True)
                    if entry.find(["pubDate", "published", "updated"])
                    else None
                ),
                keywords=[source["name"]],
                resource_type="RSS/Atom image",
                license_name="Check the original publisher's license",
                raw_metadata_path=raw,
                extra_metadata={"feed_url": source["url"]},
            )
        )
    return results
