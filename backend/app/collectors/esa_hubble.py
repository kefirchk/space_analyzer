"""ESA/Hubble collector using the site's public HTML search and detail pages.

ESA/Hubble exposes an Advanced Image Search web interface rather than a documented
public JSON API. This collector therefore keeps a copy of the source HTML and uses
conservative HTML parsing. Page structure can change; failures are recorded rather
than replaced with fabricated metadata.
"""

from __future__ import annotations

import os
import re
import time
import warnings
from collections.abc import Iterable
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

from backend.app.collectors.common import (
    make_session,
    request_with_retry,
    verify_and_save_image,
)
from backend.app.normalization.records import clean_text, make_sample_id, normalize_record

ESA_BASE = "https://esahubble.org"
ESA_SEARCH_URL = f"{ESA_BASE}/images/archive/search/"
IMAGE_LINK_RE = re.compile(r"\.(?:jpe?g|png|tiff?|webp)(?:\?|$)", re.I)
DETAIL_PATH_RE = re.compile(r"^/images/[a-z0-9_-]+/?$", re.I)


def _meta(soup: BeautifulSoup, *names: str) -> str:
    for name in names:
        for attr, value in (("property", name), ("name", name)):
            tag = soup.find("meta", attrs={attr: value})
            if tag and tag.get("content"):
                return clean_text(tag["content"])
    return ""


def _label_value(soup: BeautifulSoup, label: str) -> str:
    """Find a value in common label/value markup or text-based detail sections."""
    wanted = re.sub(r"\s+", " ", label).strip(" :").lower()
    for tag in soup.find_all(["dt", "th", "strong", "b", "span", "div", "p"]):
        text = clean_text(tag.get_text(" ", strip=True)).strip(" :").lower()
        if text == wanted:
            sibling = tag.find_next_sibling()
            if sibling:
                value = clean_text(sibling.get_text(" ", strip=True))
                if value:
                    return value
            parent = tag.parent
            if parent:
                parts = [clean_text(x) for x in parent.stripped_strings]
                if len(parts) > 1:
                    return clean_text(" ".join(parts[1:]))
    # Fallback for pages where labels and values are rendered as one text block.
    page_text = soup.get_text("\n", strip=True)
    pattern = re.compile(rf"{re.escape(label)}\s*:?\s*([^\n]+)", re.I)
    match = pattern.search(page_text)
    return clean_text(match.group(1)).strip(" |:") if match else ""


def _image_description(soup: BeautifulSoup) -> str:
    # ESA/Hubble pages commonly show an explicit [Image Description: ...] block.
    for node in soup.find_all(string=re.compile(r"Image Description", re.I)):
        container = node.parent
        for _ in range(3):
            if not container:
                break
            text = clean_text(container.get_text(" ", strip=True))
            match = re.search(r"Image Description\s*:?\s*(.*)", text, flags=re.I)
            if match and len(match.group(1)) > 30:
                return clean_text(match.group(1).strip(" []"))
            container = container.parent
    return _meta(soup, "og:description", "description")


def _choose_image_url(soup: BeautifulSoup, page_url: str) -> str:
    candidates: list[tuple[int, str]] = []
    for anchor in soup.find_all("a", href=True):
        href = urljoin(page_url, anchor["href"])
        if not IMAGE_LINK_RE.search(href):
            continue
        context_parts = [
            clean_text(anchor.get_text(" ", strip=True)),
            clean_text(anchor.get("title", "")),
            clean_text(anchor.get("aria-label", "")),
        ]
        if anchor.parent:
            parent_text = clean_text(anchor.parent.get_text(" ", strip=True))
            # Avoid using a whole image-format section as the context for every link.
            if len(parent_text) <= 120:
                context_parts.append(parent_text)
        context = " ".join(part for part in context_parts if part).lower()
        score = 0
        if "large jpeg" in context or "screensize jpeg" in context:
            score += 50
        if "publication jpeg" in context:
            score += 40
        if "original" in context or "fullsize" in context or "full size" in context:
            score += 20
        if "thumbnail" in context or "thumb" in context:
            score -= 50
        candidates.append((score, href))
    if candidates:
        candidates.sort(key=lambda item: item[0], reverse=True)
        return candidates[0][1]
    og_image = _meta(soup, "og:image", "twitter:image")
    if og_image:
        return urljoin(page_url, og_image)
    for tag in soup.find_all("img", src=True):
        src = urljoin(page_url, tag["src"])
        if IMAGE_LINK_RE.search(src):
            return src
    return ""


class ESAHubbleCollector:
    def __init__(
        self, root_dir: Path, timeout: int = 30, session: requests.Session | None = None
    ) -> None:
        self.root_dir = Path(root_dir).resolve()
        self.timeout = int(os.getenv("REQUEST_TIMEOUT", str(timeout)))
        self.base_url = os.getenv("ESA_HUBBLE_BASE_URL", ESA_BASE).rstrip("/")
        self.search_url = os.getenv(
            "ESA_HUBBLE_SEARCH_URL", f"{self.base_url}/images/archive/search/"
        )
        self.session = session or make_session(
            "space_analyzer/0.2 (academic project; ESA/Hubble public website collector)"
        )

    def _get_soup(
        self, url: str, params: dict[str, Any] | None = None
    ) -> tuple[BeautifulSoup, str]:
        response = request_with_retry(self.session, url, params=params, timeout=self.timeout)
        content_type = response.headers.get("content-type", "")
        normalized_type = content_type.lower()
        # ESA/Hubble may expose the image archive as RSS/Atom depending on the
        # configured URL or redirects. Parse XML feeds as well as HTML pages.
        is_xml = any(token in normalized_type for token in ("rss+xml", "atom+xml", "xml"))
        is_html = (
            "html" in normalized_type or "text/plain" in normalized_type or not normalized_type
        )
        if not is_html and not is_xml:
            raise ValueError(
                f"Expected HTML or RSS/Atom XML from {response.url}, got {content_type}"
            )
        # html.parser is included with Python. RSS uses paired <link>URL</link>
        # elements, but HTML parsing treats <link> as a void tag; convert those
        # RSS links to href attributes first. Atom links already use href.
        source_text = response.text
        if is_xml:
            source_text = re.sub(
                r"<link\b[^>]*>(.*?)</link\s*>",
                lambda match: f'<link href="{match.group(1).strip()}" />',
                source_text,
                flags=re.I | re.S,
            )
        # BeautifulSoup's built-in html.parser can recover the feed after the
        # RSS <link> normalization above. Suppress only its XML-as-HTML warning;
        # no parser dependency (lxml) is required.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", XMLParsedAsHTMLWarning)
            soup = BeautifulSoup(source_text, "html.parser")
        return soup, response.url

    @staticmethod
    def _category_slug(keyword: str) -> str | None:
        """Map the project's astronomy topics to ESA/Hubble image categories."""
        normalized = re.sub(r"\s+", " ", keyword.lower()).strip()
        return {
            "galaxy": "galaxies",
            "galaxies": "galaxies",
            "nebula": "nebulae",
            "nebulae": "nebulae",
            "star cluster": "starclusters",
            "star clusters": "starclusters",
            "starcluster": "starclusters",
        }.get(normalized)

    def _archive_page_url(self, page: int, keyword: str | None = None) -> str:
        """Return the corresponding public ESA/Hubble category archive page."""
        configured = urlparse(self.search_url)
        origin = f"{configured.scheme or 'https'}://{configured.netloc or 'esahubble.org'}"
        category = self._category_slug(keyword or "")
        if category:
            return f"{origin}/images/archive/category/{category}/page/{page}/"
        # Fallback to the general image archive when a custom keyword has no
        # direct ESA category. The caller then filters detail-page metadata.
        return f"{origin}/images/archive/search/page/{page}/?adv=&instrument=1"

    def search_image_pages(self, keyword: str, page: int = 1) -> list[str]:
        # ESA/Hubble's category archives are reliable, paginated image listings.
        # The previous generic search route could return only a single result
        # when no advanced-search filters were supplied.
        archive_url = self._archive_page_url(page, keyword)
        soup, search_url = self._get_soup(archive_url)
        raw_path = self.root_dir / "data/raw/esa_hubble" / f"archive_page_{page}.html"
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        raw_path.write_text(str(soup), encoding="utf-8")
        urls: list[str] = []
        seen: set[str] = set()

        # ESA/Hubble renders archive cards client-side from an embedded
        # JavaScript array (`var images = [{id, title, src, url, ...}]`).
        # The visible HTML contains an empty .image-list container, so parsing
        # only <a> elements finds navigation links (including /images/viewall/)
        # instead of the 50 actual image records.
        for script in soup.find_all("script"):
            script_text = script.string or script.get_text()
            if not script_text or not re.search(r"\bvar\s+images\s*=", script_text):
                continue
            for match in re.finditer(
                r"\{\s*id\s*:\s*'([^']+)'\s*,\s*title\s*:\s*'((?:\\.|[^'])*)'.*?url\s*:\s*'(/images/[a-z0-9_-]+/)'",
                script_text,
                re.I | re.S,
            ):
                slug, title, relative_url = match.groups()
                absolute = urljoin(search_url, relative_url)
                parsed = urlparse(absolute)
                if parsed.netloc.endswith("esahubble.org"):
                    normalized = f"{parsed.scheme}://{parsed.netloc}{parsed.path}"
                    if normalized not in seen:
                        seen.add(normalized)
                        urls.append(normalized)
            if urls:
                return urls

        # RSS/Atom feed support. Some ESA/Hubble URLs (notably /images/feed/)
        # return application/rss+xml rather than HTML. The feed entries link to
        # the same detail pages that the HTML search links to.
        feed_entries = soup.find_all(["item", "entry"])
        if feed_entries:
            for entry in feed_entries:
                title = (
                    clean_text(entry.find("title").get_text(" ", strip=True))
                    if entry.find("title")
                    else ""
                )
                summary_node = entry.find(["description", "summary", "content"])
                summary = clean_text(summary_node.get_text(" ", strip=True)) if summary_node else ""
                tags = " ".join(
                    clean_text(tag.get_text(" ", strip=True))
                    for tag in entry.find_all(["category", "subject"])
                )
                if not self._matches_keyword(
                    {"title": title, "description": summary, "category": tags}, keyword
                ):
                    continue
                link_node = entry.find("link")
                href = ""
                if link_node:
                    href = link_node.get("href", "") or link_node.get_text(" ", strip=True)
                if not href:
                    guid = entry.find("guid")
                    href = guid.get_text(" ", strip=True) if guid else ""
                if href:
                    absolute = urljoin(search_url, href)
                    parsed = urlparse(absolute)
                    if parsed.netloc.endswith("esahubble.org") and DETAIL_PATH_RE.match(
                        parsed.path
                    ):
                        normalized = f"{parsed.scheme}://{parsed.netloc}{parsed.path}"
                        if normalized not in seen:
                            seen.add(normalized)
                            urls.append(normalized)
            return urls

        for anchor in soup.find_all("a", href=True):
            absolute = urljoin(search_url, anchor["href"])
            parsed = urlparse(absolute)
            path = parsed.path
            if not DETAIL_PATH_RE.match(path):
                continue
            if path.rstrip("/") in {"/images/archive/search", "/images/search"}:
                continue
            if not parsed.netloc.endswith("esahubble.org"):
                continue
            normalized = f"{parsed.scheme}://{parsed.netloc}{path}"
            if normalized not in seen:
                seen.add(normalized)
                urls.append(normalized)
        return urls

    def parse_detail_page(self, page_url: str) -> dict[str, Any] | None:
        soup, final_url = self._get_soup(page_url)
        slug = urlparse(final_url).path.rstrip("/").split("/")[-1]
        # A listing page is not an image detail page. In particular, avoid
        # treating the ESA logo (the only ordinary <img> on archive pages) as
        # an astronomical photograph.
        if slug in {"viewall", "potm", "potw", "search"} or "/archive/" in urlparse(final_url).path:
            return None
        title = _meta(soup, "og:title")
        if " | ESA/Hubble" in title:
            title = title.split(" | ESA/Hubble", 1)[0].strip()
        if not title:
            heading = soup.find("h1")
            title = clean_text(heading.get_text(" ", strip=True)) if heading else ""

        image_url = _choose_image_url(soup, final_url)
        if not image_url:
            return None
        if not title or title.lower() in {
            "images",
            "image archive",
            "picture of the month",
            "picture of the week",
        }:
            return None
        if (
            "logo." in urlparse(image_url).path.lower()
            or "/assets/images/" in urlparse(image_url).path.lower()
        ):
            return None

        description = _image_description(soup)
        # The OpenGraph description is often a page synopsis; retain it but mark for review.
        credit = _label_value(soup, "Credit")
        release_date = _label_value(soup, "Release date")
        category = _label_value(soup, "Category")
        object_name = _label_value(soup, "Name") or _label_value(soup, "Subject name")
        resource_type = _label_value(soup, "Type")
        if not description:
            description = _meta(soup, "og:description", "description")

        raw_path = self.root_dir / "data/raw/esa_hubble" / f"{slug}.html"
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        raw_path.write_text(str(soup), encoding="utf-8")
        return {
            "source_id": slug,
            "title": title,
            "description": description,
            "date": release_date,
            "category": category,
            "object_name": object_name,
            "resource_type": resource_type,
            "credit": credit,
            "source_page_url": final_url,
            "image_url": image_url,
            "raw_metadata_path": raw_path.relative_to(self.root_dir).as_posix(),
            "raw_text_excerpt": clean_text(soup.get_text(" ", strip=True))[:4000],
        }

    @staticmethod
    def _matches_keyword(detail: dict[str, Any], keyword: str) -> bool:
        haystack = " ".join(
            str(detail.get(key, ""))
            for key in ("title", "description", "category", "object_name", "raw_text_excerpt")
        ).lower()
        normalized = keyword.lower().strip()
        if not normalized:
            return True
        aliases = {
            "galaxy": ("galaxy", "galaxies"),
            "nebula": ("nebula", "nebulae", "nebulas"),
            "star cluster": ("star cluster", "stellar cluster", "globular cluster", "open cluster"),
        }
        terms = aliases.get(normalized, (normalized,))
        return any(term in haystack for term in terms)

    def collect(
        self,
        keywords: Iterable[str] = ("galaxy", "nebula", "star cluster"),
        target: int = 8,
        per_keyword: int = 10,
        exclude_sample_ids: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        exclude_sample_ids = exclude_sample_ids or set()
        for keyword in keywords:
            if len(records) >= target:
                break
            # Browse several archive pages because the public HTML archive does
            # not reliably apply the legacy subject_name query parameter.
            candidate_urls: list[str] = []
            for page_number in range(1, 6):
                try:
                    page_urls = self.search_image_pages(keyword, page=page_number)
                except requests.RequestException:
                    if not candidate_urls:
                        raise
                    break
                candidate_urls.extend(page_urls)
                if len(candidate_urls) >= max(per_keyword, target) * 5:
                    break
            for page_url in candidate_urls:
                if len(records) >= target:
                    break
                try:
                    detail = self.parse_detail_page(page_url)
                    if not detail or detail["source_id"] in seen_ids:
                        continue
                    if not self._matches_keyword(detail, keyword):
                        continue
                    seen_ids.add(detail["source_id"])
                    if make_sample_id("esa_hubble", detail["source_id"]) in exclude_sample_ids:
                        continue
                    type_value = clean_text(detail.get("resource_type")).lower()
                    # Keep observations and photographic records; exclude artwork/collage/simulation/chart.
                    if type_value and not any(
                        term in type_value for term in ("observation", "photographic", "planetary")
                    ):
                        continue
                    verified = verify_and_save_image(
                        self.session,
                        detail["image_url"],
                        self.root_dir,
                        "esa_hubble",
                        detail["source_id"],
                        self.timeout,
                    )
                    if not verified:
                        continue
                    record = normalize_record(
                        source="esa_hubble",
                        source_id=detail["source_id"],
                        title=detail["title"],
                        description=detail["description"],
                        created_at=detail["date"],
                        keywords=[keyword, detail.get("category", "")],
                        source_page_url=detail["source_page_url"],
                        image_url=detail["image_url"],
                        local_path=verified["local_path"],
                        image_format=verified["format"],
                        image_width=verified["width"],
                        image_height=verified["height"],
                        image_sha256=verified["sha256"],
                        credit=detail.get("credit"),
                        category=detail.get("category"),
                        object_name=detail.get("object_name"),
                        resource_type=detail.get("resource_type"),
                        license_name="CC BY 4.0; preserve and display the full image credit",
                        raw_metadata_path=detail["raw_metadata_path"],
                        extra_metadata={
                            "search_keyword": keyword,
                            "raw_text_excerpt": detail["raw_text_excerpt"],
                        },
                    )
                    records.append(record)
                except requests.RequestException:
                    # A broken detail page should not discard records already collected.
                    continue
                time.sleep(0.1)
        return records
