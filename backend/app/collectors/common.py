"""Shared HTTP, image verification and raw-response utilities."""

from __future__ import annotations

import hashlib
import json
import re
import time
import warnings
from io import BytesIO
from pathlib import Path
from typing import Any

import requests
from PIL import Image, UnidentifiedImageError


def safe_filename(value: str) -> str:
    result = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value)).strip("._")
    return (result or "asset")[:140]


def write_json(path: Path, payload: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path.as_posix()


def verify_and_save_image(
    session: requests.Session,
    url: str,
    root_dir: Path,
    source_folder: str,
    stem: str,
    timeout: int = 30,
) -> dict[str, Any] | None:
    if not url:
        return None
    response = request_with_retry(session, url, timeout=timeout)
    content = response.content
    try:
        # Reject oversized source images safely. Never disable Pillow's decompression-bomb
        # protection: a single huge ESA asset must not abort the entire source collection.
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(content)) as image:
                width, height = image.size
                if width * height > 40_000_000:
                    return None
                image.verify()
            with Image.open(BytesIO(content)) as image:
                image_format = (image.format or "").upper()
                width, height = image.size
                if width * height > 40_000_000:
                    return None
                image.load()
                image.convert("RGB")
    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
    ):
        return None

    extensions = {
        "JPEG": ".jpg",
        "JPG": ".jpg",
        "PNG": ".png",
        "WEBP": ".webp",
        "TIFF": ".tif",
        "BMP": ".bmp",
        "GIF": ".gif",
    }
    if image_format not in extensions:
        return None

    destination_dir = Path(root_dir) / "data" / "raw" / source_folder
    destination_dir.mkdir(parents=True, exist_ok=True)
    destination = destination_dir / f"{safe_filename(stem)}{extensions[image_format]}"
    destination.write_bytes(content)
    relative_path = destination.relative_to(root_dir).as_posix()
    return {
        "local_path": relative_path,
        "format": image_format,
        "width": width,
        "height": height,
        "sha256": hashlib.sha256(content).hexdigest(),
        "bytes": len(content),
    }


def request_with_retry(
    session: requests.Session,
    url: str,
    *,
    params: dict[str, Any] | None = None,
    timeout: int = 30,
    retries: int = 3,
    pause_seconds: float = 1.0,
) -> requests.Response:
    """GET with timeouts and bounded retries for transient connection errors."""
    last_error: Exception | None = None
    attempts = max(1, retries)
    for attempt in range(attempts):
        try:
            response = session.get(url, params=params, timeout=timeout)
            response.raise_for_status()
            return response
        except requests.RequestException as exc:
            last_error = exc
            if attempt + 1 >= attempts:
                break
            time.sleep(pause_seconds * (2**attempt))
    assert last_error is not None
    raise last_error


def make_session(
    user_agent: str = "space_analyzer/0.2 (academic research project)",
) -> requests.Session:
    session = requests.Session()
    session.headers.update(
        {"User-Agent": user_agent, "Accept": "application/json,text/html,image/*,*/*;q=0.8"}
    )
    return session
