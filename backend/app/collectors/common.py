"""Shared HTTP, image verification and raw-response utilities."""
from __future__ import annotations

from io import BytesIO
import hashlib
import json
from pathlib import Path
import re
from typing import Any
from urllib.parse import urlparse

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
    response = session.get(url, timeout=timeout)
    response.raise_for_status()
    content = response.content
    try:
        with Image.open(BytesIO(content)) as image:
            image.verify()
        with Image.open(BytesIO(content)) as image:
            image_format = (image.format or "").upper()
            width, height = image.size
            # Ensure the file can be decoded and converted by the downstream image pipeline.
            image.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError):
        return None

    extensions = {
        "JPEG": ".jpg", "JPG": ".jpg", "PNG": ".png", "WEBP": ".webp",
        "TIFF": ".tif", "BMP": ".bmp", "GIF": ".gif",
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


def make_session(user_agent: str = "space_analyzer/0.2 (academic research project)") -> requests.Session:
    session = requests.Session()
    session.headers.update({"User-Agent": user_agent, "Accept": "application/json,text/html,image/*,*/*;q=0.8"})
    return session
