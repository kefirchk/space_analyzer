"""Local binary image storage for astronomy materials.

MongoDB stores only a relative path and image metadata. The file bytes remain
on the local filesystem, which keeps documents small and makes backups explicit.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

_FORMAT_EXTENSIONS = {
    "JPEG": ".jpg",
    "JPG": ".jpg",
    "PNG": ".png",
    "WEBP": ".webp",
    "TIFF": ".tif",
    "TIF": ".tif",
    "BMP": ".bmp",
    "GIF": ".gif",
}


class LocalImageStorage:
    """Content-addressed local image store (one physical file per SHA-256)."""

    def __init__(self, project_root: Path, relative_dir: str = "data/storage/images") -> None:
        self.project_root = Path(project_root).resolve()
        relative = Path(relative_dir)
        if relative.is_absolute():
            raise ValueError("Image storage directory must be relative to the project root")
        self.relative_dir = relative
        self.storage_dir = (self.project_root / relative).resolve()
        if (
            self.project_root not in self.storage_dir.parents
            and self.storage_dir != self.project_root
        ):
            raise ValueError("Image storage directory must stay inside the project root")

    def store(
        self,
        source_path: str | Path,
        expected_sha256: str | None = None,
        image_format: str | None = None,
    ) -> dict[str, Any]:
        source = Path(source_path)
        if not source.is_absolute():
            source = self.project_root / source
        source = source.resolve()
        if not source.is_file():
            raise FileNotFoundError(f"Image file not found: {source}")

        digest = hashlib.sha256()
        with source.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        sha256 = digest.hexdigest()
        if expected_sha256 and sha256.lower() != str(expected_sha256).lower():
            raise ValueError(f"SHA-256 mismatch for image: {source}")

        normalized_format = (image_format or source.suffix.lstrip(".")).upper()
        extension = _FORMAT_EXTENSIONS.get(normalized_format, source.suffix.lower() or ".img")
        filename = f"{sha256}{extension}"
        destination = self.storage_dir / filename
        self.storage_dir.mkdir(parents=True, exist_ok=True)

        if not destination.exists():
            # Atomic replace prevents partially copied files if a process stops midway.
            fd, temp_name = tempfile.mkstemp(
                prefix=f".{sha256}.", suffix=".tmp", dir=self.storage_dir
            )
            os.close(fd)
            temp_path = Path(temp_name)
            try:
                shutil.copyfile(source, temp_path)
                os.replace(temp_path, destination)
            finally:
                temp_path.unlink(missing_ok=True)

        relative_path = destination.relative_to(self.project_root).as_posix()
        return {
            "backend": "local",
            "path": relative_path,
            "sha256": sha256,
            "size_bytes": destination.stat().st_size,
            "format": normalized_format,
        }

    def resolve(self, relative_path: str) -> Path:
        candidate = (self.project_root / relative_path).resolve()
        if self.project_root not in candidate.parents:
            raise ValueError("Requested image path is outside the project root")
        return candidate
