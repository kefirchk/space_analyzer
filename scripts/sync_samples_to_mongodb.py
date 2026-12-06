from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path, PureWindowsPath
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.core.config import settings  # noqa: E402
from backend.app.database.file_storage import LocalImageStorage  # noqa: E402
from backend.app.database.mongo import MongoRepository  # noqa: E402


def _read_payload(path: Path) -> tuple[Any, str]:
    text = path.read_text(encoding="utf-8", errors="replace")
    if path.suffix.lower() == ".json":
        try:
            return json.loads(text), "json"
        except json.JSONDecodeError:
            return text, "text"
    if path.suffix.lower() in {".html", ".htm", ".xml"}:
        return text, "html"
    return text, "text"


def _resolve_project_path(value: str) -> Path:
    """Resolve paths from both relative records and legacy absolute Windows paths."""
    path = Path(value)
    if path.is_absolute() and path.is_file():
        return path

    # Earlier collector versions could write absolute D:\... paths into JSON.
    # If a project was moved, reconstruct the portable suffix after data/raw.
    windows_parts = PureWindowsPath(str(value)).parts
    normalized_parts = [part.lower() for part in windows_parts]
    if "data" in normalized_parts and "raw" in normalized_parts:
        data_index = normalized_parts.index("data")
        normalized_parts.index("raw", data_index + 1)  # get raw_index
        portable = Path(*windows_parts[data_index:])
        candidate = ROOT / portable
        if candidate.is_file():
            return candidate

    candidate = ROOT / path
    return candidate


def _raw_items(record: dict[str, Any]) -> list[tuple[str, str]]:
    metadata = record.get("metadata") or {}
    candidates: list[tuple[str, str]] = []
    raw_record = metadata.get("raw_metadata_path")
    if raw_record:
        suffix = Path(str(raw_record)).suffix.lower()
        raw_type = "detail_html" if suffix in {".html", ".htm"} else "record"
        candidates.append((raw_type, str(raw_record)))
    manifest = metadata.get("manifest_path")
    if manifest:
        candidates.append(("manifest", str(manifest)))
    seen: set[str] = set()
    result = []
    for kind, path in candidates:
        if path not in seen:
            result.append((kind, path))
            seen.add(path)
    return result


def sync_records(
    records: list[dict[str, Any]], repository: MongoRepository, storage: LocalImageStorage
) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    failures: list[dict[str, str]] = []

    for record in records:
        source = str(record.get("source", "unknown"))
        source_id = str(record.get("source_id", ""))
        if not source_id:
            counts["skipped_missing_source_id"] += 1
            continue

        for payload_type, raw_path in _raw_items(record):
            path = _resolve_project_path(raw_path)
            if not path.is_file():
                counts["raw_files_missing"] += 1
                continue
            try:
                payload, payload_format = _read_payload(path)
                # BSON documents are limited to 16 MiB. Large raw payloads remain
                # in their original file and MongoDB stores the path and metadata.
                encoded = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
                external = len(encoded) > 8 * 1024 * 1024
                repository.upsert_raw_material(
                    source=source,
                    source_id=source_id,
                    payload_type=payload_type,
                    payload=None if external else payload,
                    payload_format=payload_format,
                    source_page_url=record.get("source_page_url"),
                    raw_path=(
                        path.relative_to(ROOT).as_posix()
                        if ROOT == path or ROOT in path.parents
                        else str(path)
                    ),
                    payload_external=external,
                )
                counts[f"raw_{payload_type}"] += 1
            except (OSError, ValueError, TypeError) as exc:
                failures.append(
                    {
                        "sample_id": str(record.get("sample_id", "")),
                        "stage": "raw",
                        "error": str(exc),
                    }
                )
                counts["raw_errors"] += 1

        image = record.get("image") or {}
        source_image_path = image.get("local_path")
        if not source_image_path:
            counts["materials_skipped_no_image_path"] += 1
            continue
        try:
            stored = storage.store(
                source_image_path,
                expected_sha256=image.get("sha256") or None,
                image_format=image.get("format") or None,
            )
            material = json.loads(json.dumps(record, ensure_ascii=False))
            material_image = material.setdefault("image", {})
            material_image["source_local_path"] = source_image_path
            material_image["local_path"] = stored["path"]
            material_image["storage_backend"] = stored["backend"]
            material_image["storage_size_bytes"] = stored["size_bytes"]
            material_image["sha256"] = stored["sha256"]
            result = repository.upsert_material(material)
            if getattr(result, "upserted_id", None) is not None:
                counts["materials_inserted"] += 1
            elif getattr(result, "modified_count", 0):
                counts["materials_updated"] += 1
            else:
                counts["materials_unchanged"] += 1
        except (OSError, ValueError, KeyError) as exc:
            failures.append(
                {
                    "sample_id": str(record.get("sample_id", "")),
                    "stage": "material",
                    "error": str(exc),
                }
            )
            counts["materials_errors"] += 1

    return {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "processed_records": len(records),
        "counts": dict(counts),
        "failures": failures,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Import normalized samples and raw responses into MongoDB"
    )
    parser.add_argument("--input", default="data/processed/space_samples.json")
    parser.add_argument(
        "--limit", type=int, default=0, help="Optional maximum number of records (0 = all)"
    )
    args = parser.parse_args()

    input_path = _resolve_project_path(args.input)
    if not input_path.is_file():
        print(f"Input file not found: {input_path}", file=sys.stderr)
        return 2
    payload = json.loads(input_path.read_text(encoding="utf-8"))
    records = payload.get("records", [])
    if args.limit > 0:
        records = records[: args.limit]

    repository = None
    try:
        repository = MongoRepository.connect()
        storage = LocalImageStorage(ROOT, settings.image_storage_dir)
        report = sync_records(records, repository, storage)
        output_path = ROOT / "data/processed/mongodb_sync_report.json"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False, indent=2))
        print(f"Saved report: {output_path.relative_to(ROOT)}")
        return 1 if report["failures"] else 0
    except Exception as exc:
        print(f"MongoDB import failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    finally:
        if repository is not None:
            repository.close()


if __name__ == "__main__":
    raise SystemExit(main())
