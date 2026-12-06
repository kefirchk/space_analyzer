from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.collectors.common import write_json  # noqa: E402
from backend.app.collectors.esa_hubble import ESAHubbleCollector  # noqa: E402
from backend.app.collectors.nasa_sources import DEFAULT_KEYWORDS, NASACollector  # noqa: E402
from backend.app.normalization.quality import add_exact_duplicate_flags, assess_record  # noqa: E402


def _collect_source(name: str, action, errors: list[dict]) -> list[dict]:
    try:
        records = action()
        print(f"[{name}] collected and verified: {len(records)}")
        return records
    except Exception as exc:  # retain results from other sources when one source is unavailable
        message = f"{type(exc).__name__}: {exc}"
        print(f"[{name}] ERROR: {message}")
        errors.append({"source": name, "error": message})
        return []


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Collect a small multi-source astronomy image/text sample"
    )
    parser.add_argument("--library-count", type=int, default=10)
    parser.add_argument("--apod-count", type=int, default=8)
    parser.add_argument("--esa-count", type=int, default=8)
    parser.add_argument(
        "--page-size", type=int, default=int(os.getenv("NASA_LIBRARY_PAGE_SIZE", "10"))
    )
    parser.add_argument("--skip-library", action="store_true")
    parser.add_argument("--skip-apod", action="store_true")
    parser.add_argument("--skip-esa", action="store_true")
    args = parser.parse_args()

    nasa = NASACollector(ROOT)
    esa = ESAHubbleCollector(ROOT)
    errors: list[dict] = []
    records: list[dict] = []
    actual: Counter = Counter()

    if not args.skip_library and args.library_count > 0:
        keywords = tuple(
            item.strip()
            for item in os.getenv("NASA_SEARCH_KEYWORDS", ",".join(DEFAULT_KEYWORDS)).split(",")
            if item.strip()
        )
        result = _collect_source(
            "NASA Image and Video Library",
            lambda: nasa.collect_library(
                keywords=keywords, per_keyword=args.page_size, target=args.library_count
            ),
            errors,
        )
        records.extend(result)
        actual["nasa_image_library"] = len(result)

    if not args.skip_apod and args.apod_count > 0:
        result = _collect_source(
            "NASA APOD", lambda: nasa.collect_apod(limit=args.apod_count), errors
        )
        records.extend(result)
        actual["nasa_apod"] = len(result)

    if not args.skip_esa and args.esa_count > 0:
        esa_keywords = tuple(
            item.strip()
            for item in os.getenv("ESA_SEARCH_KEYWORDS", "galaxy,nebula,star cluster").split(",")
            if item.strip()
        )
        result = _collect_source(
            "ESA/Hubble",
            lambda: esa.collect(
                keywords=esa_keywords, target=args.esa_count, per_keyword=args.page_size
            ),
            errors,
        )
        records.extend(result)
        actual["esa_hubble"] = len(result)

    duplicate_groups = add_exact_duplicate_flags(records)
    issues = []
    for record in records:
        record_issues = assess_record(record, ROOT)
        issues.append(
            {
                "sample_id": record.get("sample_id"),
                "source": record.get("source"),
                "issues": record_issues,
            }
        )

    output = ROOT / "data/processed/space_samples.json"
    payload = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "project": "space_analyzer",
        "schema_version": "1.0",
        "targets": {
            "nasa_image_library": 0 if args.skip_library else args.library_count,
            "nasa_apod": 0 if args.skip_apod else args.apod_count,
            "esa_hubble": 0 if args.skip_esa else args.esa_count,
        },
        "actual": {**dict(actual), "total": len(records)},
        "collection_errors": errors,
        "records": records,
    }
    write_json(output, payload)

    report = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "record_count": len(records),
        "source_counts": dict(Counter(record.get("source", "unknown") for record in records)),
        "duplicate_sha256_groups": duplicate_groups,
        "records_with_quality_flags": sum(bool(item["issues"]) for item in issues),
        "collection_errors": errors,
        "records": issues,
    }
    write_json(ROOT / "data/processed/quality_report.json", report)

    print(f"\nSaved normalized records: {output.relative_to(ROOT)}")
    print("Saved quality report: data/processed/quality_report.json")
    print(json.dumps(report["source_counts"], ensure_ascii=False, indent=2))
    expected = sum(payload["targets"].values())
    if len(records) < expected or errors:
        print(
            "WARNING: sample target not met or at least one source failed. Inspect collection_errors and quality_report.json."
        )
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
