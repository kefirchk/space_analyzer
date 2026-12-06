from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.collectors.common import write_json  # noqa: E402
from backend.app.normalization.quality import (
    add_exact_duplicate_flags,
    assess_record,
    find_perceptual_duplicate_candidates,
)  # noqa: E402

DATASET = ROOT / "data/processed/space_samples.json"


def main() -> int:
    if not DATASET.exists():
        print("Dataset not found. Run: python scripts/collect_multisource_samples.py")
        return 1
    payload = json.loads(DATASET.read_text(encoding="utf-8"))
    records = payload.get("records", [])
    csv_path = ROOT / "data/processed/manual_pair_review.csv"
    previous_reviews = {}
    if csv_path.exists():
        with csv_path.open("r", newline="", encoding="utf-8-sig") as file:
            previous_reviews = {
                row.get("sample_id", ""): row.get("pair_valid_manual", "")
                for row in csv.DictReader(file)
            }
    duplicate_groups = add_exact_duplicate_flags(records)
    perceptual_candidates = find_perceptual_duplicate_candidates(records, ROOT)
    issue_counts: Counter = Counter()
    source_counts: Counter = Counter()
    issues_by_record = []
    review_rows = []

    for record in records:
        source_counts[record.get("source", "unknown")] += 1
        manual_value = previous_reviews.get(str(record.get("sample_id")), "").strip().lower()
        quality = record.setdefault("quality", {})
        if manual_value in {"yes", "no"}:
            quality["pair_valid"] = manual_value == "yes"
            quality["review_required"] = False
        else:
            quality["review_required"] = True
        quality["pair_valid_manual"] = manual_value or None
        issues = assess_record(record, ROOT)
        issue_counts.update(issues)
        issues_by_record.append(
            {"sample_id": record.get("sample_id"), "source": record.get("source"), "issues": issues}
        )
        image = record.get("image") or {}
        metadata = record.get("metadata") or {}
        review_rows.append(
            {
                "sample_id": record.get("sample_id"),
                "source": record.get("source"),
                "title": record.get("title"),
                "description": record.get("description"),
                "source_page_url": record.get("source_page_url"),
                "local_path": image.get("local_path"),
                "credit": metadata.get("credit"),
                "issues": ";".join(issues),
                "pair_valid_manual": manual_value,
            }
        )

    payload["records"] = records
    write_json(DATASET, payload)
    report = {
        "record_count": len(records),
        "source_counts": dict(source_counts),
        "issue_counts": dict(issue_counts),
        "duplicate_sha256_groups": duplicate_groups,
        "duplicate_sha256_group_count": len(duplicate_groups),
        "perceptual_duplicate_candidates": perceptual_candidates,
        "records": issues_by_record,
        "manual_review_required": True,
        "note": "Pair relevance must be reviewed by a person; it is not inferred automatically.",
    }
    write_json(ROOT / "data/processed/quality_report.json", report)

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(
            file, fieldnames=list(review_rows[0].keys()) if review_rows else ["sample_id"]
        )
        writer.writeheader()
        writer.writerows(review_rows)

    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Manual review sheet: {csv_path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
