from pathlib import Path

from PIL import Image

from backend.app.normalization.quality import add_exact_duplicate_flags, assess_record


def test_quality_flags_short_description_and_unreviewed_pair(tmp_path: Path):
    image_path = tmp_path / "sample.jpg"
    Image.new("RGB", (12, 12), "black").save(image_path)
    record = {
        "title": "Galaxy",
        "description": "A small galaxy.",
        "source_page_url": "https://example.test",
        "media_type": "image",
        "image": {"local_path": "sample.jpg", "original_url": "https://example.test/image.jpg"},
        "quality": {"pair_valid": None},
        "metadata": {},
        "source": "nasa_apod",
    }
    issues = assess_record(record, tmp_path)
    assert "short_description_review" in issues
    assert "pair_requires_manual_review" in issues


def test_exact_duplicates_are_marked_without_deleting_records():
    records = [
        {"sample_id": "one", "image": {"sha256": "same"}, "quality": {}},
        {"sample_id": "two", "image": {"sha256": "same"}, "quality": {}},
    ]
    groups = add_exact_duplicate_flags(records)
    assert groups == [["one", "two"]]
    assert len(records) == 2
    assert all(record["quality"]["duplicate_sha256"] for record in records)
