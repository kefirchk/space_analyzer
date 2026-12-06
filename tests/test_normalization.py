from backend.app.normalization.records import (
    clean_text,
    make_sample_id,
    normalize_date,
    normalize_record,
)


def test_clean_text_removes_html_and_decodes_entities():
    assert clean_text("<p>Galaxy &amp; nebula</p>") == "Galaxy & nebula"


def test_normalize_date_handles_iso_and_esa_release_date():
    assert normalize_date("2026-11-21T12:30:00Z") == "2026-11-21"
    assert normalize_date("16 January 2025, 20:15") == "2025-01-16"


def test_sample_id_is_stable_and_source_scoped():
    assert make_sample_id("nasa_apod", "123") == make_sample_id("nasa_apod", "123")
    assert make_sample_id("nasa_apod", "123") != make_sample_id("esa_hubble", "123")


def test_normalize_record_has_common_schema_and_preserves_source():
    record = normalize_record(
        source="nasa_apod",
        source_id="42",
        title="M 31",
        description="A detailed image description.",
        source_page_url="https://example.test/post",
        image_url="https://example.test/image.jpg",
        local_path="data/raw/apod/42.jpg",
        image_format="JPEG",
        image_width=100,
        image_height=80,
        image_sha256="abc",
        created_at="2026-01-02",
        keywords=["galaxy", " galaxy "],
    )
    assert record["source"] == "nasa_apod"
    assert record["date"] == "2026-01-02"
    assert record["keywords"] == ["galaxy"]
    assert record["image"]["format"] == "JPEG"
    assert record["quality"]["pair_valid"] is None
