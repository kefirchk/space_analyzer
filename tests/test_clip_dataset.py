from backend.app.ml.clip_dataset import (
    BuildConfig,
    _assign_group_splits,
    _derive_series_key,
    _image_src,
    _is_usable_caption,
    _make_clip_text,
)


def test_default_split_sizes_sum_to_target():
    config = BuildConfig()
    config.validate()
    assert config.train_count + config.validation_count + config.test_count == 1400


def test_caption_filter_rejects_short_and_prompt_like_text():
    config = BuildConfig(min_caption_chars=30, min_caption_words=5)
    assert not _is_usable_caption("What is in this picture?", config)
    assert not _is_usable_caption("Short caption.", config)
    assert _is_usable_caption(
        "The spiral galaxy contains a bright central region and extended curved arms.", config
    )


def test_clip_text_uses_explanation_not_credit_line():
    caption = (
        "The Orion Nebula Picture Credit: NASA / ESA Explanation: "
        "The Orion Nebula is a star-forming region located in the constellation Orion."
    )
    text = _make_clip_text(caption)
    assert "NASA" not in text
    assert "The Orion Nebula" in text
    assert "star-forming region" in text


def test_conversation_is_not_needed_to_create_caption():
    # Builder only uses caption; question/answer extraction is intentionally absent.
    assert (
        _make_clip_text("A bright spiral galaxy with a luminous core and curved arms.")
        == "A bright spiral galaxy with a luminous core and curved arms."
    )


def test_image_src_accepts_dataset_viewer_shape():
    assert (
        _image_src({"src": "https://example.org/image.jpg", "width": 200})
        == "https://example.org/image.jpg"
    )
    assert _image_src(None) == ""


def test_group_split_never_leaks_a_series_group():
    records = []
    for index in range(20):
        records.append(
            {
                "series_key": f"series-{index // 2}",
                "image_sha256": f"sha-{index}",
                "phash": f"{index:016x}",
            }
        )
    config = BuildConfig(
        target_total=20, train_count=14, validation_count=3, test_count=3, near_duplicate_distance=0
    )
    _assign_group_splits(records, config)
    seen = {}
    for record in records:
        group = record["group_id"]
        if group in seen:
            assert seen[group] == record["split"]
        seen[group] = record["split"]


def test_series_key_prefers_explicit_heading():
    caption = "The Orion Nebula Picture Credit: NASA Explanation: A star-forming region."
    assert (
        _derive_series_key(caption, "https://example.org/img/abc.jpg", "apod")
        == "apod:orion_nebula"
    )


def test_series_key_falls_back_to_source_filename_without_heading():
    assert (
        _derive_series_key(
            "A long descriptive sentence about a colourful nebula and nearby stars.",
            "https://example.org/images/target_01.jpg",
            "hst",
        )
        == "hst:target_01"
    )


def test_series_key_uses_record_id_when_url_has_no_path():
    assert (
        _derive_series_key(
            "Caption without heading marker and long explanation text.", "", "eso", "record-42"
        )
        == "eso:record-42"
    )


def test_build_dataset_writes_reproducible_splits_and_manifests(tmp_path, monkeypatch):
    import hashlib
    import json

    from backend.app.ml import clip_dataset

    rows = []
    for index in range(20):
        caption = (
            f"Astronomical Target {index} Picture Credit: Observatory Explanation: "
            "This astronomical image shows a distant galaxy with a luminous core, "
            "curved spiral arms, surrounding stars, and faint clouds of interstellar gas."
        )
        rows.append(
            {
                "id": f"record-{index:03d}",
                "caption": caption,
                "conversation": {
                    "from": ["human", "astrollava"],
                    "value": ["What is shown?", "A galaxy."],
                },
                "image": {"src": f"https://example.org/{index}.jpg"},
                "url": f"https://example.org/astronomy/target_{index}.jpg",
                "corpus": "apod" if index % 2 else "hubble",
                "credit": "Test observatory",
            }
        )

    def fake_rows(_session, offset, _cfg):
        return {
            "num_rows_total": 20,
            "features": [
                {"name": name}
                for name in ("image", "id", "caption", "conversation", "url", "corpus", "credit")
            ],
            "rows": [{"row": row} for row in rows[offset : offset + 10]],
        }

    def fake_download(_session, _src, destination, _cfg):
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(b"test-image")
        digest = hashlib.sha256(destination.name.encode()).hexdigest()
        phash = f"{int(digest[:16], 16):016x}"
        return digest, phash, 640, 480, 640, 480

    monkeypatch.setattr(clip_dataset, "_request_rows", fake_rows)
    monkeypatch.setattr(clip_dataset, "_download_and_prepare_image", fake_download)
    config = BuildConfig(
        target_total=10,
        train_count=6,
        validation_count=2,
        test_count=2,
        page_size=10,
        max_scan_rows=20,
        near_duplicate_distance=0,
    )
    report = clip_dataset.build_dataset(tmp_path / "astrollava", config)

    assert report["actual_total"] == 10
    assert report["group_overlap_free"] is True
    assert sum(report["actual_split_counts"].values()) == 10
    for split in ("train", "validation", "test"):
        split_file = tmp_path / "astrollava" / f"{split}.jsonl"
        assert split_file.exists()
        assert (
            len(split_file.read_text(encoding="utf-8").splitlines())
            == report["actual_split_counts"][split]
        )
    assert (tmp_path / "astrollava" / "manifest.csv").exists()
    assert (tmp_path / "astrollava" / "pair_review.csv").exists()
    manifest = [
        json.loads(line)
        for line in (tmp_path / "astrollava" / "manifest.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert all(record["conversation_used_as_caption"] is False for record in manifest)
    assert all(record["clip_text"] for record in manifest)
