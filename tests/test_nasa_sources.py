from backend.app.collectors.nasa_sources import _extract_html_image


def test_apod_html_image_extraction():
    assert (
        _extract_html_image('<div><img src="https://example.test/apod.jpg" /></div>')
        == "https://example.test/apod.jpg"
    )


def test_apod_html_image_empty_for_missing_image():
    assert _extract_html_image("<p>No media included</p>") == ""


def test_apod_collector_uses_hdurl_and_skips_video(tmp_path, monkeypatch):
    import backend.app.collectors.nasa_sources as module
    from backend.app.collectors.nasa_sources import NASACollector

    collector = NASACollector(tmp_path)
    collector._get_json = lambda *args, **kwargs: [
        {
            "post_id": 101,
            "date": "2026-11-20",
            "title": "A galaxy",
            "media_type": "image",
            "explanation": "A detailed description of this galaxy and its visible spiral arms.",
            "permalink": "https://science.nasa.gov/post/",
            "url": "https://science.nasa.gov/post/",
            "hdurl": "https://assets.nasa.gov/galaxy.jpg",
            "credit": "NASA",
        },
        {
            "post_id": 102,
            "media_type": "video",
            "title": "Video",
            "hdurl": "https://example.test/video.mp4",
        },
    ]
    monkeypatch.setattr(
        module,
        "verify_and_save_image",
        lambda *args, **kwargs: {
            "local_path": "data/raw/apod/101.jpg",
            "format": "JPEG",
            "width": 100,
            "height": 80,
            "sha256": "abc123",
            "bytes": 1000,
        },
    )
    records = collector.collect_apod(limit=3)
    assert len(records) == 1
    assert records[0]["image"]["original_url"] == "https://assets.nasa.gov/galaxy.jpg"
    assert records[0]["source_page_url"] == "https://science.nasa.gov/post/"
    assert records[0]["source"] == "nasa_apod"
