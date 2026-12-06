from bs4 import BeautifulSoup

from backend.app.collectors.esa_hubble import _choose_image_url, _image_description, _label_value


def test_esa_parses_image_description_and_fullsize_image_link():
    html = """
    <html><head><meta property="og:title" content="A galaxy | ESA/Hubble" /></head>
    <body><h1>A galaxy</h1>
      <p>[Image Description: A spiral galaxy with a bright central core and curved arms against a dark field of stars.]</p>
      <div><a href="https://cdn.example.test/galaxy_large.jpg">Large JPEG</a></div>
      <div>Credit: ESA/Hubble &amp; NASA</div>
    </body></html>
    """
    soup = BeautifulSoup(html, "html.parser")
    assert "spiral galaxy" in _image_description(soup).lower()
    assert (
        _choose_image_url(soup, "https://esahubble.org/images/test/")
        == "https://cdn.example.test/galaxy_large.jpg"
    )


def test_esa_label_parser_extracts_release_date_and_type():
    soup = BeautifulSoup(
        "<div>Release date: 16 January 2025, 20:15</div><div>Type: | Observation</div>",
        "html.parser",
    )
    assert "16 January 2025" in _label_value(soup, "Release date")
    assert _label_value(soup, "Type").strip(" |:") == "Observation"


def test_esa_search_finds_detail_pages(tmp_path, monkeypatch):
    from backend.app.collectors.esa_hubble import ESAHubbleCollector

    collector = ESAHubbleCollector(tmp_path)
    soup = BeautifulSoup(
        """
        <a href="/images/heic2501b/">Andromeda</a>
        <a href="/images/potw2447a/">Galaxy</a>
        <a href="/images/archive/search/">Search</a>
        <a href="https://example.test/videos/video1/">Video</a>
    """,
        "html.parser",
    )
    monkeypatch.setattr(
        collector,
        "_get_soup",
        lambda *args, **kwargs: (
            soup,
            "https://esahubble.org/images/archive/category/galaxies/page/1/",
        ),
    )
    urls = collector.search_image_pages("galaxy")
    assert urls == [
        "https://esahubble.org/images/heic2501b/",
        "https://esahubble.org/images/potw2447a/",
    ]


def test_esa_get_soup_accepts_rss_content_type(tmp_path):
    from backend.app.collectors.esa_hubble import ESAHubbleCollector

    class FakeResponse:
        url = "https://esahubble.org/images/feed/"
        headers = {"content-type": "application/rss+xml; charset=utf-8"}
        text = "<rss><channel><item><title>Galaxy</title><link>https://esahubble.org/images/test/</link></item></channel></rss>"

        def raise_for_status(self):
            pass

    class FakeSession:
        def get(self, *args, **kwargs):
            return FakeResponse()

    collector = ESAHubbleCollector(tmp_path, session=FakeSession())
    soup, final_url = collector._get_soup("https://esahubble.org/images/feed/")
    assert soup.find("item") is not None
    assert soup.find("link").get("href") == "https://esahubble.org/images/test/"
    assert final_url.endswith("/images/feed/")


def test_esa_search_parses_rss_feed_items(tmp_path, monkeypatch):
    from backend.app.collectors.esa_hubble import ESAHubbleCollector

    collector = ESAHubbleCollector(tmp_path)
    feed = BeautifulSoup(
        """
      <rss><channel>
        <item><title>Spiral Galaxy NGC 1234</title><description>A distant galaxy</description><link href="https://esahubble.org/images/heic2501b/" /></item>
        <item><title>Jupiter</title><description>Planet observation</description><link href="https://esahubble.org/images/potw2447a/" /></item>
      </channel></rss>
    """,
        "html.parser",
    )
    monkeypatch.setattr(
        collector, "_get_soup", lambda *args, **kwargs: (feed, "https://esahubble.org/images/feed/")
    )
    urls = collector.search_image_pages("galaxy")
    assert urls == ["https://esahubble.org/images/heic2501b/"]


def test_esa_archive_url_uses_paginated_html_archive(tmp_path, monkeypatch):
    from backend.app.collectors.esa_hubble import ESAHubbleCollector

    monkeypatch.setenv("ESA_HUBBLE_SEARCH_URL", "https://esahubble.org/images/feed/")
    collector = ESAHubbleCollector(tmp_path)
    assert (
        collector._archive_page_url(2, "galaxy")
        == "https://esahubble.org/images/archive/category/galaxies/page/2/"
    )
    assert (
        collector._archive_page_url(1, "nebula")
        == "https://esahubble.org/images/archive/category/nebulae/page/1/"
    )
    assert (
        collector._archive_page_url(3, "star cluster")
        == "https://esahubble.org/images/archive/category/starclusters/page/3/"
    )


def test_esa_keyword_matching_handles_plural_and_related_cluster_terms(tmp_path):
    from backend.app.collectors.esa_hubble import ESAHubbleCollector

    assert ESAHubbleCollector._matches_keyword({"title": "Hubble sees galaxies galore"}, "galaxy")
    assert ESAHubbleCollector._matches_keyword(
        {"description": "A field of bright nebulae"}, "nebula"
    )
    assert ESAHubbleCollector._matches_keyword(
        {"title": "A globular cluster in the Milky Way"}, "star cluster"
    )
    assert not ESAHubbleCollector._matches_keyword({"title": "Jupiter and Europa"}, "galaxy")


def test_esa_category_page_links_are_extracted(tmp_path, monkeypatch):
    from backend.app.collectors.esa_hubble import ESAHubbleCollector

    collector = ESAHubbleCollector(tmp_path)
    soup = BeautifulSoup(
        """
      <html><body>
        <a href="/images/heic2501a/">Galaxy NGC 2525</a>
        <a href="/images/potw2512a/">Antennae Galaxies reloaded</a>
        <a href="/images/archive/category/galaxies/page/2/">Next</a>
      </body></html>
    """,
        "html.parser",
    )
    requested = []

    def fake_get_soup(url, params=None):
        requested.append(url)
        return soup, url

    monkeypatch.setattr(collector, "_get_soup", fake_get_soup)
    urls = collector.search_image_pages("galaxy", page=1)
    assert requested == ["https://esahubble.org/images/archive/category/galaxies/page/1/"]
    assert urls == [
        "https://esahubble.org/images/heic2501a/",
        "https://esahubble.org/images/potw2512a/",
    ]


def test_esa_extracts_client_rendered_archive_cards(tmp_path, monkeypatch):
    from backend.app.collectors.esa_hubble import ESAHubbleCollector

    collector = ESAHubbleCollector(tmp_path)
    soup = BeautifulSoup(
        """
      <html><body>
        <a href="/images/viewall/">View All</a>
        <script>
          var images = [
            { id: 'heic1509a', title: 'Westerlund 2', width: 8919,
              src: 'https://cdn.esahubble.org/archives/images/thumb300y/heic1509a.jpg',
              url: '/images/heic1509a/', potw: '' },
            { id: 'heic0715a', title: 'Extreme star cluster', width: 3885,
              src: 'https://cdn.esahubble.org/archives/images/thumb300y/heic0715a.jpg',
              url: '/images/heic0715a/', potw: '' }
          ];
        </script>
        <div class="image-list"></div>
      </body></html>
    """,
        "html.parser",
    )
    monkeypatch.setattr(
        collector,
        "_get_soup",
        lambda *args, **kwargs: (
            soup,
            "https://esahubble.org/images/archive/category/starclusters/page/1/",
        ),
    )
    urls = collector.search_image_pages("star cluster", page=1)
    assert urls == [
        "https://esahubble.org/images/heic1509a/",
        "https://esahubble.org/images/heic0715a/",
    ]
