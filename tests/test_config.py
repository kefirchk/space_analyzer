from backend.app.core.config import settings


def test_default_clip_model():
    assert settings.clip_model_id == "openai/clip-vit-base-patch32"


def test_nasa_library_base_url():
    assert settings.nasa_library_api_base.startswith("https://images-api.nasa.gov")


def test_page_size_is_positive():
    assert settings.nasa_library_page_size > 0
