"""Typed project settings loaded from the repository .env file."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[3]
load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    nasa_library_api_base: str = os.getenv("NASA_LIBRARY_API_BASE", "https://images-api.nasa.gov")
    nasa_library_page_size: int = int(os.getenv("NASA_LIBRARY_PAGE_SIZE", "10"))
    nasa_search_keywords: str = os.getenv(
        "NASA_SEARCH_KEYWORDS", "galaxy,nebula,asteroid,comet,planet"
    )
    nasa_apod_api_base: str = os.getenv(
        "NASA_APOD_API_BASE", "https://science.nasa.gov/wp-json/wp/v2/apod-basic"
    )
    esa_hubble_base_url: str = os.getenv("ESA_HUBBLE_BASE_URL", "https://esahubble.org")
    esa_hubble_search_url: str = os.getenv(
        "ESA_HUBBLE_SEARCH_URL", "https://esahubble.org/images/archive/search/"
    )
    mongodb_uri: str = os.getenv("MONGODB_URI", "mongodb://localhost:27017/")
    mongodb_database: str = os.getenv("MONGODB_DATABASE", "space_analyzer")
    mongodb_collection: str = os.getenv(
        "MONGODB_COLLECTION", "space_assets"
    )  # legacy compatibility
    image_storage_dir: str = os.getenv("IMAGE_STORAGE_DIR", "data/storage/images")
    clip_model_id: str = os.getenv("CLIP_MODEL_ID", "openai/clip-vit-base-patch32")
    clip_model_version: str = os.getenv("CLIP_MODEL_VERSION", "finetuned")
    clip_artifact_path: str = os.getenv("CLIP_ARTIFACT_PATH", "models/space_clip_finetuned")
    device: str = os.getenv("DEVICE", "auto")
    backend_api_url: str = os.getenv("BACKEND_API_URL", "http://127.0.0.1:8000")
    data_dir: Path = PROJECT_ROOT / os.getenv("DATA_DIR", "data")
    image_dir: Path = PROJECT_ROOT / os.getenv("IMAGE_DIR", "data/raw")
    request_timeout: int = int(os.getenv("REQUEST_TIMEOUT", "30"))
    max_downloads_per_run: int = int(os.getenv("MAX_DOWNLOADS_PER_RUN", "100"))


settings = Settings()
