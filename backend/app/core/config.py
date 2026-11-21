"""Project configuration loaded from environment variables and .env."""

from dataclasses import dataclass
import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[3]
load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    nasa_api_key: str = os.getenv("NASA_API_KEY", "")
    nasa_library_api_base: str = os.getenv(
        "NASA_LIBRARY_API_BASE", "https://images-api.nasa.gov"
    )
    nasa_library_page_size: int = int(os.getenv("NASA_LIBRARY_PAGE_SIZE", "50"))
    nasa_search_query: str = os.getenv("NASA_SEARCH_QUERY", "nebula")
    mongodb_uri: str = os.getenv("MONGODB_URI", "mongodb://localhost:27017/")
    mongodb_database: str = os.getenv("MONGODB_DATABASE", "cosmic_analyzer")
    mongodb_collection: str = os.getenv("MONGODB_COLLECTION", "space_assets")
    clip_model_id: str = os.getenv(
        "CLIP_MODEL_ID", "openai/clip-vit-base-patch32"
    )
    device: str = os.getenv("DEVICE", "auto")
    data_dir: Path = PROJECT_ROOT / os.getenv("DATA_DIR", "data")
    image_dir: Path = PROJECT_ROOT / os.getenv("IMAGE_DIR", "data/raw")
    max_downloads_per_run: int = int(os.getenv("MAX_DOWNLOADS_PER_RUN", "100"))


settings = Settings()
