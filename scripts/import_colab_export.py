import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import hashlib
import json
import shutil
import zipfile

import pandas as pd
from PIL import Image

from backend.app.core.config import PROJECT_ROOT, settings
from backend.app.database.mongo import MongoRepository
from backend.app.normalization.records import clean_text, make_sample_id


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Import Colab CLIP export into Space Analyzer")
    parser.add_argument("archive", type=Path, help="space_analyzer_colab_export.zip")
    parser.add_argument("--model-version", default="finetuned")
    parser.add_argument("--model-dir", default="models/space_clip_finetuned")
    parser.add_argument(
        "--activate",
        action="store_true",
        help="Activate model after import (embeddings must exist first)",
    )
    args = parser.parse_args()
    archive = args.archive.resolve()
    if not archive.is_file():
        raise FileNotFoundError(archive)
    staging = PROJECT_ROOT / "data" / "colab_import_staging"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zf:
        bad = zf.testzip()
        if bad:
            raise RuntimeError(f"Archive integrity check failed at {bad}")
        zf.extractall(staging)
    manifest_path = staging / "catalog_manifest.csv"
    model_source = staging / "clip_model"
    if not manifest_path.is_file() or not (model_source / "config.json").is_file():
        raise RuntimeError("Archive must contain catalog_manifest.csv and clip_model/config.json")
    manifest = pd.read_csv(manifest_path).fillna("")
    model_target = PROJECT_ROOT / args.model_dir
    if model_target.exists():
        shutil.rmtree(model_target)
    model_target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(model_source, model_target)
    image_root = staging / "images"
    storage_root = PROJECT_ROOT / settings.image_storage_dir
    storage_root.mkdir(parents=True, exist_ok=True)
    repo = MongoRepository.connect()
    imported = skipped = 0
    try:
        for row in manifest.to_dict("records"):
            relative = Path(str(row.get("image_path", "")))
            source_image = (staging / relative).resolve()
            if not source_image.is_file() or image_root.resolve() not in source_image.parents:
                skipped += 1
                continue
            digest = str(row.get("sha256") or sha256_file(source_image))
            suffix = source_image.suffix.lower() or ".jpg"
            stored = storage_root / f"colab_{digest[:20]}{suffix}"
            if not stored.exists():
                shutil.copy2(source_image, stored)
            try:
                with Image.open(stored) as im:
                    width, height = im.size
                    fmt = im.format or suffix.lstrip(".").upper()
            except OSError:
                skipped += 1
                continue
            source = clean_text(row.get("source") or "AstroLLaVA") or "AstroLLaVA"
            source_id = str(row.get("nasa_id") or row.get("source_id") or digest[:24])
            sample_id = make_sample_id(source, source_id)
            title = (
                clean_text(row.get("title"))
                or clean_text(row.get("object_name"))
                or f"Astronomical image {source_id}"
            )
            caption = clean_text(
                row.get("caption_for_training") or row.get("caption") or row.get("original_caption")
            )
            corpus = clean_text(row.get("corpus"))
            record = {
                "schema_version": "1.0",
                "sample_id": sample_id,
                "source": source,
                "source_id": source_id,
                "title": title,
                "description_original": str(
                    row.get("original_caption") or row.get("caption") or caption
                ),
                "description": caption,
                "date": clean_text(row.get("date")) or None,
                "language": "en",
                "keywords": [corpus] if corpus else [],
                "media_type": "image",
                "source_page_url": clean_text(row.get("source_url")),
                "image": {
                    "original_url": clean_text(row.get("source_url")),
                    "local_path": str(stored.relative_to(PROJECT_ROOT)),
                    "storage_path": str(stored.relative_to(PROJECT_ROOT)),
                    "format": fmt,
                    "width": int(width),
                    "height": int(height),
                    "sha256": digest,
                },
                "metadata": {
                    "corpus": corpus,
                    "license": clean_text(row.get("license")),
                    "colab_export": True,
                    "caption_for_training": caption,
                },
                "quality": {
                    "image_valid": True,
                    "description_valid": bool(caption),
                    "pair_valid": None,
                    "duplicate_sha256": False,
                    "review_required": True,
                },
                "collected_at_utc": clean_text(row.get("collected_at_utc")) or None,
            }
            repo.upsert_material(record)
            imported += 1
        repo.upsert_model_version(
            model_name="openai/clip-vit-base-patch32",
            version=args.model_version,
            status="registered",
            artifact_path=str(model_target.relative_to(PROJECT_ROOT)),
            config={
                "source": "Google Colab export",
                "weights_sha256": sha256_file(next(model_target.glob("*.safetensors")))
                if list(model_target.glob("*.safetensors"))
                else None,
            },
            notes="Fine-tuned CLIP imported from Colab. Generate embeddings before activation.",
        )
        if args.activate:
            embedding_count = repo.embeddings.count_documents(
                {
                    "model_name": "openai/clip-vit-base-patch32",
                    "model_version": args.model_version,
                    "modality": "image",
                }
            )
            if embedding_count == 0:
                raise RuntimeError(
                    "No image embeddings found for this model version. Run scripts/build_embeddings.py first, then activate."
                )
            repo.set_active_model("openai/clip-vit-base-patch32", args.model_version)
    finally:
        repo.close()
    print(
        json.dumps(
            {
                "imported": imported,
                "skipped": skipped,
                "model_dir": str(model_target),
                "model_version": args.model_version,
                "next_step": "python scripts/build_embeddings.py --version finetuned --activate",
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
