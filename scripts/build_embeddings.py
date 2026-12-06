import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.services.embeddings import compute_embeddings


def main():
    parser = argparse.ArgumentParser(
        description="Build CLIP image/text embeddings for MongoDB catalog"
    )
    parser.add_argument("--version", default="finetuned")
    parser.add_argument("--artifact-path", default="models/space_clip_finetuned")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--no-activate", action="store_true")
    args = parser.parse_args()
    result = compute_embeddings(
        model_version=args.version,
        artifact_path=args.artifact_path,
        batch_size=args.batch_size,
        activate=not args.no_activate,
    )
    print(result)


if __name__ == "__main__":
    main()
