from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.database.mongo import COLLECTION_NAMES, MongoRepository  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Initialize the space_analyzer MongoDB database")
    parser.add_argument(
        "--uri", default=None, help="MongoDB connection URI; defaults to MONGODB_URI"
    )
    parser.add_argument(
        "--database", default=None, help="Database name; defaults to MONGODB_DATABASE"
    )
    args = parser.parse_args()

    repository = None
    try:
        repository = MongoRepository.connect(uri=args.uri, database_name=args.database)
        names = repository.database.list_collection_names()
        print(
            json.dumps(
                {
                    "status": "ok",
                    "database": repository.database.name,
                    "collections": list(COLLECTION_NAMES),
                    "existing_collections": names,
                    "indexes_created": True,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    except Exception as exc:
        print(f"MongoDB initialization failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        print("Check that MongoDB is running and MONGODB_URI is correct.", file=sys.stderr)
        return 1
    finally:
        if repository is not None:
            repository.close()


if __name__ == "__main__":
    raise SystemExit(main())
