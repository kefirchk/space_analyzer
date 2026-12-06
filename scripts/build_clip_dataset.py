from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.ml.clip_dataset import BuildConfig, DatasetBuildError, build_dataset  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build train/validation/test pairs from AstroLLaVA_convos"
    )
    parser.add_argument(
        "--output-dir", default="data/datasets/astrollava_clip", help="Папка результата"
    )
    parser.add_argument("--total", type=int, default=1400)
    parser.add_argument("--train", type=int, default=1000)
    parser.add_argument("--validation", type=int, default=200)
    parser.add_argument("--test", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-scan-rows", type=int, default=8000)
    parser.add_argument("--max-image-side", type=int, default=2048)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = BuildConfig(
        target_total=args.total,
        train_count=args.train,
        validation_count=args.validation,
        test_count=args.test,
        seed=args.seed,
        max_scan_rows=args.max_scan_rows,
        max_image_side=args.max_image_side,
    )
    try:
        report = build_dataset(PROJECT_ROOT / args.output_dir, config)
    except (DatasetBuildError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(
        json.dumps(
            {
                "dataset": report["dataset"],
                "actual_total": report["actual_total"],
                "actual_split_counts": report["actual_split_counts"],
                "corpus_counts": report["corpus_counts"],
                "group_overlap_free": report["group_overlap_free"],
                "output_dir": args.output_dir,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    print("\nФайлы созданы. Проверьте pair_review.csv перед использованием выборки в эксперименте.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
