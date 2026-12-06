"""Build a reproducible image-caption dataset from AstroLLaVA_convos.

The Hugging Face datasets-server rows endpoint is used to sample row metadata
without cloning/downloading the full 12+ GB dataset. Only selected image files
are fetched from the image URLs returned by the viewer API.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import re
import time
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests
from PIL import Image, ImageOps, UnidentifiedImageError

DATASET_ID = "UniverseTBD/AstroLLaVA_convos"
DATASET_CONFIG = "default"
DATASET_SPLIT = "train"
ROWS_ENDPOINT = "https://datasets-server.huggingface.co/rows"
LICENSE = "CC-BY-SA-4.0"
USER_AGENT = "space-analyzer/0.3 (dataset preparation; educational research)"

# Avoid warnings for moderately large astronomical images while still applying
# an explicit hard limit before decoding pixels.
MAX_INPUT_PIXELS = 150_000_000
Image.MAX_IMAGE_PIXELS = MAX_INPUT_PIXELS


@dataclass
class BuildConfig:
    target_total: int = 1400
    train_count: int = 1000
    validation_count: int = 200
    test_count: int = 200
    seed: int = 42
    page_size: int = 100
    max_scan_rows: int = 8000
    max_image_side: int = 2048
    min_caption_chars: int = 100
    min_caption_words: int = 15
    max_image_bytes: int = 50 * 1024 * 1024
    near_duplicate_distance: int = 5
    request_timeout: int = 45
    request_pause_seconds: float = 0.05

    def validate(self) -> None:
        if self.target_total <= 0:
            raise ValueError("target_total должен быть положительным")
        if self.train_count + self.validation_count + self.test_count != self.target_total:
            raise ValueError("Сумма train/validation/test должна совпадать с target_total")
        if self.page_size < 1 or self.page_size > 100:
            raise ValueError("page_size должен быть от 1 до 100 (ограничение Dataset Viewer API)")
        if self.max_scan_rows < self.target_total:
            raise ValueError("max_scan_rows не может быть меньше target_total")


class DatasetBuildError(RuntimeError):
    pass


def _clean_caption(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    text = re.sub(r"\s+", " ", value).strip()
    text = re.sub(r"^(?:caption|description)\s*:\s*", "", text, flags=re.I)
    return text


def _make_clip_text(caption: str, max_words: int = 45) -> str:
    """Create a CLIP-friendly target while preserving the source caption."""
    title = re.split(
        r"\b(?:picture\s+credit|image\s+credit|credit|explanation)\s*:",
        caption,
        maxsplit=1,
        flags=re.I,
    )[0]
    explanation_match = re.search(r"\bExplanation\s*:\s*(.+)$", caption, flags=re.I)
    if explanation_match:
        body = explanation_match.group(1).strip()
        text = f"{title.strip()} — {body}" if title.strip() else body
    else:
        text = re.sub(
            r"\b(?:picture\s+credit|image\s+credit|credit)\s*:.+$", "", caption, flags=re.I
        )
    text = re.sub(r"\s+", " ", text).strip(" -–—:;")
    words = text.split()
    return " ".join(words[:max_words])


def _is_usable_caption(caption: str, cfg: BuildConfig) -> bool:
    if len(caption) < cfg.min_caption_chars or len(caption.split()) < cfg.min_caption_words:
        return False
    lower = caption.lower()
    bad_exact = {
        "an image of space",
        "a picture of space",
        "no description available",
        "image unavailable",
        "not available",
        "unknown",
    }
    if lower in bad_exact:
        return False
    # These are conversational prompts rather than image captions. We do not
    # mine assistant turns from the synthetic conversation field by default.
    question_prefixes = (
        "what do you see",
        "what is in this picture",
        "what's in this picture",
        "describe this image",
    )
    if lower.startswith(question_prefixes) or lower.endswith("?"):
        return False
    return True


def _image_src(value: Any) -> str:
    if isinstance(value, dict):
        return str(value.get("src") or value.get("url") or "").strip()
    if isinstance(value, str):
        return value.strip()
    return ""


def _stable_id(row: dict[str, Any]) -> str:
    value = str(row.get("id") or "").strip()
    if value:
        return value
    seed = "|".join(
        (
            str(row.get("url") or ""),
            str(row.get("corpus") or ""),
            str(row.get("caption") or "")[:120],
        )
    )
    return hashlib.sha1(seed.encode("utf-8", errors="ignore")).hexdigest()[:12]


def _safe_slug(value: str, fallback: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", value).strip("._-")
    return slug[:80] or fallback


def _derive_series_key(caption: str, original_url: str, corpus: str, source_id: str = "") -> str:
    """Build a conservative grouping key from a source title or URL filename.

    Only text before an explicit credit/explanation marker is treated as a
    title. This avoids grouping unrelated records merely because their prose
    begins with similar generic words.
    """
    marker = re.search(
        r"\b(?:picture\s+credit|image\s+credit|credit|explanation)\s*:", caption, flags=re.I
    )
    heading = caption[: marker.start()] if marker else ""
    heading = re.sub(
        r"^(?:today'?s\s+picture\s*:?|picture\s+of\s+the\s+day\s*:?|image\s*:?)+",
        "",
        heading,
        flags=re.I,
    )
    heading = re.sub(
        r"\b(?:january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{1,2},?\s+\d{4}\b",
        "",
        heading,
        flags=re.I,
    )
    heading = re.sub(r"\b\d{4}-\d{2}-\d{2}\b", "", heading)
    tokens = re.findall(r"[a-z0-9]+", heading.lower())
    stop = {
        "the",
        "a",
        "an",
        "of",
        "from",
        "in",
        "on",
        "and",
        "image",
        "picture",
        "today",
        "s",
        "this",
    }
    tokens = [token for token in tokens if token not in stop]
    if len(tokens) >= 2:
        key = "_".join(tokens[:6])
    else:
        path_stem = Path(urlparse(original_url).path).stem.lower()
        path_stem = re.sub(r"[_-](?:small|thumb|thumbnail|large|full|jpg|jpeg|png)$", "", path_stem)
        key = path_stem or _safe_slug(source_id, "unknown")
    return f"{corpus or 'unknown'}:{key}"


def _request_rows(session: requests.Session, offset: int, cfg: BuildConfig) -> dict[str, Any]:
    params = {
        "dataset": DATASET_ID,
        "config": DATASET_CONFIG,
        "split": DATASET_SPLIT,
        "offset": offset,
        "length": cfg.page_size,
    }
    response = session.get(ROWS_ENDPOINT, params=params, timeout=cfg.request_timeout)
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict) or "rows" not in payload:
        raise DatasetBuildError(f"Dataset Viewer вернул неожиданный ответ для offset={offset}")
    return payload


def _download_and_prepare_image(
    session: requests.Session, src: str, destination: Path, cfg: BuildConfig
) -> tuple[str, str, int, int, int, int]:
    chunks: list[bytes] = []
    total = 0
    with session.get(src, stream=True, timeout=cfg.request_timeout) as response:
        response.raise_for_status()
        content_length = response.headers.get("Content-Length")
        if content_length and int(content_length) > cfg.max_image_bytes:
            raise ValueError(f"изображение больше лимита {cfg.max_image_bytes} байт")
        for chunk in response.iter_content(chunk_size=1024 * 256):
            if not chunk:
                continue
            total += len(chunk)
            if total > cfg.max_image_bytes:
                raise ValueError(f"изображение больше лимита {cfg.max_image_bytes} байт")
            chunks.append(chunk)
    raw = b"".join(chunks)
    if not raw:
        raise ValueError("пустой файл изображения")
    sha256 = hashlib.sha256(raw).hexdigest()

    try:
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            image_context = Image.open(BytesIO(raw))
        with image_context as image:
            width, height = image.size
            pixels = width * height
            if width <= 0 or height <= 0 or pixels > MAX_INPUT_PIXELS:
                raise ValueError(f"слишком большое изображение: {width}x{height}")
            image.seek(0)  # For GIF, use the first frame as the CLIP input.
            image = ImageOps.exif_transpose(image).convert("RGB")
            image.thumbnail((cfg.max_image_side, cfg.max_image_side), Image.Resampling.LANCZOS)
            prepared = image.copy()
            prepared_width, prepared_height = prepared.size
            prepared.save(destination, format="JPEG", quality=92, optimize=True)
            phash = _perceptual_hash(prepared)
            return sha256, phash, width, height, prepared_width, prepared_height
    except (
        UnidentifiedImageError,
        OSError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
    ) as exc:
        raise ValueError(f"не удалось декодировать изображение: {exc}") from exc


def _perceptual_hash(image: Image.Image) -> str:
    """Return a 64-bit perceptual hash; use imagehash when installed, else dHash."""
    try:
        import imagehash  # type: ignore

        return str(imagehash.phash(image))
    except ImportError:
        gray = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
        pixels = list(gray.getdata())
        bits = 0
        for y in range(8):
            for x in range(8):
                left = pixels[y * 9 + x]
                right = pixels[y * 9 + x + 1]
                bits = (bits << 1) | int(left > right)
        return f"{bits:016x}"


def _hamming_hex(left: str, right: str) -> int:
    return (int(left, 16) ^ int(right, 16)).bit_count()


class _UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, item: int) -> int:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, left: int, right: int) -> None:
        left_root, right_root = self.find(left), self.find(right)
        if left_root == right_root:
            return
        if self.rank[left_root] < self.rank[right_root]:
            left_root, right_root = right_root, left_root
        self.parent[right_root] = left_root
        if self.rank[left_root] == self.rank[right_root]:
            self.rank[left_root] += 1


def _assign_group_splits(records: list[dict[str, Any]], cfg: BuildConfig) -> dict[str, int]:
    targets = {"train": cfg.train_count, "validation": cfg.validation_count, "test": cfg.test_count}
    union = _UnionFind(len(records))
    by_series: dict[str, int] = {}
    by_sha: dict[str, int] = {}
    for idx, record in enumerate(records):
        series_key = str(record["series_key"])
        if series_key in by_series:
            union.union(idx, by_series[series_key])
        else:
            by_series[series_key] = idx
        digest = str(record["image_sha256"])
        if digest in by_sha:
            union.union(idx, by_sha[digest])
        else:
            by_sha[digest] = idx

    # Perceptual-near-duplicate groups are merged as an additional safeguard.
    # The sample is deliberately small (about 1.4k), so pairwise comparison is
    # practical and avoids another heavyweight dependency.
    for left in range(len(records)):
        for right in range(left + 1, len(records)):
            if (
                _hamming_hex(records[left]["phash"], records[right]["phash"])
                <= cfg.near_duplicate_distance
            ):
                union.union(left, right)

    groups: dict[int, list[int]] = {}
    for idx in range(len(records)):
        groups.setdefault(union.find(idx), []).append(idx)

    rng = random.Random(cfg.seed)
    group_items = list(groups.values())
    rng.shuffle(group_items)
    group_items.sort(key=len, reverse=True)
    assigned = {name: 0 for name in targets}
    split_by_index: dict[int, str] = {}
    for group in group_items:
        size = len(group)
        feasible = [name for name, target in targets.items() if assigned[name] + size <= target]
        if feasible:
            # Fill the split with the largest relative deficit; seeded tie order
            # comes from a shuffled group sequence.
            chosen = max(
                feasible, key=lambda name: (targets[name] - assigned[name]) / targets[name]
            )
        else:
            chosen = min(targets, key=lambda name: max(0, assigned[name] + size - targets[name]))
        assigned[chosen] += size
        for idx in group:
            split_by_index[idx] = chosen

    for idx, record in enumerate(records):
        record["split"] = split_by_index[idx]
        record["group_id"] = f"group_{union.find(idx):04d}"
    return assigned


def _write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def build_dataset(output_dir: Path, cfg: BuildConfig | None = None) -> dict[str, Any]:
    cfg = cfg or BuildConfig()
    cfg.validate()
    output_dir = output_dir.resolve()
    image_dir = output_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT, "Accept": "application/json"})
    try:
        first = _request_rows(session, 0, cfg)
    except requests.RequestException as exc:
        raise DatasetBuildError(
            f"Не удалось обратиться к Hugging Face Dataset Viewer: {exc}"
        ) from exc
    total_rows = int(first.get("num_rows_total") or 0)
    if total_rows <= 0:
        raise DatasetBuildError("Dataset Viewer не сообщил количество строк")
    available_fields = [
        str(item.get("name")) for item in first.get("features", []) if isinstance(item, dict)
    ]
    required_fields = {"image", "id", "caption", "url", "corpus", "credit"}
    missing_fields = sorted(required_fields - set(available_fields))
    if missing_fields:
        raise DatasetBuildError(
            "Структура AstroLLaVA_convos изменилась: отсутствуют поля " + ", ".join(missing_fields)
        )

    # Use random non-overlapping pages spread across the whole split. This is
    # important because the source file is grouped by corpus; taking the first
    # 1,400 rows would overrepresent APOD. Metadata pages are small; images are
    # downloaded only for rows that pass caption checks.
    page_offsets = list(range(0, total_rows, cfg.page_size))
    random.Random(cfg.seed).shuffle(page_offsets)
    rows_to_scan = min(cfg.max_scan_rows, total_rows)
    pages_to_scan = math.ceil(rows_to_scan / cfg.page_size)

    accepted: list[dict[str, Any]] = []
    rejected: Counter[str] = Counter()
    seen_ids: set[str] = set()
    seen_sha: set[str] = set()
    seen_caption: set[str] = set()
    scanned = 0
    page_errors: list[str] = []

    for offset in page_offsets[:pages_to_scan]:
        try:
            payload = first if offset == 0 else _request_rows(session, offset, cfg)
        except (requests.RequestException, DatasetBuildError) as exc:
            page_errors.append(f"offset={offset}: {exc}")
            continue

        for wrapped in payload.get("rows", []):
            row = wrapped.get("row") or {}
            scanned += 1
            source_id = _stable_id(row)
            corpus = str(row.get("corpus") or "unknown").strip().lower()
            source_record_key = f"{corpus}:{source_id}"
            if source_record_key in seen_ids:
                rejected["duplicate_source_id"] += 1
                continue
            seen_ids.add(source_record_key)

            caption = _clean_caption(row.get("caption"))
            if not _is_usable_caption(caption, cfg):
                rejected["missing_or_unusable_caption"] += 1
                continue

            image_src = _image_src(row.get("image"))
            original_url = str(row.get("url") or "").strip()
            if not image_src:
                rejected["missing_image_src"] += 1
                continue

            file_name = (
                _safe_slug(
                    f"{corpus}_{source_id}", hashlib.sha1(image_src.encode()).hexdigest()[:12]
                )
                + ".jpg"
            )
            destination = image_dir / file_name
            try:
                digest, phash, width, height, prepared_width, prepared_height = (
                    _download_and_prepare_image(session, image_src, destination, cfg)
                )
            except (requests.RequestException, ValueError, OSError):
                rejected["image_download_or_validation_failed"] += 1
                continue

            caption_hash = hashlib.sha256(caption.lower().encode("utf-8")).hexdigest()
            if digest in seen_sha:
                rejected["exact_image_duplicate"] += 1
                destination.unlink(missing_ok=True)
                continue
            if caption_hash in seen_caption:
                rejected["exact_caption_duplicate"] += 1
                destination.unlink(missing_ok=True)
                continue
            seen_sha.add(digest)
            seen_caption.add(caption_hash)

            conversations = row.get("conversation") or {}
            conv_values = conversations.get("value") if isinstance(conversations, dict) else None
            conv_from = conversations.get("from") if isinstance(conversations, dict) else None
            record = {
                "sample_id": f"astrollava_{_safe_slug(corpus, 'unknown')}_{_safe_slug(source_id, 'row')}",
                "source_dataset": DATASET_ID,
                "source_dataset_license": LICENSE,
                "source_id": source_id,
                "corpus": corpus,
                "caption": caption,
                "clip_text": _make_clip_text(caption),
                "caption_field": "caption",
                "caption_origin": "dataset-provided descriptive caption",
                "conversation_used_as_caption": False,
                "conversation_message_count": len(conv_values)
                if isinstance(conv_values, list)
                else 0,
                "conversation_roles": conv_from if isinstance(conv_from, list) else [],
                "original_url": original_url,
                "image_viewer_url": image_src,
                "local_path": str(Path("images") / file_name).replace("\\", "/"),
                "image_sha256": digest,
                "phash": phash,
                "original_width": width,
                "original_height": height,
                "prepared_width": prepared_width,
                "prepared_height": prepared_height,
                "credit": str(row.get("credit") or "Not specified in source row").strip(),
                "series_key": _derive_series_key(caption, original_url, corpus, source_id),
                "semantic_review_status": "pending_manual_review",
            }
            accepted.append(record)
            if len(accepted) >= cfg.target_total:
                break
        if len(accepted) >= cfg.target_total:
            break
        if cfg.request_pause_seconds:
            time.sleep(cfg.request_pause_seconds)

    if len(accepted) < cfg.target_total:
        raise DatasetBuildError(
            f"Получено только {len(accepted)} пригодных пар из {scanned} просмотренных строк; "
            f"цель — {cfg.target_total}. Отклонения: {dict(rejected)}. "
            "Увеличьте --max-scan-rows или проверьте доступность Hugging Face."
        )

    split_counts = _assign_group_splits(accepted, cfg)
    for split_name in ("train", "validation", "test"):
        split_records = [r for r in accepted if r["split"] == split_name]
        _write_jsonl(output_dir / f"{split_name}.jsonl", split_records)

    _write_jsonl(output_dir / "manifest.jsonl", accepted)
    csv_fields = [
        "sample_id",
        "source_dataset",
        "source_id",
        "corpus",
        "split",
        "group_id",
        "caption",
        "clip_text",
        "local_path",
        "original_url",
        "credit",
        "image_sha256",
        "original_width",
        "original_height",
        "semantic_review_status",
    ]
    with (output_dir / "manifest.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(accepted)

    with (output_dir / "pair_review.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        fields = [
            "sample_id",
            "split",
            "corpus",
            "local_path",
            "caption",
            "clip_text",
            "credit",
            "match_ok",
            "review_notes",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for record in accepted:
            writer.writerow({**record, "match_ok": "", "review_notes": ""})

    corpus_counts = Counter(record["corpus"] for record in accepted)
    split_group_sets: dict[str, set[str]] = {
        name: {r["group_id"] for r in accepted if r["split"] == name}
        for name in ("train", "validation", "test")
    }
    overlap = {
        "train_validation": sorted(split_group_sets["train"] & split_group_sets["validation"]),
        "train_test": sorted(split_group_sets["train"] & split_group_sets["test"]),
        "validation_test": sorted(split_group_sets["validation"] & split_group_sets["test"]),
    }
    report = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "dataset": DATASET_ID,
        "dataset_config": DATASET_CONFIG,
        "dataset_split": DATASET_SPLIT,
        "dataset_rows_total": total_rows,
        "available_fields": available_fields,
        "conversation_field_present": "conversation" in available_fields,
        "rows_scanned": scanned,
        "target_counts": {
            "train": cfg.train_count,
            "validation": cfg.validation_count,
            "test": cfg.test_count,
        },
        "actual_split_counts": split_counts,
        "actual_total": len(accepted),
        "corpus_counts": dict(corpus_counts),
        "rejected_counts": dict(rejected),
        "page_errors": page_errors,
        "group_overlap": overlap,
        "group_overlap_free": not any(overlap.values()),
        "config": asdict(cfg),
        "notes": [
            "The dataset is sampled through the Hugging Face Dataset Viewer rows API; the full archive is not cloned.",
            "Only the dataset-provided caption field is used as the CLIP text target.",
            "Synthetic conversation turns are retained only as metadata and are not used as captions.",
            "Semantic image-caption correspondence still requires human review; see pair_review.csv.",
            "Images are normalized to RGB JPEG and resized to the configured maximum side.",
            "Train/validation/test are assigned by derived series key, exact hash and perceptual near-duplicate groups.",
        ],
    }
    (output_dir / "build_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "ATTRIBUTION.md").write_text(_attribution_text(corpus_counts), encoding="utf-8")
    return report


def _attribution_text(corpus_counts: Counter[str]) -> str:
    corpus_lines = "\n".join(
        f"- `{name}`: {count} selected records" for name, count in sorted(corpus_counts.items())
    )
    return (
        f"""# Dataset attribution and licence\n\n"""
        f"Dataset: **AstroLLaVA_convos** by **UniverseTBD**.\n\n"
        f"Hugging Face: https://huggingface.co/datasets/{DATASET_ID}\n\n"
        f"Declared dataset licence: **{LICENSE}** ([Creative Commons Attribution-ShareAlike 4.0](https://creativecommons.org/licenses/by-sa/4.0/)).\n\n"
        f"Research paper: Sharaf Zaman et al., *AstroLLaVA: towards the unification of astronomical data and natural language*, arXiv:2504.08583 (2025): https://arxiv.org/abs/2504.08583.\n\n"
        f"Selected corpus counts:\n{corpus_lines}\n\n"
        f"The source dataset card describes material from NASA APOD, ESO and ESA/Hubble. Image credits from the source rows are retained in `manifest.csv` and `manifest.jsonl`; keep those credits with any redistributed image or derived dataset. The dataset-level CC BY-SA declaration does not remove the need to check source-specific notices or third-party rights for individual images.\n\n"
        f"When redistributing modified dataset material, provide attribution, indicate changes, link the licence, and distribute adaptations under the same licence terms where required by CC BY-SA 4.0.\n"
    )
