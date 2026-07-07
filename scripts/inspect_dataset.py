from __future__ import annotations

import argparse
import csv
import io
import json
import random
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

from PIL import Image

DEFAULT_ZIP = Path("the-freuid-challenge-2026-ijcai-ecai.zip")
CSV_FILES = ("train_labels.csv", "train_sample_labels.csv", "sample_submission.csv")
IMAGE_SUFFIXES = (".jpeg", ".jpg", ".png")


def iter_csv_rows(archive: zipfile.ZipFile, name: str) -> Iterable[dict[str, str]]:
    with archive.open(name) as handle:
        text = io.TextIOWrapper(handle, encoding="utf-8", newline="")
        yield from csv.DictReader(text)


def image_size(archive: zipfile.ZipFile, name: str) -> tuple[int, int]:
    with archive.open(name) as handle:
        with Image.open(handle) as image:
            return image.size


def summarize(zip_path: Path, image_sample_size: int) -> dict[str, object]:
    with zipfile.ZipFile(zip_path) as archive:
        names = archive.namelist()
        image_names = [name for name in names if name.lower().endswith(IMAGE_SUFFIXES)]

        top_level_counts = Counter(name.split("/")[0] for name in names if name)
        csv_summaries: dict[str, dict[str, object]] = {}

        for csv_name in CSV_FILES:
            rows = list(iter_csv_rows(archive, csv_name))
            columns = list(rows[0].keys()) if rows else []
            summary: dict[str, object] = {
                "rows": len(rows),
                "columns": columns,
            }
            if "label" in columns:
                summary["label_counts"] = dict(Counter(row["label"] for row in rows))
            if "is_digital" in columns:
                summary["is_digital_counts"] = dict(
                    Counter(row["is_digital"] for row in rows)
                )
            if "type" in columns:
                summary["type_counts"] = dict(Counter(row["type"] for row in rows))
                by_type_label: dict[str, Counter[str]] = defaultdict(Counter)
                for row in rows:
                    by_type_label[row["type"]][row.get("label", "")] += 1
                summary["type_label_counts"] = {
                    doc_type: dict(counts) for doc_type, counts in by_type_label.items()
                }
            csv_summaries[csv_name] = summary

        rng = random.Random(2026)
        sampled_images = rng.sample(
            image_names, min(image_sample_size, len(image_names))
        )
        dimension_counts = Counter(
            f"{width}x{height}"
            for width, height in (image_size(archive, name) for name in sampled_images)
        )

    return {
        "zip_path": str(zip_path),
        "file_count": len(names),
        "image_count": len(image_names),
        "top_level_counts": dict(top_level_counts),
        "csv": csv_summaries,
        "sampled_image_count": len(sampled_images),
        "sampled_dimension_counts": dict(dimension_counts),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect the FREUID Kaggle archive.")
    parser.add_argument("--zip", type=Path, default=DEFAULT_ZIP)
    parser.add_argument("--image-sample-size", type=int, default=128)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    summary = summarize(args.zip, args.image_sample_size)
    output = json.dumps(summary, indent=2, sort_keys=True)
    print(output)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(output + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
