from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, ImageOps

COMPETITION_DIR = Path("the-freuid-challenge-2026-ijcai-ecai")
PUBLIC_TEST_DIR = COMPETITION_DIR / "public_test"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: Iterable[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def resolve_image_path(data_dir: Path, image_path: str) -> Path:
    rel = Path(image_path)
    candidates = [data_dir / rel]
    if rel.parts:
        candidates.append(data_dir / rel.parts[0] / rel)
    if len(rel.parts) >= 2 and rel.parts[0] == rel.parts[1]:
        candidates.append(data_dir / Path(*rel.parts[1:]))

    for candidate in candidates:
        if candidate.exists():
            return candidate

    raise FileNotFoundError(f"Could not resolve image path {image_path!r} under {data_dir}")


def public_test_image_map(data_dir: Path) -> dict[str, Path]:
    roots = [
        data_dir / "public_test",
        data_dir / "public_test" / "public_test",
    ]
    images: dict[str, Path] = {}
    for root in roots:
        if not root.exists():
            continue
        for path in root.glob("*.jpeg"):
            images[path.stem] = path
        for path in root.glob("*.jpg"):
            images[path.stem] = path
        for path in root.glob("*.png"):
            images[path.stem] = path
    return images


def extract_features(path: Path, image_size: int) -> np.ndarray:
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        rgb = image.resize((image_size, image_size), Image.Resampling.BILINEAR)
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
        gray = np.asarray(rgb.convert("L"), dtype=np.float32) / 255.0

    flat_rgb = arr.reshape(-1)
    gray_small = gray.reshape(-1)
    means = arr.mean(axis=(0, 1))
    stds = arr.std(axis=(0, 1))
    hist_parts = [
        np.histogram(arr[:, :, channel], bins=16, range=(0.0, 1.0), density=True)[0]
        for channel in range(3)
    ]
    return np.concatenate(
        [flat_rgb, gray_small, means, stds, *hist_parts],
        dtype=np.float32,
    )


def batched(rows: list[dict[str, str]], batch_size: int) -> Iterable[list[dict[str, str]]]:
    for start in range(0, len(rows), batch_size):
        yield rows[start : start + batch_size]


def group_counts(rows: list[dict[str, str]], key: str) -> dict[str, int]:
    return dict(Counter(row.get(key, "") for row in rows))


def label_group_key(row: dict[str, str]) -> str:
    return f"{row['label']}|{row.get('type', '')}|{row.get('is_digital', '')}"


def per_group_accuracy(
    rows: list[dict[str, str]], y_true: np.ndarray, y_pred: np.ndarray, key: str
) -> dict[str, dict[str, float | int]]:
    grouped: dict[str, list[int]] = defaultdict(list)
    for idx, row in enumerate(rows):
        grouped[row.get(key, "")].append(idx)

    report: dict[str, dict[str, float | int]] = {}
    for value, indices in grouped.items():
        true_group = y_true[indices]
        pred_group = y_pred[indices]
        report[value] = {
            "count": len(indices),
            "accuracy": float((true_group == pred_group).mean()),
        }
    return report
