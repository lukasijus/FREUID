from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset

try:
    from freuid_common import COMPETITION_DIR, read_csv, resolve_image_path
    from train_torch_classifier import IMAGENET_MEAN, IMAGENET_STD, freuid_score, load_model
except ModuleNotFoundError:
    from scripts.freuid_common import COMPETITION_DIR, read_csv, resolve_image_path
    from scripts.train_torch_classifier import (
        IMAGENET_MEAN,
        IMAGENET_STD,
        freuid_score,
        load_model,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a checkpoint with native-resolution patch inference."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=COMPETITION_DIR)
    parser.add_argument("--holdout-type", required=True, help="e.g. MOZAMBIQUE/DL")
    parser.add_argument("--limit", type=int, default=4000)
    parser.add_argument("--mode", choices=["global", "patches"], required=True)
    parser.add_argument("--patch-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def patch_boxes(width: int, height: int, size: int) -> list[tuple[int, int]]:
    """Corners + center crops of `size` at native resolution."""
    xs = [0, max(0, width - size)]
    ys = [0, max(0, height - size)]
    boxes = [(x, y) for x in xs for y in ys]
    boxes.append((max(0, (width - size) // 2), max(0, (height - size) // 2)))
    return boxes


def to_tensor(image: Image.Image, normalize: str) -> torch.Tensor:
    arr = np.asarray(image, dtype=np.float32) / 255.0
    if normalize == "imagenet":
        arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    else:
        arr = (arr - 0.5) / 0.5
    return torch.from_numpy(np.transpose(arr, (2, 0, 1)).copy())


class PatchDataset(Dataset):
    def __init__(
        self,
        rows: list[dict[str, str]],
        data_dir: Path,
        mode: str,
        patch_size: int,
        normalize: str,
    ) -> None:
        self.rows = rows
        self.data_dir = data_dir
        self.mode = mode
        self.patch_size = patch_size
        self.normalize = normalize
        self.n_views = 1 if mode == "global" else 5

    def __len__(self) -> int:
        return len(self.rows) * self.n_views

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        row_idx, view_idx = divmod(idx, self.n_views)
        row = self.rows[row_idx]
        path = resolve_image_path(self.data_dir, row["image_path"])
        size = self.patch_size
        with Image.open(path) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            if self.mode == "global":
                view = ImageOps.pad(
                    image,
                    (size, size),
                    method=Image.Resampling.BILINEAR,
                    color=(127, 127, 127),
                    centering=(0.5, 0.5),
                )
            else:
                if image.width < size or image.height < size:
                    image = ImageOps.pad(
                        image,
                        (max(size, image.width), max(size, image.height)),
                        method=Image.Resampling.BILINEAR,
                        color=(127, 127, 127),
                    )
                x, y = patch_boxes(image.width, image.height, size)[view_idx]
                view = image.crop((x, y, x + size, y + size))
            tensor = to_tensor(view, self.normalize)
        return tensor, row_idx


@torch.no_grad()
def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, config = load_model(args.checkpoint, device)
    normalize = str(config.get("normalize", "simple"))

    rows = [
        row
        for row in read_csv(args.data_dir / "train_labels.csv")
        if row.get("type") == args.holdout_type
    ]
    if not rows:
        raise SystemExit(f"No rows for type {args.holdout_type!r}")
    rng = np.random.default_rng(args.seed)
    if args.limit and len(rows) > args.limit:
        rows = [rows[i] for i in rng.choice(len(rows), args.limit, replace=False)]

    dataset = PatchDataset(rows, args.data_dir, args.mode, args.patch_size, normalize)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )

    sums = np.zeros(len(rows))
    counts = np.zeros(len(rows))
    for images, row_indices in loader:
        images = images.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits = model(images)
        probs = torch.softmax(logits.float(), dim=1)[:, 1].cpu().numpy()
        for prob, row_idx in zip(probs, row_indices.numpy(), strict=True):
            sums[row_idx] += prob
            counts[row_idx] += 1

    prob_1 = sums / np.maximum(counts, 1)
    y_true = np.array([int(row["label"]) for row in rows])
    y_pred = (prob_1 >= 0.5).astype(np.int64)
    metrics = freuid_score(y_true, prob_1)
    metrics["accuracy"] = float((y_pred == y_true).mean())
    metrics["rows"] = len(rows)
    metrics["mode"] = args.mode
    metrics["checkpoint"] = str(args.checkpoint)
    metrics["holdout_type"] = args.holdout_type
    print(json.dumps(metrics, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
