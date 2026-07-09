from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import io

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset

try:
    from freuid_common import (
        COMPETITION_DIR,
        group_counts,
        label_group_key,
        per_group_accuracy,
        public_test_image_map,
        read_csv,
        resolve_image_path,
        write_csv,
        write_json,
    )
except ModuleNotFoundError:
    from scripts.freuid_common import (
        COMPETITION_DIR,
        group_counts,
        label_group_key,
        per_group_accuracy,
        public_test_image_map,
        read_csv,
        resolve_image_path,
        write_csv,
        write_json,
    )

OOM_EXIT_CODE = 88

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train or run a raw PyTorch FREUID image classifier."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    train = subparsers.add_parser("train", help="Train a CNN classifier.")
    train.add_argument("--data-dir", type=Path, default=COMPETITION_DIR)
    train.add_argument("--out-dir", type=Path, required=True)
    train.add_argument("--image-size", type=int, default=224)
    train.add_argument("--batch-size", type=int, default=8)
    train.add_argument("--workers", type=int, default=4)
    train.add_argument("--epochs", type=int, default=3)
    train.add_argument("--limit", type=int, default=None)
    train.add_argument("--val-size", type=float, default=0.2)
    train.add_argument(
        "--holdout-type",
        default=None,
        help="Use one document type as validation, e.g. EGYPT/DL.",
    )
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--lr", type=float, default=3e-4)
    train.add_argument("--weight-decay", type=float, default=1e-4)
    train.add_argument("--channels", type=int, default=32)
    train.add_argument(
        "--model",
        choices=[
            "small_cnn",
            "efficient_document",
            "torchvision_efficientnet_b0",
            "torchvision_convnext_tiny",
            "timm_tf_efficientnet_b0",
        ],
        default="efficient_document",
    )
    train.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=False)
    train.add_argument("--label-smoothing", type=float, default=0.05)
    train.add_argument("--augment", action=argparse.BooleanOptionalAction, default=True)
    train.add_argument(
        "--select-metric",
        choices=["freuid", "f1"],
        default="freuid",
        help="Metric used to choose best.pt.",
    )
    train.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    train.add_argument(
        "--normalize",
        choices=["simple", "imagenet"],
        default="simple",
        help="Pixel normalization; use imagenet with pretrained torchvision/timm weights.",
    )
    train.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Directory for lazily built resized-image cache (PNG, max side --cache-size).",
    )
    train.add_argument("--cache-size", type=int, default=256)
    train.add_argument(
        "--view",
        choices=["global", "patch"],
        default="global",
        help="global: pad+resize whole image; patch: native-resolution crops "
        "(random crop for training, corners+center average for validation).",
    )
    train.add_argument(
        "--pseudo-attacks",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Convert genuine training images into synthetic manipulations "
        "(copy-move, self-splice, local recompression) with soft blending, so the "
        "model learns tool-invariant inconsistency detection.",
    )
    train.add_argument(
        "--pseudo-prob",
        type=float,
        default=0.3,
        help="Probability that a genuine training image becomes a pseudo-attack.",
    )

    predict = subparsers.add_parser("predict", help="Generate a Kaggle submission.")
    predict.add_argument("--data-dir", type=Path, default=COMPETITION_DIR)
    predict.add_argument("--checkpoint", type=Path, required=True)
    predict.add_argument("--out", type=Path, required=True)
    predict.add_argument("--predictions-out", type=Path, default=None)
    predict.add_argument("--batch-size", type=int, default=32)
    predict.add_argument("--workers", type=int, default=2)
    predict.add_argument("--dummy-label", choices=["0", "1"], default="0")
    predict.add_argument(
        "--score-output",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Write continuous attack scores to the submission label column.",
    )
    predict.add_argument("--cache-dir", type=Path, default=None)
    predict.add_argument("--cache-size", type=int, default=256)

    return parser.parse_args()


def setup_logging(out_dir: Path) -> logging.Logger:
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("freuid_torch")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(formatter)
    logger.addHandler(stream)

    file_handler = logging.FileHandler(out_dir / "train.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    return logger


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def worker_init(worker_id: int) -> None:
    seed = torch.initial_seed() % 2**32
    random.seed(seed + worker_id)
    np.random.seed(seed + worker_id)


class FreuidDataset(Dataset[tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, str]]):
    def __init__(
        self,
        rows: list[dict[str, str]],
        data_dir: Path,
        image_size: int,
        has_labels: bool,
        resolved_paths: dict[str, Path] | None = None,
        augment: bool = False,
        normalize: str = "simple",
        cache_dir: Path | None = None,
        cache_size: int = 256,
        view: str = "global",
        pseudo_attacks: bool = False,
        pseudo_prob: float = 0.3,
    ) -> None:
        self.rows = rows
        self.data_dir = data_dir
        self.image_size = image_size
        self.has_labels = has_labels
        self.resolved_paths = resolved_paths or {}
        self.augment = augment
        self.normalize = normalize
        self.cache_dir = cache_dir if view == "global" else None
        self.cache_size = cache_size
        self.view = view
        self.n_views = 5 if view == "patch_grid" else 1
        self.pseudo_attacks = pseudo_attacks
        self.pseudo_prob = pseudo_prob

    def resolve(self, row: dict[str, str]) -> Path:
        path = self.resolved_paths.get(row["id"])
        if path is None:
            path = resolve_image_path(self.data_dir, row["image_path"])
        return path

    def __len__(self) -> int:
        return len(self.rows) * self.n_views

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, str]:
        row_idx, view_idx = divmod(idx, self.n_views)
        row = self.rows[row_idx]
        path = self.resolve(row)

        label = int(row["label"]) if self.has_labels else -1
        pre_transform = None
        if (
            self.pseudo_attacks
            and label == 0
            and random.random() < self.pseudo_prob
        ):
            pre_transform = make_pseudo_attack
            label = 1

        if self.view == "global":
            image = load_image_tensor(
                path,
                self.image_size,
                self.augment,
                normalize=self.normalize,
                cache_dir=self.cache_dir,
                cache_size=self.cache_size,
                pre_transform=pre_transform,
            )
        else:
            image = load_patch_tensor(
                path,
                self.image_size,
                self.view,
                view_idx,
                self.augment,
                self.normalize,
                pre_transform=pre_transform,
            )

        if self.view == "patch_grid":
            return image, torch.tensor(row_idx, dtype=torch.long)
        if self.has_labels:
            return image, torch.tensor(label, dtype=torch.long)
        return image, row["id"]


def cached_image_path(path: Path, cache_dir: Path, cache_size: int) -> Path:
    digest = hashlib.sha1(str(path.resolve()).encode("utf-8")).hexdigest()
    return cache_dir / f"{digest}_{cache_size}.png"


def open_source_image(path: Path, cache_dir: Path | None, cache_size: int) -> Image.Image:
    if cache_dir is None:
        with Image.open(path) as image:
            return ImageOps.exif_transpose(image).convert("RGB")

    cache_path = cached_image_path(path, cache_dir, cache_size)
    if cache_path.exists():
        try:
            with Image.open(cache_path) as image:
                return image.convert("RGB")
        except OSError:
            cache_path.unlink(missing_ok=True)

    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
    if max(image.size) > cache_size:
        scale = cache_size / max(image.size)
        new_size = (
            max(1, round(image.width * scale)),
            max(1, round(image.height * scale)),
        )
        image = image.resize(new_size, Image.Resampling.BILINEAR)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_suffix(f".tmp{os.getpid()}.png")
    try:
        image.save(tmp_path, format="PNG")
        os.replace(tmp_path, cache_path)
    except OSError:
        tmp_path.unlink(missing_ok=True)
    return image


def load_image_tensor(
    path: Path,
    image_size: int,
    augment: bool,
    normalize: str = "simple",
    cache_dir: Path | None = None,
    cache_size: int = 256,
    pre_transform: Any | None = None,
) -> torch.Tensor:
    image = open_source_image(path, cache_dir, cache_size)
    if pre_transform is not None:
        image = pre_transform(image)
    if augment:
        image = augment_image(image)
    image = ImageOps.pad(
        image,
        (image_size, image_size),
        method=Image.Resampling.BILINEAR,
        color=(127, 127, 127),
        centering=(0.5, 0.5),
    )
    arr = np.asarray(image, dtype=np.float32) / 255.0

    if normalize == "imagenet":
        arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    else:
        arr = (arr - 0.5) / 0.5
    arr = np.transpose(arr, (2, 0, 1))
    return torch.from_numpy(arr.copy())


def random_region(width: int, height: int) -> tuple[int, int, int, int]:
    rw = random.randint(max(8, int(width * 0.10)), max(9, int(width * 0.45)))
    rh = random.randint(max(8, int(height * 0.10)), max(9, int(height * 0.45)))
    x = random.randint(0, width - rw)
    y = random.randint(0, height - rh)
    return x, y, rw, rh


def soft_paste(base: Image.Image, region: Image.Image, x: int, y: int) -> Image.Image:
    """Paste with a feathered mask so the boundary is a soft, realistic blend."""
    mask = Image.new("L", region.size, 255)
    feather = random.uniform(0.0, 6.0)
    border = max(2, int(feather * 2))
    border = min(border, (region.width - 1) // 2, (region.height - 1) // 2)
    if feather > 0.3 and border >= 1:
        inner = Image.new("L", (region.width - border * 2, region.height - border * 2), 255)
        mask = Image.new("L", region.size, 0)
        mask.paste(inner, (border, border))
        mask = mask.filter(ImageFilter.GaussianBlur(feather))
    out = base.copy()
    out.paste(region, (x, y), mask)
    return out


def make_pseudo_attack(image: Image.Image) -> Image.Image:
    """Synthesize a manipulation from a genuine image.

    The point is not to imitate any specific forgery tool but to create local
    statistical inconsistency, so the classifier learns a tool-invariant cue.
    """
    width, height = image.size
    kind = random.choice(["copy_move", "self_splice", "recompress", "blur_noise"])
    x, y, rw, rh = random_region(width, height)
    region = image.crop((x, y, x + rw, y + rh))

    if kind == "copy_move":
        tx = random.randint(0, width - rw)
        ty = random.randint(0, height - rh)
        return soft_paste(image, region, tx, ty)

    if kind == "self_splice":
        donor = region.transpose(
            random.choice(
                [Image.Transpose.FLIP_LEFT_RIGHT, Image.Transpose.ROTATE_180]
            )
        )
        donor = ImageEnhance.Color(donor).enhance(random.uniform(0.7, 1.3))
        donor = ImageEnhance.Brightness(donor).enhance(random.uniform(0.85, 1.15))
        return soft_paste(image, donor, x, y)

    if kind == "recompress":
        buffer = io.BytesIO()
        region.save(buffer, format="JPEG", quality=random.randint(30, 75))
        buffer.seek(0)
        with Image.open(buffer) as reloaded:
            donor = reloaded.convert("RGB")
        return soft_paste(image, donor, x, y)

    donor = region.filter(ImageFilter.GaussianBlur(random.uniform(0.6, 2.0)))
    noise = np.random.default_rng().normal(0, random.uniform(2, 8), (rh, rw, 3))
    arr = np.clip(np.asarray(donor, dtype=np.float32) + noise, 0, 255)
    donor = Image.fromarray(arr.astype(np.uint8))
    return soft_paste(image, donor, x, y)


def patch_boxes(width: int, height: int, size: int) -> list[tuple[int, int]]:
    xs = [0, max(0, width - size)]
    ys = [0, max(0, height - size)]
    boxes = [(x, y) for x in xs for y in ys]
    boxes.append((max(0, (width - size) // 2), max(0, (height - size) // 2)))
    return boxes


def normalize_array(image: Image.Image, normalize: str) -> torch.Tensor:
    arr = np.asarray(image, dtype=np.float32) / 255.0
    if normalize == "imagenet":
        arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    else:
        arr = (arr - 0.5) / 0.5
    arr = np.transpose(arr, (2, 0, 1))
    return torch.from_numpy(arr.copy())


def load_patch_tensor(
    path: Path,
    size: int,
    view: str,
    view_idx: int,
    augment: bool,
    normalize: str,
    pre_transform: Any | None = None,
) -> torch.Tensor:
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        if image.width < size or image.height < size:
            image = ImageOps.pad(
                image,
                (max(size, image.width), max(size, image.height)),
                method=Image.Resampling.BILINEAR,
                color=(127, 127, 127),
            )
        if view == "patch_random":
            x = random.randint(0, image.width - size)
            y = random.randint(0, image.height - size)
        else:
            x, y = patch_boxes(image.width, image.height, size)[view_idx]
        patch = image.crop((x, y, x + size, y + size))

    if pre_transform is not None:
        patch = pre_transform(patch)
    # Photometric-only augmentation: geometric transforms would resample the
    # native-resolution texture the patch view exists to preserve.
    if augment:
        if random.random() < 0.8:
            patch = ImageEnhance.Brightness(patch).enhance(random.uniform(0.85, 1.15))
        if random.random() < 0.8:
            patch = ImageEnhance.Contrast(patch).enhance(random.uniform(0.85, 1.2))
        if random.random() < 0.4:
            patch = ImageEnhance.Color(patch).enhance(random.uniform(0.85, 1.1))
    return normalize_array(patch, normalize)


def augment_image(image: Image.Image) -> Image.Image:
    angle = random.uniform(-4.0, 4.0)
    translate_x = int(random.uniform(-0.02, 0.02) * image.width)
    translate_y = int(random.uniform(-0.02, 0.02) * image.height)
    image = image.rotate(
        angle,
        resample=Image.Resampling.BILINEAR,
        translate=(translate_x, translate_y),
        fillcolor=(127, 127, 127),
    )
    if random.random() < 0.8:
        image = ImageEnhance.Brightness(image).enhance(random.uniform(0.85, 1.15))
    if random.random() < 0.8:
        image = ImageEnhance.Contrast(image).enhance(random.uniform(0.85, 1.2))
    if random.random() < 0.4:
        image = ImageEnhance.Color(image).enhance(random.uniform(0.85, 1.1))
    return image


class SmallCnn(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        c = channels
        self.features = nn.Sequential(
            conv_block(3, c),
            conv_block(c, c * 2),
            conv_block(c * 2, c * 4),
            conv_block(c * 4, c * 4),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(c * 4, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.SiLU(inplace=True),
        nn.MaxPool2d(2),
    )


class ConvBnAct(nn.Sequential):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        groups: int = 1,
    ) -> None:
        padding = kernel_size // 2
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                groups=groups,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )


class SqueezeExcite(nn.Module):
    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        hidden = max(8, channels // reduction)
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, kernel_size=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.net(x)


class InvertedResidual(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int,
        expansion: int,
        kernel_size: int,
    ) -> None:
        super().__init__()
        hidden = in_channels * expansion
        layers: list[nn.Module] = []
        if expansion != 1:
            layers.append(ConvBnAct(in_channels, hidden, kernel_size=1))
        layers.extend(
            [
                ConvBnAct(
                    hidden,
                    hidden,
                    kernel_size=kernel_size,
                    stride=stride,
                    groups=hidden,
                ),
                SqueezeExcite(hidden),
                nn.Conv2d(hidden, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
            ]
        )
        self.block = nn.Sequential(*layers)
        self.use_residual = stride == 1 and in_channels == out_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        if self.use_residual:
            out = out + x
        return out


class EfficientDocumentNet(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        c = max(16, channels)
        stages = [
            (c, 1, 1, 3, 1),
            (c * 2, 2, 2, 3, 4),
            (c * 3, 2, 2, 5, 4),
            (c * 4, 3, 2, 5, 4),
            (c * 6, 3, 1, 5, 4),
            (c * 8, 2, 2, 5, 4),
        ]

        layers: list[nn.Module] = [ConvBnAct(3, c, kernel_size=3, stride=2)]
        in_channels = c
        for out_channels, repeats, stride, kernel_size, expansion in stages:
            for block_idx in range(repeats):
                block_stride = stride if block_idx == 0 else 1
                layers.append(
                    InvertedResidual(
                        in_channels,
                        out_channels,
                        block_stride,
                        expansion,
                        kernel_size,
                    )
                )
                in_channels = out_channels

        head_channels = c * 10
        self.features = nn.Sequential(*layers, ConvBnAct(in_channels, head_channels, 1))
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.25),
            nn.Linear(head_channels, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def replace_module(root: nn.Module, path: str, module: nn.Module) -> None:
    parts = path.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], module)


def build_model(model_name: str, channels: int, pretrained: bool = False) -> nn.Module:
    if model_name == "small_cnn":
        return SmallCnn(channels)
    if model_name == "efficient_document":
        return EfficientDocumentNet(channels)
    if model_name == "torchvision_efficientnet_b0":
        try:
            import torchvision
        except ImportError as exc:
            raise SystemExit(
                "torchvision_efficientnet_b0 requires the isolated .venv-tv environment"
            ) from exc
        weights = (
            torchvision.models.EfficientNet_B0_Weights.DEFAULT
            if pretrained
            else None
        )
        model = torchvision.models.efficientnet_b0(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, 2)
        return model
    if model_name == "torchvision_convnext_tiny":
        try:
            import torchvision
        except ImportError as exc:
            raise SystemExit(
                "torchvision_convnext_tiny requires the isolated .venv-tv environment"
            ) from exc
        weights = (
            torchvision.models.ConvNeXt_Tiny_Weights.DEFAULT
            if pretrained
            else None
        )
        model = torchvision.models.convnext_tiny(weights=weights)
        in_features = model.classifier[2].in_features
        model.classifier[2] = nn.Linear(in_features, 2)
        return model
    if model_name == "timm_tf_efficientnet_b0":
        try:
            import timm
        except ImportError as exc:
            raise SystemExit(
                "timm_tf_efficientnet_b0 requires the isolated .venv-tv environment"
            ) from exc
        return timm.create_model("tf_efficientnet_b0", pretrained=pretrained, num_classes=2)
    raise ValueError(f"Unknown model: {model_name}")


def split_rows(
    rows: list[dict[str, str]], val_size: float, seed: int
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    labels = [row["label"] for row in rows]
    strata = [label_group_key(row) for row in rows]
    stratum_counts = Counter(strata)
    label_counts = Counter(labels)

    stratify: list[str] | None
    if stratum_counts and min(stratum_counts.values()) >= 2:
        stratify = strata
    elif label_counts and min(label_counts.values()) >= 2:
        stratify = labels
    else:
        stratify = None

    train_rows, val_rows = train_test_split(
        rows,
        test_size=val_size,
        random_state=seed,
        shuffle=True,
        stratify=stratify,
    )
    return list(train_rows), list(val_rows)


def split_holdout_type(
    rows: list[dict[str, str]], holdout_type: str
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    train_rows = [row for row in rows if row.get("type") != holdout_type]
    val_rows = [row for row in rows if row.get("type") == holdout_type]
    if not train_rows:
        raise SystemExit(f"No training rows remain after holding out {holdout_type!r}")
    if not val_rows:
        available = ", ".join(sorted({row.get("type", "") for row in rows}))
        raise SystemExit(f"No validation rows for {holdout_type!r}. Available: {available}")
    return train_rows, val_rows


def freuid_score(
    y_true: np.ndarray,
    y_score: np.ndarray,
    bpcer_target: float = 0.01,
) -> dict[str, float]:
    y_true = y_true.astype(np.int64)
    y_score = y_score.astype(np.float64)
    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return {
            "freuid": 1.0,
            "audet": 1.0,
            "apcer_at_1bpcer": 1.0,
        }

    order = np.argsort(-y_score, kind="mergesort")
    score_sorted = y_score[order]
    true_sorted = y_true[order]
    tp_cum = np.cumsum(true_sorted == 1)
    fp_cum = np.cumsum(true_sorted == 0)
    distinct = np.r_[np.diff(score_sorted) != 0, True]
    bpcer = fp_cum[distinct] / n_neg
    apcer = 1.0 - tp_cum[distinct] / n_pos
    bpcer = np.concatenate(([0.0], bpcer))
    apcer = np.concatenate(([1.0], apcer))

    audet = float(np.trapz(apcer, bpcer))
    feasible = bpcer <= bpcer_target + 1e-12
    apcer_at_target = float(apcer[int(np.flatnonzero(feasible).max())])
    g_audet = 1.0 - audet
    g_apcer = 1.0 - apcer_at_target
    denom = g_audet + g_apcer
    combined = 1.0 if denom <= 0.0 else 1.0 - 2.0 * g_audet * g_apcer / denom
    return {
        "freuid": float(combined),
        "audet": audet,
        "apcer_at_1bpcer": apcer_at_target,
    }


def class_weights(
    rows: list[dict[str, str]],
    device: torch.device,
    pseudo_prob: float = 0.0,
) -> torch.Tensor:
    counts = Counter(int(row["label"]) for row in rows)
    # Pseudo-attacks flip a fraction of genuine rows to label 1 at load time.
    expected = {
        0: counts.get(0, 0) * (1.0 - pseudo_prob),
        1: counts.get(1, 0) + counts.get(0, 0) * pseudo_prob,
    }
    total = sum(expected.values())
    weights = [total / max(1.0, 2.0 * expected[label]) for label in (0, 1)]
    return torch.tensor(weights, dtype=torch.float32, device=device)


def autocast_enabled(device: torch.device, amp: bool) -> Any:
    enabled = amp and device.type == "cuda"
    if hasattr(torch, "amp"):
        return torch.amp.autocast(device_type=device.type, enabled=enabled)
    return torch.cuda.amp.autocast(enabled=enabled)


def make_grad_scaler(amp: bool) -> torch.cuda.amp.GradScaler:
    if hasattr(torch, "amp"):
        return torch.amp.GradScaler("cuda", enabled=amp)
    return torch.cuda.amp.GradScaler(enabled=amp)


def make_loader(
    dataset: Dataset[Any],
    batch_size: int,
    workers: int,
    shuffle: bool,
    seed: int,
    device: torch.device,
) -> DataLoader[Any]:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        worker_init_fn=worker_init if workers else None,
        generator=generator,
        persistent_workers=workers > 0,
    )


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader[Any],
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler,
    device: torch.device,
    amp: bool,
) -> float:
    model.train()
    total_loss = 0.0
    total_rows = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with autocast_enabled(device, amp):
            logits = model(images)
            loss = criterion(logits, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        batch_rows = labels.size(0)
        total_loss += float(loss.detach().cpu()) * batch_rows
        total_rows += batch_rows

    return total_loss / max(1, total_rows)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader[Any],
    criterion: nn.Module,
    device: torch.device,
    amp: bool,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    total_rows = 0

    dataset = loader.dataset
    multi_view = getattr(dataset, "n_views", 1) > 1
    if multi_view:
        row_labels = torch.tensor(
            [int(row["label"]) for row in dataset.rows], dtype=torch.long
        )
        prob_sums = np.zeros(len(dataset.rows))
        prob_counts = np.zeros(len(dataset.rows))
    else:
        all_labels: list[np.ndarray] = []
        all_probs: list[np.ndarray] = []

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        labels = (row_labels[targets] if multi_view else targets).to(
            device, non_blocking=True
        )
        with autocast_enabled(device, amp):
            logits = model(images)
            loss = criterion(logits, labels)
        probs = torch.softmax(logits.float(), dim=1)[:, 1]

        batch_rows = labels.size(0)
        total_loss += float(loss.detach().cpu()) * batch_rows
        total_rows += batch_rows
        if multi_view:
            batch_probs = probs.detach().cpu().numpy()
            batch_rows_idx = targets.numpy()
            np.add.at(prob_sums, batch_rows_idx, batch_probs)
            np.add.at(prob_counts, batch_rows_idx, 1)
        else:
            all_labels.append(labels.detach().cpu().numpy())
            all_probs.append(probs.detach().cpu().numpy())

    if multi_view:
        y_true = row_labels.numpy()
        prob_1 = prob_sums / np.maximum(prob_counts, 1)
    else:
        y_true = np.concatenate(all_labels)
        prob_1 = np.concatenate(all_probs)
    y_pred = (prob_1 >= 0.5).astype(np.int64)
    return total_loss / max(1, total_rows), y_true, prob_1, y_pred


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    config: dict[str, Any],
    metrics: dict[str, Any],
    epoch: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "config": config,
            "metrics": metrics,
            "epoch": epoch,
        },
        path,
    )


def train_command(args: argparse.Namespace) -> None:
    logger = setup_logging(args.out_dir)
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = bool(args.amp and device.type == "cuda")

    rows = read_csv(args.data_dir / "train_labels.csv")
    if args.limit is not None:
        rows = rows[: args.limit]
    if args.holdout_type:
        train_rows, val_rows = split_holdout_type(rows, args.holdout_type)
        split_strategy = "holdout_type"
    else:
        train_rows, val_rows = split_rows(rows, args.val_size, args.seed)
        split_strategy = "random_stratified"

    config = {
        "data_dir": str(args.data_dir),
        "image_size": args.image_size,
        "batch_size": args.batch_size,
        "workers": args.workers,
        "epochs": args.epochs,
        "limit": args.limit,
        "val_size": args.val_size,
        "split_strategy": split_strategy,
        "holdout_type": args.holdout_type,
        "seed": args.seed,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "channels": args.channels,
        "model": args.model,
        "pretrained": args.pretrained,
        "label_smoothing": args.label_smoothing,
        "augment": args.augment,
        "select_metric": args.select_metric,
        "normalize": args.normalize,
        "view": args.view,
        "pseudo_attacks": args.pseudo_attacks,
        "pseudo_prob": args.pseudo_prob,
        "cache_dir": str(args.cache_dir) if args.cache_dir else None,
        "cache_size": args.cache_size,
        "amp": amp,
        "device": str(device),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "label_counts": group_counts(rows, "label"),
        "type_counts": group_counts(rows, "type"),
    }
    write_json(args.out_dir / "config.json", config)

    logger.info("config=%s", json.dumps(config, sort_keys=True))
    if device.type != "cuda":
        logger.warning("CUDA is not available; training will run on CPU")

    train_dataset = FreuidDataset(
        train_rows,
        args.data_dir,
        args.image_size,
        True,
        augment=args.augment,
        normalize=args.normalize,
        cache_dir=args.cache_dir,
        cache_size=args.cache_size,
        view="patch_random" if args.view == "patch" else "global",
        pseudo_attacks=args.pseudo_attacks,
        pseudo_prob=args.pseudo_prob,
    )
    val_dataset = FreuidDataset(
        val_rows,
        args.data_dir,
        args.image_size,
        True,
        normalize=args.normalize,
        cache_dir=args.cache_dir,
        cache_size=args.cache_size,
        view="patch_grid" if args.view == "patch" else "global",
    )
    train_loader = make_loader(
        train_dataset, args.batch_size, args.workers, True, args.seed, device
    )
    val_loader = make_loader(
        val_dataset, args.batch_size, args.workers, False, args.seed, device
    )

    model = build_model(args.model, args.channels, args.pretrained).to(device)
    criterion = nn.CrossEntropyLoss(
        weight=class_weights(
            train_rows,
            device,
            pseudo_prob=args.pseudo_prob if args.pseudo_attacks else 0.0,
        ),
        label_smoothing=args.label_smoothing,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = make_grad_scaler(amp)

    best_value = float("inf") if args.select_metric == "freuid" else -1.0
    best_metrics: dict[str, Any] = {}
    started = time.time()
    for epoch in range(1, args.epochs + 1):
        epoch_started = time.time()
        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device, amp
        )
        val_loss, y_true, prob_1, y_pred = evaluate(model, val_loader, criterion, device, amp)
        freuid_metrics = freuid_score(y_true, prob_1)
        metrics: dict[str, Any] = {
            "epoch": epoch,
            "epochs": args.epochs,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train_loss": train_loss,
            "val_loss": val_loss,
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "f1": float(f1_score(y_true, y_pred, zero_division=0)),
            "precision": float(precision_score(y_true, y_pred, zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, zero_division=0)),
            **freuid_metrics,
            "elapsed_seconds": time.time() - started,
            "epoch_seconds": time.time() - epoch_started,
            "per_type": per_group_accuracy(val_rows, y_true, y_pred, "type"),
            "per_is_digital": per_group_accuracy(val_rows, y_true, y_pred, "is_digital"),
        }
        logger.info(
            "epoch=%s train_loss=%.5f val_loss=%.5f accuracy=%.4f f1=%.4f freuid=%.5f audet=%.5f apcer@1bpcer=%.5f",
            epoch,
            train_loss,
            val_loss,
            metrics["accuracy"],
            metrics["f1"],
            metrics["freuid"],
            metrics["audet"],
            metrics["apcer_at_1bpcer"],
        )

        write_json(args.out_dir / "metrics.json", metrics)
        write_csv(
            args.out_dir / "val_predictions.csv",
            (
                {
                    "id": row["id"],
                    "label": int(y_true[idx]),
                    "prob_1": f"{prob_1[idx]:.8f}",
                    "pred_label": int(y_pred[idx]),
                    "type": row.get("type", ""),
                    "is_digital": row.get("is_digital", ""),
                }
                for idx, row in enumerate(val_rows)
            ),
            ["id", "label", "prob_1", "pred_label", "type", "is_digital"],
        )
        save_checkpoint(args.out_dir / "last.pt", model, optimizer, config, metrics, epoch)
        metric_value = float(metrics["freuid"] if args.select_metric == "freuid" else metrics["f1"])
        is_best = (
            metric_value < best_value
            if args.select_metric == "freuid"
            else metric_value > best_value
        )
        if is_best:
            best_value = metric_value
            best_metrics = metrics
            save_checkpoint(args.out_dir / "best.pt", model, optimizer, config, metrics, epoch)
        scheduler.step()

    logger.info("best=%s", json.dumps(best_metrics, sort_keys=True))


def load_model(checkpoint_path: Path, device: torch.device) -> tuple[nn.Module, dict[str, Any]]:
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location=device)
    config = checkpoint["config"]
    model_name = str(config.get("model", "small_cnn"))
    model = build_model(model_name, int(config["channels"]), False).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, config


@torch.no_grad()
def predict_command(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, config = load_model(args.checkpoint, device)
    image_size = int(config["image_size"])
    sample_rows = read_csv(args.data_dir / "sample_submission.csv")
    images = public_test_image_map(args.data_dir)
    if not images:
        raise SystemExit(f"No public test images found under {args.data_dir}")

    public_rows = [{"id": image_id, "image_path": str(path)} for image_id, path in images.items()]
    dataset = FreuidDataset(
        public_rows,
        args.data_dir,
        image_size,
        False,
        resolved_paths={image_id: path for image_id, path in images.items()},
        normalize=str(config.get("normalize", "simple")),
        cache_dir=args.cache_dir,
        cache_size=args.cache_size,
        view="patch_grid" if config.get("view") == "patch" else "global",
    )
    loader = make_loader(dataset, args.batch_size, args.workers, False, 42, device)

    prob_sums: dict[str, float] = {}
    prob_counts: dict[str, int] = {}
    for batch in loader:
        image_batch, targets = batch
        image_batch = image_batch.to(device, non_blocking=True)
        logits = model(image_batch)
        probs = torch.softmax(logits.float(), dim=1)[:, 1].detach().cpu().numpy()
        if dataset.n_views > 1:
            ids = [public_rows[int(row_idx)]["id"] for row_idx in targets]
        else:
            ids = [str(image_id) for image_id in targets]
        for image_id, prob in zip(ids, probs, strict=True):
            prob_sums[image_id] = prob_sums.get(image_id, 0.0) + float(prob)
            prob_counts[image_id] = prob_counts.get(image_id, 0) + 1
    probabilities = {
        image_id: prob_sums[image_id] / prob_counts[image_id] for image_id in prob_sums
    }

    submission_rows: list[dict[str, object]] = []
    dummy_count = 0
    for row in sample_rows:
        image_id = row["id"]
        prob = probabilities.get(image_id)
        if prob is None:
            label = args.dummy_label
            dummy_count += 1
        else:
            label = f"{prob:.8f}" if args.score_output else ("1" if prob >= 0.5 else "0")
        submission_rows.append({"id": image_id, "label": label})

    predictions_out = args.predictions_out
    if predictions_out is None:
        predictions_out = args.checkpoint.parent / "public_test_predictions.csv"

    write_csv(args.out, submission_rows, ["id", "label"])
    write_csv(
        predictions_out,
        (
            {
                "id": image_id,
                "prob_1": f"{prob:.8f}",
                "label": int(prob >= 0.5),
            }
            for image_id, prob in sorted(probabilities.items())
        ),
        ["id", "prob_1", "label"],
    )
    print(f"public-test predictions: {len(probabilities)}")
    print(f"submission rows: {len(submission_rows)}")
    print(f"dummy-filled rows: {dummy_count}")
    print(f"wrote submission: {args.out}")
    print(f"wrote public predictions: {predictions_out}")


def main() -> None:
    args = parse_args()
    try:
        if args.command == "train":
            train_command(args)
        elif args.command == "predict":
            predict_command(args)
        else:
            raise SystemExit(f"Unknown command: {args.command}")
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            print(f"CUDA/RAM out of memory: {exc}", file=sys.stderr)
            raise SystemExit(OOM_EXIT_CODE) from exc
        raise


if __name__ == "__main__":
    main()
