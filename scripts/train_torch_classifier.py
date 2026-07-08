from __future__ import annotations

import argparse
import json
import logging
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageOps
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset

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

OOM_EXIT_CODE = 88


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
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--lr", type=float, default=3e-4)
    train.add_argument("--weight-decay", type=float, default=1e-4)
    train.add_argument("--channels", type=int, default=32)
    train.add_argument(
        "--model",
        choices=["small_cnn", "efficient_document"],
        default="efficient_document",
    )
    train.add_argument("--label-smoothing", type=float, default=0.05)
    train.add_argument("--augment", action=argparse.BooleanOptionalAction, default=True)
    train.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)

    predict = subparsers.add_parser("predict", help="Generate a Kaggle submission.")
    predict.add_argument("--data-dir", type=Path, default=COMPETITION_DIR)
    predict.add_argument("--checkpoint", type=Path, required=True)
    predict.add_argument("--out", type=Path, required=True)
    predict.add_argument("--predictions-out", type=Path, default=None)
    predict.add_argument("--batch-size", type=int, default=32)
    predict.add_argument("--workers", type=int, default=2)
    predict.add_argument("--dummy-label", choices=["0", "1"], default="0")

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
    ) -> None:
        self.rows = rows
        self.data_dir = data_dir
        self.image_size = image_size
        self.has_labels = has_labels
        self.resolved_paths = resolved_paths or {}
        self.augment = augment

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, str]:
        row = self.rows[idx]
        path = self.resolved_paths.get(row["id"])
        if path is None:
            path = resolve_image_path(self.data_dir, row["image_path"])

        image = load_image_tensor(path, self.image_size, self.augment)
        if self.has_labels:
            return image, torch.tensor(int(row["label"]), dtype=torch.long)
        return image, row["id"]


def load_image_tensor(path: Path, image_size: int, augment: bool) -> torch.Tensor:
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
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

    arr = (arr - 0.5) / 0.5
    arr = np.transpose(arr, (2, 0, 1))
    return torch.from_numpy(arr.copy())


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


def build_model(model_name: str, channels: int) -> nn.Module:
    if model_name == "small_cnn":
        return SmallCnn(channels)
    if model_name == "efficient_document":
        return EfficientDocumentNet(channels)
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


def class_weights(rows: list[dict[str, str]], device: torch.device) -> torch.Tensor:
    counts = Counter(int(row["label"]) for row in rows)
    total = sum(counts.values())
    weights = [total / max(1, 2 * counts.get(label, 0)) for label in (0, 1)]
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
    all_labels: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with autocast_enabled(device, amp):
            logits = model(images)
            loss = criterion(logits, labels)
        probs = torch.softmax(logits.float(), dim=1)[:, 1]

        batch_rows = labels.size(0)
        total_loss += float(loss.detach().cpu()) * batch_rows
        total_rows += batch_rows
        all_labels.append(labels.detach().cpu().numpy())
        all_probs.append(probs.detach().cpu().numpy())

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
    train_rows, val_rows = split_rows(rows, args.val_size, args.seed)

    config = {
        "data_dir": str(args.data_dir),
        "image_size": args.image_size,
        "batch_size": args.batch_size,
        "workers": args.workers,
        "epochs": args.epochs,
        "limit": args.limit,
        "val_size": args.val_size,
        "seed": args.seed,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "channels": args.channels,
        "model": args.model,
        "label_smoothing": args.label_smoothing,
        "augment": args.augment,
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
        train_rows, args.data_dir, args.image_size, True, augment=args.augment
    )
    val_dataset = FreuidDataset(val_rows, args.data_dir, args.image_size, True)
    train_loader = make_loader(
        train_dataset, args.batch_size, args.workers, True, args.seed, device
    )
    val_loader = make_loader(
        val_dataset, args.batch_size, args.workers, False, args.seed, device
    )

    model = build_model(args.model, args.channels).to(device)
    criterion = nn.CrossEntropyLoss(
        weight=class_weights(train_rows, device),
        label_smoothing=args.label_smoothing,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = make_grad_scaler(amp)

    best_f1 = -1.0
    best_metrics: dict[str, Any] = {}
    started = time.time()
    for epoch in range(1, args.epochs + 1):
        epoch_started = time.time()
        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device, amp
        )
        val_loss, y_true, prob_1, y_pred = evaluate(model, val_loader, criterion, device, amp)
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
            "elapsed_seconds": time.time() - started,
            "epoch_seconds": time.time() - epoch_started,
            "per_type": per_group_accuracy(val_rows, y_true, y_pred, "type"),
            "per_is_digital": per_group_accuracy(val_rows, y_true, y_pred, "is_digital"),
        }
        logger.info(
            "epoch=%s train_loss=%.5f val_loss=%.5f accuracy=%.4f f1=%.4f",
            epoch,
            train_loss,
            val_loss,
            metrics["accuracy"],
            metrics["f1"],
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
        if metrics["f1"] > best_f1:
            best_f1 = float(metrics["f1"])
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
    model = build_model(model_name, int(config["channels"])).to(device)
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
    )
    loader = make_loader(dataset, args.batch_size, args.workers, False, 42, device)

    probabilities: dict[str, float] = {}
    for batch in loader:
        image_batch, ids = batch
        image_batch = image_batch.to(device, non_blocking=True)
        logits = model(image_batch)
        probs = torch.softmax(logits.float(), dim=1)[:, 1].detach().cpu().numpy()
        for image_id, prob in zip(ids, probs, strict=True):
            probabilities[str(image_id)] = float(prob)

    submission_rows: list[dict[str, object]] = []
    dummy_count = 0
    for row in sample_rows:
        image_id = row["id"]
        prob = probabilities.get(image_id)
        if prob is None:
            label = args.dummy_label
            dummy_count += 1
        else:
            label = "1" if prob >= 0.5 else "0"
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
