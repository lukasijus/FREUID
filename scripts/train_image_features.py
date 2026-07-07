from __future__ import annotations

import argparse
import pickle
import time
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, f1_score, log_loss, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from freuid_common import (
    COMPETITION_DIR,
    extract_features,
    group_counts,
    label_group_key,
    per_group_accuracy,
    read_csv,
    resolve_image_path,
    write_csv,
    write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a CPU-safe FREUID image-feature classifier."
    )
    parser.add_argument("--data-dir", type=Path, default=COMPETITION_DIR)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/image_features"))
    parser.add_argument("--image-size", type=int, default=32)
    parser.add_argument("--val-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit training rows for smoke tests.",
    )
    parser.add_argument(
        "--max-iter",
        type=int,
        default=1000,
        help="SGDClassifier max_iter.",
    )
    parser.add_argument(
        "--class-weight",
        choices=["balanced", "none"],
        default="balanced",
    )
    return parser.parse_args()


def load_features(
    rows: list[dict[str, str]], data_dir: Path, image_size: int
) -> tuple[np.ndarray, np.ndarray]:
    features: list[np.ndarray] = []
    labels: list[int] = []
    started = time.time()
    for idx, row in enumerate(rows, start=1):
        image = resolve_image_path(data_dir, row["image_path"])
        features.append(extract_features(image, image_size))
        labels.append(int(row["label"]))
        if idx % 1000 == 0:
            elapsed = time.time() - started
            print(f"loaded {idx}/{len(rows)} images in {elapsed:.1f}s")
    return np.vstack(features), np.asarray(labels, dtype=np.int64)


def safe_log_loss(y_true: np.ndarray, probabilities: np.ndarray) -> float | None:
    try:
        return float(log_loss(y_true, probabilities, labels=[0, 1]))
    except ValueError:
        return None


def main() -> None:
    args = parse_args()
    rows = read_csv(args.data_dir / "train_labels.csv")
    if args.limit is not None:
        rows = rows[: args.limit]

    labels = [row["label"] for row in rows]
    strata = [label_group_key(row) for row in rows]
    min_stratum_count = min(Counter(strata).values())
    stratify = strata if min_stratum_count >= 2 else labels

    train_rows, val_rows = train_test_split(
        rows,
        test_size=args.val_size,
        random_state=args.seed,
        shuffle=True,
        stratify=stratify,
    )

    print(f"train rows: {len(train_rows)}")
    print(f"val rows: {len(val_rows)}")
    print(f"label counts: {group_counts(rows, 'label')}")
    print(f"type counts: {group_counts(rows, 'type')}")

    x_train, y_train = load_features(train_rows, args.data_dir, args.image_size)
    x_val, y_val = load_features(val_rows, args.data_dir, args.image_size)

    class_weight = None if args.class_weight == "none" else "balanced"
    classifier = SGDClassifier(
        loss="log_loss",
        class_weight=class_weight,
        random_state=args.seed,
        max_iter=args.max_iter,
        tol=1e-3,
        n_jobs=-1,
    )
    model = make_pipeline(StandardScaler(), classifier)
    model.fit(x_train, y_train)

    val_prob = model.predict_proba(x_val)[:, 1]
    val_pred = (val_prob >= 0.5).astype(np.int64)

    metrics: dict[str, object] = {
        "image_size": args.image_size,
        "seed": args.seed,
        "limit": args.limit,
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "class_weight": args.class_weight,
        "accuracy": float(accuracy_score(y_val, val_pred)),
        "f1": float(f1_score(y_val, val_pred, zero_division=0)),
        "precision": float(precision_score(y_val, val_pred, zero_division=0)),
        "recall": float(recall_score(y_val, val_pred, zero_division=0)),
        "log_loss": safe_log_loss(y_val, np.column_stack([1.0 - val_prob, val_prob])),
        "label_counts": group_counts(rows, "label"),
        "train_label_counts": dict(Counter(map(str, y_train))),
        "val_label_counts": dict(Counter(map(str, y_val))),
        "per_type": per_group_accuracy(val_rows, y_val, val_pred, "type"),
        "per_is_digital": per_group_accuracy(val_rows, y_val, val_pred, "is_digital"),
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.out_dir / "model.pkl"
    with model_path.open("wb") as handle:
        pickle.dump(
            {
                "model": model,
                "image_size": args.image_size,
                "seed": args.seed,
                "metrics": metrics,
            },
            handle,
        )

    write_json(args.out_dir / "metrics.json", metrics)
    write_csv(
        args.out_dir / "val_predictions.csv",
        (
            {
                "id": row["id"],
                "label": int(y_val[idx]),
                "prob_1": f"{val_prob[idx]:.8f}",
                "pred_label": int(val_pred[idx]),
                "type": row.get("type", ""),
                "is_digital": row.get("is_digital", ""),
            }
            for idx, row in enumerate(val_rows)
        ),
        ["id", "label", "prob_1", "pred_label", "type", "is_digital"],
    )

    print(f"saved model: {model_path}")
    print(f"accuracy={metrics['accuracy']:.4f} f1={metrics['f1']:.4f}")
    if metrics["log_loss"] is not None:
        print(f"log_loss={metrics['log_loss']:.4f}")


if __name__ == "__main__":
    main()
