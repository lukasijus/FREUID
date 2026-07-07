from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np

from freuid_common import (
    COMPETITION_DIR,
    extract_features,
    public_test_image_map,
    read_csv,
    write_csv,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate FREUID predictions/submission from image-feature model."
    )
    parser.add_argument("--data-dir", type=Path, default=COMPETITION_DIR)
    parser.add_argument("--model", type=Path, default=Path("runs/image_features/model.pkl"))
    parser.add_argument("--out", type=Path, default=Path("submissions/image_features.csv"))
    parser.add_argument(
        "--predictions-out",
        type=Path,
        default=Path("runs/image_features/public_test_predictions.csv"),
    )
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--dummy-label", choices=["0", "1"], default="0")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sample_rows = read_csv(args.data_dir / "sample_submission.csv")
    images = public_test_image_map(args.data_dir)
    if not images:
        raise SystemExit(f"No public test images found under {args.data_dir}")

    with args.model.open("rb") as handle:
        payload = pickle.load(handle)
    model = payload["model"]
    image_size = int(payload["image_size"])

    probabilities: dict[str, float] = {}
    for idx, (image_id, path) in enumerate(sorted(images.items()), start=1):
        features = extract_features(path, image_size).reshape(1, -1)
        prob = float(model.predict_proba(features)[0, 1])
        probabilities[image_id] = prob
        if idx % 1000 == 0:
            print(f"predicted {idx}/{len(images)} public-test images")

    submission_rows: list[dict[str, object]] = []
    missing_public_images: list[str] = []
    dummy_count = 0
    for row in sample_rows:
        image_id = row["id"]
        prob = probabilities.get(image_id)
        if prob is None:
            label = args.dummy_label
            dummy_count += 1
            if image_id in images:
                missing_public_images.append(image_id)
        else:
            label = "1" if prob >= args.threshold else "0"
        submission_rows.append({"id": image_id, "label": label})

    write_csv(args.out, submission_rows, ["id", "label"])
    write_csv(
        args.predictions_out,
        (
            {
                "id": image_id,
                "prob_1": f"{prob:.8f}",
                "label": int(prob >= args.threshold),
            }
            for image_id, prob in sorted(probabilities.items())
        ),
        ["id", "prob_1", "label"],
    )

    if missing_public_images:
        raise SystemExit(
            f"Internal error: sample rows missed available public images, "
            f"first={missing_public_images[0]}"
        )

    public_in_sample = sum(1 for row in sample_rows if row["id"] in probabilities)
    print(f"public-test predictions: {len(probabilities)}")
    print(f"public-test ids present in sample: {public_in_sample}")
    print(f"dummy-filled rows: {dummy_count}")
    print(f"wrote submission: {args.out}")
    print(f"wrote public predictions: {args.predictions_out}")


if __name__ == "__main__":
    main()
