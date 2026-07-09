from __future__ import annotations

import argparse
from pathlib import Path

try:
    from freuid_common import COMPETITION_DIR, read_csv, write_csv
except ModuleNotFoundError:
    from scripts.freuid_common import COMPETITION_DIR, read_csv, write_csv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Average prob_1 across prediction CSVs into one submission."
    )
    parser.add_argument(
        "predictions",
        type=Path,
        nargs="+",
        help="public_test_predictions.csv files (id, prob_1 columns).",
    )
    parser.add_argument("--data-dir", type=Path, default=COMPETITION_DIR)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dummy-label", default="0")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    sums: dict[str, float] = {}
    counts: dict[str, int] = {}
    for path in args.predictions:
        rows = read_csv(path)
        if not rows:
            raise SystemExit(f"No rows in {path}")
        for row in rows:
            image_id = row["id"]
            sums[image_id] = sums.get(image_id, 0.0) + float(row["prob_1"])
            counts[image_id] = counts.get(image_id, 0) + 1
        print(f"loaded {len(rows)} predictions from {path}")

    sample_rows = read_csv(args.data_dir / "sample_submission.csv")
    submission_rows: list[dict[str, object]] = []
    dummy_count = 0
    for row in sample_rows:
        image_id = row["id"]
        if image_id in sums:
            label = f"{sums[image_id] / counts[image_id]:.8f}"
        else:
            label = args.dummy_label
            dummy_count += 1
        submission_rows.append({"id": image_id, "label": label})

    write_csv(args.out, submission_rows, ["id", "label"])
    print(f"models averaged: {len(args.predictions)}")
    print(f"submission rows: {len(submission_rows)} (dummy-filled: {dummy_count})")
    print(f"wrote: {args.out}")


if __name__ == "__main__":
    main()
