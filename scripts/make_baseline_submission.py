from __future__ import annotations

import argparse
import csv
import io
import zipfile
from collections import Counter
from pathlib import Path

DEFAULT_ZIP = Path("the-freuid-challenge-2026-ijcai-ecai.zip")


def read_rows(archive: zipfile.ZipFile, name: str) -> list[dict[str, str]]:
    with archive.open(name) as handle:
        text = io.TextIOWrapper(handle, encoding="utf-8", newline="")
        return list(csv.DictReader(text))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create a trivial majority-class FREUID submission."
    )
    parser.add_argument("--zip", type=Path, default=DEFAULT_ZIP)
    parser.add_argument("--out", type=Path, default=Path("submissions/majority.csv"))
    args = parser.parse_args()

    with zipfile.ZipFile(args.zip) as archive:
        train_rows = read_rows(archive, "train_labels.csv")
        sample_rows = read_rows(archive, "sample_submission.csv")

    label_counts = Counter(row["label"] for row in train_rows)
    majority_label = label_counts.most_common(1)[0][0]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["id", "label"])
        writer.writeheader()
        writer.writerows(
            {"id": row["id"], "label": majority_label} for row in sample_rows
        )

    print(f"Training label counts: {dict(label_counts)}")
    print(f"Wrote {len(sample_rows)} rows with label={majority_label} to {args.out}")


if __name__ == "__main__":
    main()
