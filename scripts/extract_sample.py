from __future__ import annotations

import argparse
import csv
import io
import shutil
import zipfile
from pathlib import Path

DEFAULT_ZIP = Path("the-freuid-challenge-2026-ijcai-ecai.zip")


def read_rows(archive: zipfile.ZipFile, label_file: str) -> list[dict[str, str]]:
    with archive.open(label_file) as handle:
        text = io.TextIOWrapper(handle, encoding="utf-8", newline="")
        return list(csv.DictReader(text))


def resolve_member(archive: zipfile.ZipFile, member: str) -> str:
    names = set(archive.namelist())
    if member in names:
        return member

    path = Path(member)
    if len(path.parts) > 1:
        nested_member = str(Path(path.parts[0]) / member)
        if nested_member in names:
            return nested_member

    raise KeyError(f"{member} was not found in the archive")


def extract_file(archive: zipfile.ZipFile, member: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with (
        archive.open(resolve_member(archive, member)) as source,
        destination.open("wb") as target,
    ):
        shutil.copyfileobj(source, target)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract a small labeled FREUID sample for local exploration."
    )
    parser.add_argument("--zip", type=Path, default=DEFAULT_ZIP)
    parser.add_argument("--labels", default="train_sample_labels.csv")
    parser.add_argument("--out", type=Path, default=Path("data/sample"))
    parser.add_argument("--limit", type=int, default=0, help="0 means all rows")
    args = parser.parse_args()

    with zipfile.ZipFile(args.zip) as archive:
        rows = read_rows(archive, args.labels)
        selected_rows = rows[: args.limit] if args.limit else rows

        labels_out = args.out / args.labels
        labels_out.parent.mkdir(parents=True, exist_ok=True)
        with labels_out.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(selected_rows)

        for row in selected_rows:
            image_path = row["image_path"]
            extract_file(archive, image_path, args.out / image_path)

    print(f"Extracted {len(selected_rows)} labeled rows to {args.out}")


if __name__ == "__main__":
    main()
