from __future__ import annotations

import argparse
import csv
import subprocess
from datetime import datetime, timezone
from pathlib import Path

COMPETITION = "the-freuid-challenge-2026-ijcai-ecai"
DEFAULT_SAMPLE = Path(COMPETITION) / "sample_submission.csv"
DEFAULT_SUBMISSION = Path("submissions/majority.csv")


def read_submission(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        return fieldnames, list(reader)


def validate_submission(submission_path: Path, sample_path: Path) -> None:
    if not submission_path.exists():
        raise SystemExit(f"Submission file does not exist: {submission_path}")
    if not sample_path.exists():
        raise SystemExit(f"Sample submission file does not exist: {sample_path}")

    submission_fields, submission_rows = read_submission(submission_path)
    sample_fields, sample_rows = read_submission(sample_path)

    expected_fields = ["id", "label"]
    if submission_fields != expected_fields:
        raise SystemExit(
            f"Submission header must be {expected_fields}, got {submission_fields}"
        )
    if sample_fields != expected_fields:
        raise SystemExit(f"Sample header must be {expected_fields}, got {sample_fields}")
    if len(submission_rows) != len(sample_rows):
        raise SystemExit(
            f"Submission has {len(submission_rows)} rows but sample has "
            f"{len(sample_rows)} rows"
        )

    submission_ids = [row["id"] for row in submission_rows]
    sample_ids = [row["id"] for row in sample_rows]
    if len(set(submission_ids)) != len(submission_ids):
        raise SystemExit("Submission contains duplicate ids")
    if submission_ids != sample_ids:
        raise SystemExit("Submission ids must exactly match sample_submission.csv order")

    empty_labels = [row["id"] for row in submission_rows if row["label"] == ""]
    if empty_labels:
        raise SystemExit(f"Submission contains empty labels, first id: {empty_labels[0]}")

    labels = sorted(set(row["label"] for row in submission_rows))
    print(f"Validated {len(submission_rows)} rows in {submission_path}")
    print(f"Unique labels: {labels[:20]}{' ...' if len(labels) > 20 else ''}")


def default_message(submission_path: Path) -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    return f"{submission_path.name} submitted {timestamp}"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate and submit a FREUID CSV to Kaggle."
    )
    parser.add_argument("submission", nargs="?", type=Path, default=DEFAULT_SUBMISSION)
    parser.add_argument("-m", "--message", default=None)
    parser.add_argument("--sample", type=Path, default=DEFAULT_SAMPLE)
    parser.add_argument("--competition", default=COMPETITION)
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Actually submit to Kaggle. Without this flag, only validate.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Pass --quiet to the Kaggle CLI during real submission.",
    )
    args = parser.parse_args()

    validate_submission(args.submission, args.sample)

    message = args.message or default_message(args.submission)
    command = [
        "kaggle",
        "competitions",
        "submit",
        "-c",
        args.competition,
        "-f",
        str(args.submission),
        "-m",
        message,
    ]
    if args.quiet:
        command.append("--quiet")

    if not args.yes:
        print("Dry run only. Add --yes to submit.")
        print("Command:", " ".join(command))
        return

    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
