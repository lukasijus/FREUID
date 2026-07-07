from __future__ import annotations

import argparse
import csv
import io
import shutil
import subprocess
import zipfile
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

DEFAULT_ZIP = Path("the-freuid-challenge-2026-ijcai-ecai.zip")
CANVAS_SIZE = (1280, 720)
FPS = 24


@dataclass(frozen=True)
class Sample:
    image_path: str
    label: str
    is_digital: str
    doc_type: str


def read_samples(archive: zipfile.ZipFile) -> list[Sample]:
    with archive.open("train_sample_labels.csv") as handle:
        text = io.TextIOWrapper(handle, encoding="utf-8", newline="")
        return [
            Sample(
                image_path=row["image_path"],
                label=row["label"],
                is_digital=row["is_digital"],
                doc_type=row["type"],
            )
            for row in csv.DictReader(text)
        ]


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


def load_font(
    size: int, bold: bool = False
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        (
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
            if bold
            else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
        ),
        (
            "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf"
            if bold
            else "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"
        ),
    ]
    for candidate in candidates:
        path = Path(candidate)
        if path.exists():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def cover_resize(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    width, height = image.size
    target_width, target_height = size
    scale = max(target_width / width, target_height / height)
    resized = image.resize(
        (round(width * scale), round(height * scale)), Image.Resampling.LANCZOS
    )
    left = (resized.width - target_width) // 2
    top = (resized.height - target_height) // 2
    return resized.crop((left, top, left + target_width, top + target_height))


def pixelated_preview(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    preview = cover_resize(image.convert("RGB"), size)
    preview = preview.filter(ImageFilter.GaussianBlur(radius=5))
    small = preview.resize((size[0] // 18, size[1] // 18), Image.Resampling.BILINEAR)
    return small.resize(size, Image.Resampling.NEAREST)


def draw_label(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    text: str,
    fill: tuple[int, int, int],
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
) -> None:
    x, y = xy
    bbox = draw.textbbox((x, y), text, font=font)
    pad_x = 14
    pad_y = 8
    rect = (bbox[0] - pad_x, bbox[1] - pad_y, bbox[2] + pad_x, bbox[3] + pad_y)
    draw.rounded_rectangle(rect, radius=10, fill=fill)
    draw.text((x, y), text, fill=(248, 250, 252), font=font)


def render_frame(
    archive: zipfile.ZipFile,
    sample: Sample,
    sample_index: int,
    total_samples: int,
    local_frame: int,
    frames_per_sample: int,
) -> Image.Image:
    with archive.open(resolve_member(archive, sample.image_path)) as handle:
        with Image.open(handle) as source:
            document = pixelated_preview(source, (760, 520))

    canvas = Image.new("RGB", CANVAS_SIZE, (16, 18, 22))
    draw = ImageDraw.Draw(canvas)

    accent = (38, 166, 154) if sample.label == "0" else (226, 91, 91)
    muted = (92, 104, 116)
    panel = Image.new("RGB", (820, 580), (28, 31, 36))
    panel.paste(document, (30, 30))
    canvas.paste(panel, (60, 70))

    title_font = load_font(34, bold=True)
    body_font = load_font(24)
    small_font = load_font(18)
    number_font = load_font(44, bold=True)

    draw.text((930, 92), "Review", fill=(245, 247, 250), font=title_font)
    draw.text(
        (930, 142),
        f"{sample_index + 1:02d} / {total_samples:02d}",
        fill=(171, 181, 191),
        font=body_font,
    )

    status = "reference label 0" if sample.label == "0" else "reference label 1"
    draw_label(draw, (930, 210), status, accent, body_font)
    draw_label(
        draw,
        (930, 280),
        "digital" if sample.is_digital == "True" else "physical",
        (55, 65, 81),
        body_font,
    )
    draw_label(draw, (930, 350), sample.doc_type, (55, 65, 81), body_font)

    progress = (sample_index + local_frame / frames_per_sample) / total_samples
    draw.rounded_rectangle((930, 500, 1180, 512), radius=6, fill=(50, 56, 64))
    draw.rounded_rectangle(
        (930, 500, int(930 + 250 * progress), 512),
        radius=6,
        fill=accent,
    )
    draw.text((930, 536), "starter sample pass", fill=(148, 160, 172), font=small_font)

    draw.rounded_rectangle((72, 82, 232, 136), radius=12, fill=(20, 24, 30))
    draw.text((96, 92), "FREUID", fill=(245, 247, 250), font=body_font)

    label_counts = {"0": 0, "1": 0}
    label_counts[sample.label] = 1
    draw.rounded_rectangle((86, 576, 326, 632), radius=10, fill=(20, 24, 30))
    draw.text((92, 586), str(label_counts["1"]), fill=accent, font=number_font)
    draw.text((150, 602), "flagged sample", fill=(196, 205, 214), font=small_font)
    draw.text((92, 642), "privacy-blurred source preview", fill=muted, font=small_font)

    return canvas


def run_ffmpeg(frame_dir: Path, poster: Path, webm: Path, mp4: Path) -> None:
    frame_pattern = str(frame_dir / "frame_%05d.png")
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-framerate",
            str(FPS),
            "-i",
            frame_pattern,
            "-c:v",
            "libvpx-vp9",
            "-b:v",
            "0",
            "-crf",
            "34",
            "-pix_fmt",
            "yuv420p",
            str(webm),
        ],
        check=True,
    )
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-framerate",
            str(FPS),
            "-i",
            frame_pattern,
            "-c:v",
            "libx264",
            "-crf",
            "23",
            "-preset",
            "medium",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(mp4),
        ],
        check=True,
    )
    shutil.copyfile(frame_dir / "frame_00001.png", poster)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render FREUID starter demo assets.")
    parser.add_argument("--zip", type=Path, default=DEFAULT_ZIP)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("demo/generated/freuid")
    )
    parser.add_argument(
        "--work-dir", type=Path, default=Path("demo-captures/vision-demo/freuid")
    )
    parser.add_argument("--duration-seconds", type=int, default=18)
    args = parser.parse_args()

    if not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg is required to render video assets")

    frame_dir = args.work_dir / "frames"
    if frame_dir.exists():
        shutil.rmtree(frame_dir)
    frame_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    total_frames = args.duration_seconds * FPS
    with zipfile.ZipFile(args.zip) as archive:
        samples = read_samples(archive)
        frames_per_sample = max(1, total_frames // len(samples))
        frame_number = 1
        for frame_index in range(total_frames):
            sample_index = min(frame_index // frames_per_sample, len(samples) - 1)
            local_frame = frame_index % frames_per_sample
            frame = render_frame(
                archive,
                samples[sample_index],
                sample_index,
                len(samples),
                local_frame,
                frames_per_sample,
            )
            frame.save(frame_dir / f"frame_{frame_number:05d}.png")
            frame_number += 1

    run_ffmpeg(
        frame_dir=frame_dir,
        poster=args.output_dir / "hero-workflow-poster.png",
        webm=args.output_dir / "hero-workflow.webm",
        mp4=args.output_dir / "hero-workflow.mp4",
    )

    print(f"Wrote demo assets to {args.output_dir}")


if __name__ == "__main__":
    main()
