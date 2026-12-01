"""Prepare face images: uv run python src/preprocess_faces.py.

Center-crops to a square and resizes to 128px by default. This does not
detect or align faces. Exact duplicate crops are excluded before splitting.
"""

import argparse
import hashlib
import os
from pathlib import Path

import torch
from PIL import Image, ImageOps

from preprocess import central_color
from preprocess_flowers import center_square


PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def preprocess(input_dir, output_dir, size):
    files = sorted(path for path in input_dir.rglob("*")
                   if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)
    if not files:
        raise ValueError(f"No images found in {input_dir}")
    (output_dir / "images").mkdir(parents=True, exist_ok=True)
    seen = set()
    colors, manifest, sources = [], [], []
    for index, source in enumerate(files, start=1):
        with Image.open(source) as original:
            image = center_square(ImageOps.exif_transpose(original).convert("RGB"))
            image = image.resize((size, size), Image.Resampling.LANCZOS)
        digest = hashlib.sha256(image.tobytes()).digest()
        if digest not in seen:
            seen.add(digest)
            image_id = len(manifest) + 1
            relative = f"images/{image_id:06d}.jpg"
            destination = output_dir / relative
            image.save(destination, quality=95)
            with Image.open(destination) as saved:
                colors.append(central_color(saved.convert("RGB"), min_saturation=0.2))
            manifest.append(f"{image_id} {relative}")
            sources.append(f"{image_id} {source.relative_to(input_dir).as_posix()}")
        if index % 1000 == 0:
            print(f"Processed {index}/{len(files)} source images", flush=True)
    temporary = output_dir / "colors.pt.tmp"
    torch.save(torch.stack(colors), temporary)
    os.replace(temporary, output_dir / "colors.pt")
    for name, lines in (("images.txt", manifest), ("sources.txt", sources)):
        temporary = output_dir / f"{name}.tmp"
        temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
        os.replace(temporary, output_dir / name)
    print(f"Saved {len(manifest)} faces to {output_dir}; "
          f"excluded {len(files) - len(manifest)} duplicate crops", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=PROJECT_ROOT / "data/raw/Humans")
    parser.add_argument("--size", type=int, choices=(64, 128), default=128)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or PROJECT_ROOT / f"data/processed_faces_{args.size}"
    preprocess(args.input_dir, output, args.size)


if __name__ == "__main__":
    main()
