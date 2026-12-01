"""Prepare Oxford Flowers-17 images for color-conditioned training.

Run with: uv run python src/preprocess_flowers.py
"""

import argparse
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "data/raw/flowers17/jpg"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def center_square(image):
    side = min(image.size)
    left = (image.width - side) // 2
    top = (image.height - side) // 2
    return image.crop((left, top, left + side, top + side))


def petal_color(image):
    """Estimate a central non-green flower color, avoiding leaf pixels."""
    side = round(image.width * 0.6)
    left = (image.width - side) // 2
    center = image.crop((left, left, left + side, left + side))
    rgb = np.asarray(center, dtype=np.float32) / 255.0
    hsv = np.asarray(center.convert("HSV"), dtype=np.uint8)
    hue = hsv[:, :, 0].astype(np.int16)
    saturation = hsv[:, :, 1].astype(np.float32) / 255.0
    value = hsv[:, :, 2].astype(np.float32) / 255.0

    colored = (saturation >= 0.22) & (value >= 0.18) & ~((hue >= 55) & (hue <= 130))
    if colored.sum() >= rgb.shape[0] * rgb.shape[1] * 0.03:
        # Choose the largest hue group, so mixed petal colors do not average to gray.
        groups = np.minimum(hue[colored] // 16, 15)
        dominant = np.bincount(groups, minlength=16).argmax()
        selected = rgb[colored & (hue // 16 == dominant)]
    else:
        # White petals often have little saturation.
        bright = (value >= 0.65) & (saturation < 0.22)
        selected = rgb[bright] if bright.any() else rgb.reshape(-1, 3)
    return torch.from_numpy(np.median(selected, axis=0).astype(np.float32))


def preprocess(input_dir, output_dir, size=128):
    files = sorted(path for path in input_dir.iterdir()
                   if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)
    if not files:
        raise ValueError(f"No images found in {input_dir}")

    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    colors = torch.empty((len(files), 3), dtype=torch.float32)
    lines = []
    for row, source in enumerate(files):
        destination = images_dir / source.name
        with Image.open(source) as original:
            image = center_square(original.convert("RGB")).resize((size, size), Image.Resampling.LANCZOS)
            colors[row] = petal_color(image)
            image.save(destination, quality=95)
        lines.append(f"{row + 1} images/{source.name}")

    color_temp = output_dir / "colors.pt.tmp"
    manifest_temp = output_dir / "images.txt.tmp"
    torch.save(colors, color_temp)
    manifest_temp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(color_temp, output_dir / "colors.pt")
    os.replace(manifest_temp, output_dir / "images.txt")
    print(f"Saved {len(lines)} flower images to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--size", type=int, choices=(64, 128), default=128)
    parser.add_argument("--output-dir", type=Path,
                        help="default: data/processed_flowers_<size>")
    args = parser.parse_args()
    output_dir = args.output_dir or PROJECT_ROOT / f"data/processed_flowers_{args.size}"
    preprocess(args.input_dir, output_dir, args.size)


if __name__ == "__main__":
    main()
