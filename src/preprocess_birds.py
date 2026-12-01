"""Crop CUB-200-2011 birds and extract a central, saturation-filtered RGB color.

    uv run python src/preprocess_birds.py

"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = PROJECT_ROOT / "data/raw/CUB_200_2011"
DEFAULT_OUTPUT = PROJECT_ROOT / "data/processed_128"


def read_images(path: Path) -> dict[int, Path]:
    images = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        image_id, relative_path = line.split(maxsplit=1)
        image_id = int(image_id)
        if image_id in images:
            raise ValueError(f"Duplicate image ID {image_id} in {path}")
        relative = Path(relative_path)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Unsafe image path: {relative_path}")
        images[image_id] = relative
    return images


def read_boxes(path: Path) -> dict[int, tuple[float, float, float, float]]:
    boxes = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        image_id_text, x, y, width, height = line.split()
        image_id = int(image_id_text)
        values = tuple(map(float, (x, y, width, height)))
        if image_id in boxes or not all(map(math.isfinite, values)):
            raise ValueError(f"Invalid or duplicate box for image ID {image_id}")
        if values[2] <= 0 or values[3] <= 0:
            raise ValueError(f"Non-positive box size for image ID {image_id}")
        boxes[image_id] = values
    return boxes


def square_crop(image: Image.Image, box: tuple[float, float, float, float]) -> Image.Image:
    """Crop a square around the box, with 10% added to its longer side.

    Keep the square inside the original image. If the requested square is
    larger than the image's shorter side, use the largest square that fits.
    """
    x, y, width, height = box
    side = min(math.ceil(max(width, height) * 1.10 - 1e-9), image.width, image.height)
    center_x = x + width / 2
    center_y = y + height / 2
    left = min(max(round(center_x - side / 2), 0), image.width - side)
    top = min(max(round(center_y - side / 2), 0), image.height - side)
    return image.crop((left, top, left + side, top + side))


def central_color(crop: Image.Image, min_saturation: float) -> torch.Tensor:
    """Mean RGB of saturated pixels in the centered 50% of crop area."""
    width = max(1, round(crop.width * math.sqrt(0.5)))
    height = max(1, round(crop.height * math.sqrt(0.5)))
    left = (crop.width - width) // 2
    top = (crop.height - height) // 2
    right = left + width
    bottom = top + height
    pixels = np.asarray(crop.crop((left, top, right, bottom)), dtype=np.float32) / 255.0
    maximum = pixels.max(axis=2)
    minimum = pixels.min(axis=2)
    saturation = np.divide(
        maximum - minimum,
        maximum,
        out=np.zeros_like(maximum),
        where=maximum > 0,
    )
    selected = pixels[saturation >= min_saturation]
    # White, gray, and black birds can have no saturated pixels at all.
    if selected.size == 0:
        selected = pixels.reshape(-1, 3)
    return torch.from_numpy(selected.mean(axis=0).astype(np.float32))


def preprocess(dataset: Path, output: Path, min_saturation: float = 0.2) -> None:
    images = read_images(dataset / "images.txt")
    boxes = read_boxes(dataset / "bounding_boxes.txt")
    if not images or images.keys() != boxes.keys():
        raise ValueError("Image IDs in images.txt and bounding_boxes.txt must match")

    image_ids = sorted(images)
    if image_ids != list(range(1, len(image_ids) + 1)):
        raise ValueError("Image IDs must be consecutive from 1 for colors.pt row indexing")

    output.mkdir(parents=True, exist_ok=True)
    colors = torch.empty((len(image_ids), 3), dtype=torch.float32)
    limited_squares = 0
    for image_id in image_ids:
        source = dataset / "images" / images[image_id]
        destination = output / images[image_id]
        with Image.open(source) as original:
            # Annotations use the stored image's pixel coordinates.
            image = original.convert("RGB")
            _, _, box_width, box_height = boxes[image_id]
            if math.ceil(max(box_width, box_height) * 1.10 - 1e-9) > min(image.size):
                limited_squares += 1
            crop = square_crop(image, boxes[image_id])
            colors[image_id - 1] = central_color(crop, min_saturation)
            resized = crop.resize((128, 128), Image.Resampling.LANCZOS)
            destination.parent.mkdir(parents=True, exist_ok=True)
            resized.save(destination, quality=95)

        if image_id % 1000 == 0:
            print(f"Processed {image_id}/{len(image_ids)} images", flush=True)

    temporary = output / "colors.pt.tmp"
    torch.save(colors, temporary)
    os.replace(temporary, output / "colors.pt")
    manifest_temporary = output / "images.txt.tmp"
    manifest_temporary.write_text(
        "".join(f"{image_id} {images[image_id].as_posix()}\n" for image_id in image_ids),
        encoding="utf-8",
    )
    os.replace(manifest_temporary, output / "images.txt")
    print(f"Saved {len(image_ids)} crops and {output / 'colors.pt'}")
    print(f"Squares capped by source image dimensions: {limited_squares}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--min-saturation", type=float, default=0.2)
    args = parser.parse_args()
    if not 0 <= args.min_saturation <= 1:
        parser.error("--min-saturation must be between 0 and 1")
    preprocess(args.dataset, args.output, args.min_saturation)


if __name__ == "__main__":
    main()
