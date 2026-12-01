"""Shared image preparation and processed-dataset output."""

import math
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps


PROJECT_ROOT = Path(__file__).resolve().parents[2]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def find_images(input_dir, recursive=False):
    paths = input_dir.rglob("*") if recursive else input_dir.iterdir()
    images = sorted(path for path in paths
                    if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)
    if not images:
        raise ValueError(f"No images found in {input_dir}")
    return images


def load_rgb(path, correct_orientation=True):
    with Image.open(path) as original:
        image = ImageOps.exif_transpose(original) if correct_orientation else original
        return image.convert("RGB")


def center_square(image):
    side = min(image.size)
    left = (image.width - side) // 2
    top = (image.height - side) // 2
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
    # Grayscale images may have no saturated pixels.
    if selected.size == 0:
        selected = pixels.reshape(-1, 3)
    return torch.from_numpy(selected.mean(axis=0).astype(np.float32))


def prepare_square_image(path, size, correct_orientation=True):
    image = load_rgb(path, correct_orientation=correct_orientation)
    return center_square(image).resize((size, size), Image.Resampling.LANCZOS)


def write_lines(path, lines):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(temporary, path)


class DatasetWriter:
    """Keep saved image IDs, color rows, and manifest paths in sync."""

    def __init__(self, output_dir):
        self.output_dir = output_dir
        (output_dir / "images").mkdir(parents=True, exist_ok=True)
        self.colors = []
        self.manifest = []
        self.sources = []

    def __len__(self):
        return len(self.manifest)

    def add_image(self, image, filename, color=None, source=None):
        relative_path = Path("images") / filename
        destination = self.output_dir / relative_path
        image.save(destination, quality=95)
        if color is None:
            # Use the pixels the training loader will actually see.
            color = central_color(load_rgb(destination, correct_orientation=False),
                                  min_saturation=0.2)
        image_id = len(self) + 1
        self.colors.append(color)
        self.manifest.append(f"{image_id} {relative_path.as_posix()}")
        if source is not None:
            self.sources.append(f"{image_id} {source.as_posix()}")

    def finish(self):
        temporary = self.output_dir / "colors.pt.tmp"
        torch.save(torch.stack(self.colors), temporary)
        os.replace(temporary, self.output_dir / "colors.pt")
        write_lines(self.output_dir / "images.txt", self.manifest)
        if self.sources:
            write_lines(self.output_dir / "sources.txt", self.sources)
