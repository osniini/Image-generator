"""Prepare the combined butterfly images for color-conditioned training.

Run: uv run python src/preprocess_butterflies.py
Reads the single image folder at data/raw/butterflies.
Creates both 64px and 128px datasets by default.
"""

import argparse
import os
from pathlib import Path

import torch
from PIL import Image, ImageOps

from preprocess import central_color
from preprocess_flowers import center_square


PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}


def preprocess(input_dir, output_dir, size):
    files = sorted(path for path in input_dir.iterdir()
                   if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)
    if not files:
        raise ValueError(f'No images found in {input_dir}')

    output_dir.mkdir(parents=True, exist_ok=True)
    colors = torch.empty((len(files), 3), dtype=torch.float32)
    manifest = []
    for row, source in enumerate(files):
        relative = Path('images') / source.name
        destination = output_dir / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(source) as original:
            image = center_square(ImageOps.exif_transpose(original).convert('RGB'))
            image = image.resize((size, size), Image.Resampling.LANCZOS)
            image.save(destination, quality=95)
        # Extract conditioning from the actual JPEG seen by the training loader.
        with Image.open(destination) as saved:
            colors[row] = central_color(saved.convert('RGB'), min_saturation=0.2)
        manifest.append(f'{row + 1} {relative.as_posix()}')
        if (row + 1) % 1000 == 0:
            print(f'{size}px: {row + 1}/{len(files)}', flush=True)

    color_temp = output_dir / 'colors.pt.tmp'
    manifest_temp = output_dir / 'images.txt.tmp'
    torch.save(colors, color_temp)
    manifest_temp.write_text('\n'.join(manifest) + '\n', encoding='utf-8')
    os.replace(color_temp, output_dir / 'colors.pt')
    os.replace(manifest_temp, output_dir / 'images.txt')
    print(f'Saved {len(files)} combined images to {output_dir}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, default=PROJECT_ROOT / 'data/raw/butterflies')
    parser.add_argument('--sizes', type=int, nargs='+', choices=(64, 128), default=[64, 128])
    parser.add_argument('--output-root', type=Path, default=PROJECT_ROOT / 'data')
    args = parser.parse_args()
    for size in dict.fromkeys(args.sizes):
        preprocess(args.input_dir, args.output_root / f'processed_butterflies_{size}', size)


if __name__ == '__main__':
    main()
