"""Prepare the combined butterfly images for color-conditioned training.

Run: uv run python src/preprocess/butterflies.py
Reads the single image folder at data/raw/butterflies.
Creates both 64px and 128px datasets by default.
"""

import argparse
from pathlib import Path

from common import PROJECT_ROOT, DatasetWriter, find_images, prepare_square_image


def preprocess(input_dir, output_dir, size):
    files = find_images(input_dir)
    writer = DatasetWriter(output_dir)
    for index, source in enumerate(files, start=1):
        image = prepare_square_image(source, size)
        writer.add_image(image, source.name)
        if index % 1000 == 0:
            print(f"{size}px: {index}/{len(files)}", flush=True)
    writer.finish()
    print(f"Saved {len(writer)} combined images to {output_dir}", flush=True)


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
