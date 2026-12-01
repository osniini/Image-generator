"""Prepare face images: uv run python src/preprocess/faces.py.

Center-crops to a square and resizes to 128px by default. This does not
detect or align faces. Exact duplicate crops are excluded before splitting.
"""

import argparse
import hashlib
from pathlib import Path

from common import PROJECT_ROOT, DatasetWriter, find_images, prepare_square_image


def preprocess(input_dir, output_dir, size):
    files = find_images(input_dir, recursive=True)
    writer = DatasetWriter(output_dir)
    seen_crops = set()
    for index, source in enumerate(files, start=1):
        image = prepare_square_image(source, size)
        crop_hash = hashlib.sha256(image.tobytes()).digest()
        if crop_hash not in seen_crops:
            seen_crops.add(crop_hash)
            filename = f"{len(writer) + 1:06d}.jpg"
            writer.add_image(image, filename, source=source.relative_to(input_dir))
        if index % 1000 == 0:
            print(f"Processed {index}/{len(files)} source images", flush=True)
    writer.finish()
    print(f"Saved {len(writer)} faces to {output_dir}; "
          f"excluded {len(files) - len(writer)} duplicate crops", flush=True)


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
