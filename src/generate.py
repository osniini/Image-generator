"""Generate images from a trained checkpoint.

Example: uv run python src/generate.py --data-dir data/processed_128 --color '#665c4d' --count 4
Add --save-evolution to save every DDIM step and its clean-image prediction.
"""

import argparse
import math
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from diffusion import Diffusion
from dataset import ImageColorDataset
from similarity import save_similarity_preview
from unet import UNet


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_color(value):
    digits = value.removeprefix("#")
    if len(digits) != 6:
        raise argparse.ArgumentTypeError("color must be a six-digit hex value, e.g. #665c4d")
    try:
        return tuple(int(digits[i:i + 2], 16) / 255 for i in (0, 2, 4))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("color must be a six-digit hex value, e.g. #665c4d") from exc


class DDIMEvolutionPreview:
    """Draw each step immediately so intermediate GPU tensors aren't retained."""

    def __init__(self, output, count, size, steps):
        self.output = output
        self.size = size
        self.columns = min(10, steps + 1)
        self.block_height = 24 + 2 * size + 8
        blocks = math.ceil((steps + 1) / self.columns)
        self.canvases = [Image.new("RGB", (100 + self.columns * size,
                                          blocks * self.block_height), "#202020")
                         for _ in range(count)]
        self.step = 0

    def _draw_column(self, noisy, predicted, title):
        block, column = divmod(self.step, self.columns)
        left = 100 + column * self.size
        top = block * self.block_height
        batches = [((batch.clamp(-1, 1) + 1) * 127.5).byte().cpu()
                   for batch in (noisy, predicted)]
        for index, canvas in enumerate(self.canvases):
            draw = ImageDraw.Draw(canvas)
            draw.text((left + 3, top + 5), title, fill="white")
            if column == 0:
                draw.text((5, top + 24 + self.size // 2), "Sample x_t", fill="white")
                draw.text((5, top + 24 + self.size + self.size // 2), "Predicted x0", fill="white")
            for row, batch in enumerate(batches):
                image = Image.fromarray(batch[index].permute(1, 2, 0).numpy())
                canvas.paste(image, (left, top + 24 + row * self.size))
        self.step += 1

    def __call__(self, timestep, noisy, predicted):
        self._draw_column(noisy, predicted, f"{self.step + 1}: t={timestep}")

    def save(self, samples):
        # Show the returned image after the final t=0 denoising evaluation.
        self._draw_column(samples, samples, "Final")
        paths = []
        for index, canvas in enumerate(self.canvases):
            suffix = f"_{index + 1:03d}" if len(self.canvases) > 1 else ""
            path = self.output.with_name(f"{self.output.stem}_evolution{suffix}.png")
            path.parent.mkdir(parents=True, exist_ok=True)
            canvas.save(path)
            paths.append(path)
        return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--color", type=parse_color, help="desired RGB color as #RRGGBB; omit for unconditional generation")
    parser.add_argument("--count", type=int, default=1, help="number of images (default: 1)")
    parser.add_argument("--steps", type=int, default=50, help="DDIM sampling steps (default: 50)")
    parser.add_argument("--cfg-scale", type=float, default=1.0, help="color guidance strength (default: 1.0)")
    parser.add_argument("--seed", type=int, default=42, help="random seed (default: 42)")
    parser.add_argument("--save-evolution", action="store_true",
                        help="save a PNG per image with every DDIM step and predicted clean image")
    parser.add_argument("--size", type=int, choices=(64, 128), default=128,
                        help="image size used in training (default: 128)")
    parser.add_argument("--checkpoint", type=Path, default=PROJECT_ROOT / "runs/model_ema.pt")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "runs/generated.png")
    parser.add_argument("--data-dir", type=Path, required=True,
                        help="processed training dataset to check for similar images")
    parser.add_argument("--images-file", type=Path,
                        help="reference manifest (default: data-dir/images.txt; CUB manifest for processed_128)")
    args = parser.parse_args()
    if args.count < 1 or args.steps < 2 or args.steps > 1000:
        parser.error("count must be positive and steps must be between 2 and 1000")
    if not math.isfinite(args.cfg_scale) or args.cfg_scale < 0:
        parser.error("cfg-scale must be a finite, non-negative number")
    if not args.checkpoint.is_file():
        parser.error(f"checkpoint not found: {args.checkpoint}")
    images_file = args.images_file or args.data_dir / "images.txt"
    if args.images_file is None and args.data_dir.resolve() == (PROJECT_ROOT / "data/processed_128").resolve():
        images_file = PROJECT_ROOT / "data/raw/CUB_200_2011/images.txt"
    if not images_file.is_file():
        parser.error(f"reference manifest not found: {images_file}")
    dataset = ImageColorDataset(args.data_dir, images_file, augment=False)
    if not len(dataset):
        parser.error("reference dataset contains no images")
    with Image.open(dataset.image_files[0]) as reference:
        if reference.size != (args.size, args.size):
            parser.error("reference images must match --size")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    model = UNet().to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=True))
    model.eval()
    diffusion = Diffusion(device=device, image_size=args.size)
    color = None
    if args.color is not None:
        color = torch.tensor(args.color, device=device).expand(args.count, -1)

    print(f"Generating {args.count} image(s) on {device} with DDIM "
          f"({args.steps} steps)", flush=True)
    evolution = (DDIMEvolutionPreview(args.output, args.count, args.size, args.steps)
                 if args.save_evolution else None)
    samples = diffusion.sample(
        model, args.count, rgb=color, steps=args.steps,
        cfg_scale=args.cfg_scale,
        step_callback=evolution,
    )
    pixels = ((samples.clamp(-1, 1) + 1) * 127.5).byte().cpu()
    columns = math.ceil(math.sqrt(args.count))
    rows = math.ceil(args.count / columns)
    grid = Image.new("RGB", (columns * args.size, rows * args.size))
    for index, sample in enumerate(pixels):
        grid.paste(Image.fromarray(sample.permute(1, 2, 0).numpy()),
                   ((index % columns) * args.size, (index // columns) * args.size))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    grid.save(args.output)
    print(f"Saved {args.count} image(s) to {args.output}")
    if evolution is not None:
        for path in evolution.save(samples):
            print(f"Saved DDIM evolution to {path}")
    save_similarity_preview(pixels, dataset, args.output)


if __name__ == "__main__":
    main()
