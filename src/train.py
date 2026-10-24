"""
Train the color-conditioned diffusion model.
Run with: uv run python src/train.py
"""

import argparse
import time
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader

from dataset import BirdDataset
from diffusion import Diffusion
from unet import UNet


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EPOCHS = 50
DEFAULT_LR = 0.0002
DEFAULT_SAMPLE_EVERY = 5
SAMPLE_COLORS = torch.tensor([
    [0.90, 0.15, 0.15],
    [0.15, 0.35, 0.85],
    [0.95, 0.85, 0.15],
    [0.20, 0.70, 0.25],
    [0.95, 0.95, 0.95],
    [0.15, 0.15, 0.15],
    [0.60, 0.40, 0.20],
    [0.00, 0.00, 0.00],
])


def save_samples(diffusion, model, noise, colors, path):
    model.eval()
    try:
        samples = diffusion.sample(
            model, len(colors), rgb=colors, method="ddim", steps=50,
            initial_noise=noise,
        )
    finally:
        model.train()

    images = ((samples.clamp(-1, 1) + 1) * 127.5).byte().cpu()
    rows = [torch.cat(list(images[i:i + 4]), dim=2) for i in range(0, len(images), 4)]
    grid = torch.cat(rows, dim=1).permute(1, 2, 0).numpy()
    Image.fromarray(grid).save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--sample-every", type=int, default=DEFAULT_SAMPLE_EVERY)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "runs")
    args = parser.parse_args()
    if args.epochs < 1 or args.sample_every < 1 or args.lr <= 0:
        parser.error("epochs and sample-every must be positive; lr must be greater than zero")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = BirdDataset(data_dir=PROJECT_ROOT / "data/processed_128")
    dataloader = DataLoader(
        dataset,
        batch_size=32,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
    )
    model = UNet().to(device)
    diffusion = Diffusion(device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    sample_dir = args.output_dir / "samples"
    sample_dir.mkdir(exist_ok=True)
    noise = torch.randn(
        len(SAMPLE_COLORS), 3, 128, 128,
        generator=torch.Generator().manual_seed(42),
    ).to(device)
    colors = SAMPLE_COLORS.to(device)

    for epoch in range(1, args.epochs + 1):
        model.train()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter()
        epoch_loss_sum = 0.0
        images_seen = 0
        window_loss_sum = 0.0
        window_images_seen = 0

        for step, (images, rgb) in enumerate(dataloader, start=1):
            images = images.to(device, non_blocking=True)
            rgb = rgb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = diffusion.train_loss(model, images, rgb)
            loss.backward()
            optimizer.step()

            batch_size = images.size(0)
            batch_loss_sum = loss.item() * batch_size
            epoch_loss_sum += batch_loss_sum
            images_seen += batch_size
            window_loss_sum += batch_loss_sum
            window_images_seen += batch_size
            if step % 50 == 0:
                print(f"epoch {epoch}/{args.epochs} step {step}/{len(dataloader)} "
                      f"window loss {window_loss_sum / window_images_seen:.5f}", flush=True)
                window_loss_sum = 0.0
                window_images_seen = 0

        if window_images_seen:
            print(f"epoch {epoch}/{args.epochs} step {len(dataloader)}/{len(dataloader)} "
                  f"window loss {window_loss_sum / window_images_seen:.5f}", flush=True)

        elapsed = time.perf_counter() - started
        memory = (torch.cuda.max_memory_allocated(device) / 2**30
                  if device.type == "cuda" else 0.0)
        print(f"epoch {epoch}/{args.epochs} epoch loss {epoch_loss_sum / images_seen:.5f} "
              f"lr {optimizer.param_groups[0]['lr']:.2g} "
              f"time {elapsed:.1f}s images/s {images_seen / elapsed:.1f} "
              f"peak GPU {memory:.2f} GB", flush=True)

        if epoch % args.sample_every == 0 or epoch == args.epochs:
            save_samples(diffusion, model, noise, colors,
                         sample_dir / f"epoch_{epoch:03d}.png")

    torch.save(model.state_dict(), args.output_dir / "model.pt")


if __name__ == "__main__":
    main()
