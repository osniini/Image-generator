"""
Train the color-conditioned diffusion model.
Run with: uv run python src/train.py --data-dir <processed-dataset>
Small-set check: uv run python src/train.py --data-dir <processed-dataset> --val-fraction 0 --max-images 8 --epochs 1000 --sample-every 100 --output-dir runs/overfit8
Flower experiment: uv run python src/train.py --data-dir data/processed_flowers_64 --epochs 2000 --sample-every 100 --output-dir runs/flowers64
View learning curves and samples: uv run tensorboard --logdir runs
"""

import argparse
import time
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter

from dataset import ImageColorDataset
from diffusion import Diffusion
from unet import UNet


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BATCH_SIZE = 24
DEFAULT_EPOCHS = 50
DEFAULT_LR = 0.0001
DEFAULT_SAMPLE_EVERY = 5
DEFAULT_LOG_EVERY = 50
EMA_BETA = 0.995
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


def save_samples(diffusion, model, noise, colors, path, cfg_scale=2.5):
    was_training = model.training
    model.eval()
    try:
        samples = diffusion.sample(
            model, len(colors), rgb=colors, steps=50,
            initial_noise=noise, cfg_scale=cfg_scale,
        )
    finally:
        model.train(was_training)

    images = ((samples.clamp(-1, 1) + 1) * 127.5).byte().cpu()
    rows = [torch.cat(list(images[i:i + 4]), dim=2) for i in range(0, len(images), 4)]
    grid = torch.cat(rows, dim=1).permute(1, 2, 0).numpy()
    Image.fromarray(grid).save(path)
    return grid


@torch.no_grad()
def update_ema(ema_model, model):
    for ema_param, param in zip(ema_model.parameters(), model.parameters(), strict=True):
        ema_param.lerp_(param, 1.0 - EMA_BETA)
    for ema_buffer, buffer in zip(ema_model.buffers(), model.buffers(), strict=True):
        ema_buffer.copy_(buffer)


@torch.no_grad()
def evaluate(diffusion, model, dataloader, device, use_bf16, seed):
    """Use repeatable noise/timesteps without changing training's random state."""
    was_training = model.training
    model.eval()
    devices = []
    if device.type == "cuda":
        devices = [device.index if device.index is not None else torch.cuda.current_device()]
    try:
        with torch.random.fork_rng(devices=devices):
            torch.random.default_generator.manual_seed(seed)
            if device.type == "cuda":
                with torch.cuda.device(device):
                    torch.cuda.manual_seed(seed)
            loss_sum, images_seen = 0.0, 0
            for images, rgb in dataloader:
                images = images.to(device, non_blocking=True)
                rgb = rgb.to(device, non_blocking=True)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                    enabled=use_bf16):
                    loss = diffusion.train_loss(model, images, rgb)
                loss_sum += loss.item() * images.size(0)
                images_seen += images.size(0)
            return loss_sum / images_seen
    finally:
        model.train(was_training)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--sample-every", type=int, default=DEFAULT_SAMPLE_EVERY)
    parser.add_argument("--log-every", type=int, default=DEFAULT_LOG_EVERY)
    parser.add_argument("--max-images", type=int, help="train on this many fixed, randomly selected images")
    parser.add_argument("--subset-seed", type=int, default=42)
    parser.add_argument("--val-fraction", type=float, default=0.1,
                        help="fraction held out for validation; 0 disables validation")
    parser.add_argument("--split-seed", type=int, default=42,
                        help="seed for the fixed train/validation split")
    parser.add_argument("--init-checkpoint", type=Path,
                        help="initialize model weights from a previous model.pt checkpoint")
    parser.add_argument("--data-dir", type=Path, required=True,
                        help="processed dataset directory containing colors.pt and images.txt")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "runs")
    args = parser.parse_args()
    if args.epochs < 1 or args.sample_every < 1 or args.log_every < 1 or args.lr <= 0:
        parser.error("epochs, sample-every, and log-every must be positive; lr must be greater than zero")
    if args.max_images is not None and args.max_images < 1:
        parser.error("--max-images must be positive")
    if not 0 <= args.val_fraction < 1:
        parser.error("--val-fraction must be in [0, 1)")
    if args.init_checkpoint is not None and not args.init_checkpoint.is_file():
        parser.error(f"checkpoint not found: {args.init_checkpoint}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    images_file = args.data_dir / "images.txt"
    if not images_file.is_file():
        parser.error(f"image manifest not found: {images_file}")
    source_dataset = ImageColorDataset(
        data_dir=args.data_dir,
        images_file=images_file,
        augment=args.max_images is None,
    )
    if not source_dataset.image_files:
        parser.error("dataset contains no images")
    with Image.open(source_dataset.image_files[0]) as first_image:
        if first_image.width != first_image.height or first_image.width not in (64, 128):
            parser.error("processed images must be square and 64 or 128 pixels wide")
        image_size = first_image.width
    train_indices = list(range(len(source_dataset)))
    val_indices = []
    if args.val_fraction:
        if len(source_dataset) < 2:
            parser.error("validation requires at least two images; use --val-fraction 0")
        permutation = torch.randperm(
            len(source_dataset), generator=torch.Generator().manual_seed(args.split_seed)
        ).tolist()
        val_count = min(len(source_dataset) - 1,
                        max(1, round(len(source_dataset) * args.val_fraction)))
        val_indices, train_indices = permutation[:val_count], permutation[val_count:]
    dataset = Subset(source_dataset, train_indices)
    val_loader = None
    if val_indices:
        val_source = ImageColorDataset(args.data_dir, images_file, augment=False)
        val_loader = DataLoader(Subset(val_source, val_indices), batch_size=BATCH_SIZE,
                                shuffle=False, num_workers=0, pin_memory=device.type == "cuda")
    sample_indices = None
    indices = None
    if args.max_images is not None:
        if args.max_images > len(train_indices):
            parser.error(f"--max-images exceeds the training set size ({len(train_indices)})")
        generator = torch.Generator().manual_seed(args.subset_seed)
        selected = torch.randperm(len(train_indices), generator=generator)[:args.max_images].tolist()
        indices = [train_indices[index] for index in selected]
        train_indices = indices
        dataset = Subset(source_dataset, indices)
        sample_indices = (indices * ((len(SAMPLE_COLORS) + len(indices) - 1) // len(indices)))[:len(SAMPLE_COLORS)]
    else:
        generator = torch.Generator().manual_seed(args.subset_seed)
        selected = torch.randperm(len(train_indices), generator=generator)[:len(SAMPLE_COLORS)].tolist()
        sample_indices = [train_indices[index] for index in selected]
        sample_indices = (sample_indices * ((len(SAMPLE_COLORS) + len(sample_indices) - 1)
                                                  // len(sample_indices)))[:len(SAMPLE_COLORS)]
    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
    )
    model = UNet().to(device)
    if args.init_checkpoint is not None:
        model.load_state_dict(torch.load(args.init_checkpoint, map_location=device,
                                         weights_only=True))
    ema_model = deepcopy(model).eval().requires_grad_(False)
    diffusion = Diffusion(device=device, image_size=image_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0001)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    print(f"device {device} | images {len(dataset)} | size {image_size} "
          f"| validation images {len(val_indices)} "
          f"| batch size {dataloader.batch_size} "
          f"| steps/epoch {len(dataloader)} | bf16 autocast {use_bf16}", flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    sample_dir = args.output_dir / "samples"
    sample_dir.mkdir(exist_ok=True)
    if indices is not None:
        (args.output_dir / "subset_images.txt").write_text(
            "\n".join(str(source_dataset.image_files[index].relative_to(source_dataset.image_dir))
                      for index in indices) + "\n", encoding="utf-8"
        )
    noise = torch.randn(
        len(SAMPLE_COLORS), 3, image_size, image_size,
        generator=torch.Generator().manual_seed(42),
    ).to(device)
    colors = (source_dataset.colors[sample_indices] if sample_indices is not None
              else SAMPLE_COLORS).to(device)

    # Keep repeated invocations separate even when reusing an output directory.
    log_dir = args.output_dir / "tensorboard" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    print(f"TensorBoard logs: {log_dir}", flush=True)
    with SummaryWriter(log_dir=str(log_dir)) as writer:
        for name, split_indices in (("train", train_indices), ("val", val_indices)):
            (log_dir / f"{name}_images.txt").write_text(
                "".join(f"{index + 1} {source_dataset.image_files[index].relative_to(args.data_dir).as_posix()}\n"
                        for index in split_indices), encoding="utf-8",
            )
        writer.add_text("run/arguments", "\n".join(
            f"{key}: {value}" for key, value in vars(args).items()
        ), 0)
        global_step = 0
        for epoch in range(1, args.epochs + 1):
            model.train()
            print(f"epoch {epoch}/{args.epochs} started", flush=True)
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
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                    enabled=use_bf16):
                    loss = diffusion.train_loss(model, images, rgb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                update_ema(ema_model, model)

                global_step += 1
                batch_size = images.size(0)
                batch_loss_sum = loss.item() * batch_size
                epoch_loss_sum += batch_loss_sum
                images_seen += batch_size
                window_loss_sum += batch_loss_sum
                window_images_seen += batch_size
                if step == 1 or step % args.log_every == 0:
                    print(f"epoch {epoch}/{args.epochs} step {step}/{len(dataloader)} "
                          f"window loss {window_loss_sum / window_images_seen:.5f}", flush=True)
                    writer.add_scalar("loss/train_window", window_loss_sum / window_images_seen,
                                      global_step)
                    window_loss_sum = 0.0
                    window_images_seen = 0

            if window_images_seen:
                print(f"epoch {epoch}/{args.epochs} step {len(dataloader)}/{len(dataloader)} "
                      f"window loss {window_loss_sum / window_images_seen:.5f}", flush=True)

                writer.add_scalar("loss/train_window", window_loss_sum / window_images_seen,
                                  global_step)

            elapsed = time.perf_counter() - started
            memory = (torch.cuda.max_memory_allocated(device) / 2**30
                      if device.type == "cuda" else 0.0)
            print(f"epoch {epoch}/{args.epochs} epoch loss {epoch_loss_sum / images_seen:.5f} "
                  f"lr {optimizer.param_groups[0]['lr']:.2g} "
                  f"time {elapsed:.1f}s images/s {images_seen / elapsed:.1f} "
                  f"peak GPU {memory:.2f} GB", flush=True)

            epoch_losses = {"train": epoch_loss_sum / images_seen}
            if val_loader is not None:
                val_loss = evaluate(diffusion, model, val_loader, device, use_bf16,
                                    args.split_seed)
                epoch_losses["validation"] = val_loss
                print(f"epoch {epoch}/{args.epochs} validation loss {val_loss:.5f}", flush=True)
            writer.add_scalars("loss/epoch", epoch_losses, epoch)
            writer.add_scalar("train/learning_rate", optimizer.param_groups[0]["lr"], epoch)
            writer.add_scalar("performance/epoch_seconds", elapsed, epoch)
            writer.add_scalar("performance/images_per_second", images_seen / elapsed, epoch)
            if device.type == "cuda":
                writer.add_scalar("performance/peak_gpu_gb", memory, epoch)

            if epoch % args.sample_every == 0 or epoch == args.epochs:
                grid = save_samples(diffusion, ema_model, noise, colors,
                                    sample_dir / f"epoch_{epoch:03d}.png",
                                    cfg_scale=1.0 if sample_indices is not None else 2.5)
                writer.add_image("samples/ema", grid, epoch, dataformats="HWC")
                torch.save(model.state_dict(), args.output_dir / "model.pt")
                torch.save(ema_model.state_dict(), args.output_dir / "model_ema.pt")
            writer.flush()

if __name__ == "__main__":
    main()
