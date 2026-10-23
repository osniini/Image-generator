from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]

class BirdDataset(Dataset):
    def __init__(
        self,
        data_dir="data/processed_128",
        augment=True,
        images_file=PROJECT_ROOT / "data/raw/CUB_200_2011/images.txt",
    ):
        self.image_dir = Path(data_dir)
        self.augment = augment

        self.colors = torch.load(
            self.image_dir / "colors.pt", map_location="cpu", weights_only=True
        )
        if self.colors.ndim != 2 or self.colors.shape[1] != 3:
            raise ValueError("colors.pt:n needs to be [N, 3]")

        self.image_files = [None] * len(self.colors)
        for line in Path(images_file).read_text(encoding="utf-8").splitlines():
            image_id_text, relative_path = line.split(maxsplit=1)
            image_id = int(image_id_text)
            relative_path = Path(relative_path)
            if relative_path.is_absolute() or ".." in relative_path.parts:
                raise ValueError(f"Path error: {relative_path}")
            if not 1 <= image_id <= len(self.colors) or self.image_files[image_id - 1] is not None:
                raise ValueError(f"ID error: {image_id}")
            self.image_files[image_id - 1] = self.image_dir / relative_path

        if any(path is None for path in self.image_files):
            raise ValueError("images.txt doesn't match colors.pt")

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        with Image.open(self.image_files[idx]) as source:
            image = source.convert("RGB")
            if self.augment and torch.rand(()) < 0.5:
                image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            pixels = np.array(image, dtype=np.float32)

        # [H, W, 3] -> [3, H, W], pixels [0, 255] -> [-1, 1].
        image = torch.from_numpy(pixels).permute(2, 0, 1) / 127.5 - 1.0
        rgb = self.colors[idx].float()
        return image, rgb
