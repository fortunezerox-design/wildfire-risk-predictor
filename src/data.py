"""Reads the photos and gives them to PyTorch in batches."""
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent   # the project folder
CLASSES = ["fire", "smoke", "normal"]           # label 0, 1, 2


class FirePhotos(Dataset):
    """One split of the photos: "train", "val" or "test"."""

    def __init__(self, split, augment=False):
        self.augment = augment
        self.paths = []
        self.labels = []
        for label, name in enumerate(CLASSES):
            for path in sorted((ROOT / "data" / split / name).glob("*.jpg")):
                self.paths.append(path)
                self.labels.append(label)
        if not self.paths:
            raise SystemExit(f"No photos in data/{split}. Copy the data folder into the project.")

    def __len__(self):
        """How many photos there are."""
        return len(self.paths)

    def __getitem__(self, index):
        """One photo as a tensor of shape (3, 64, 64), and its label."""
        pixels = np.array(Image.open(self.paths[index]).convert("RGB"))
        image = torch.from_numpy(pixels).float() / 255   # 0..255 becomes 0..1
        image = image.permute(2, 0, 1)                   # (64, 64, 3) becomes (3, 64, 64)
        if self.augment:
            if torch.rand(1).item() < 0.5:
                image = torch.flip(image, dims=[2])      # mirror left-right
            brightness = 0.7 + 0.6 * torch.rand(1).item()
            image = (image * brightness).clamp(0, 1)     # a bit darker or brighter
        return image, self.labels[index]


def make_loader(split, batch_size=64, augment=False):
    """Only the training photos are shuffled."""
    return DataLoader(FirePhotos(split, augment), batch_size=batch_size, shuffle=(split == "train"))


if __name__ == "__main__":
    # Run this file to see the size of each split and the shape of one batch.
    for split in ("train", "val", "test"):
        labels = FirePhotos(split).labels
        counts = {name: labels.count(number) for number, name in enumerate(CLASSES)}
        print(split, len(labels), counts)
    images, labels = next(iter(make_loader("train")))
    print("one batch:", tuple(images.shape), "labels:", tuple(labels.shape))
