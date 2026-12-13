"""TrashNet 3-class dataset loading, stratified splitting, and preprocessing.
Owner: 万学鸣 (Data Engineering & Preprocessing Pipeline)
"""
from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

CLASS_NAMES: List[str] = ["metal", "paper", "plastic"]
CLASS_TO_IDX: Dict[str, int] = {name: i for i, name in enumerate(CLASS_NAMES)}
IMAGE_SIZE: int = 96
NORM_MEAN = (0.5, 0.5, 0.5)
NORM_STD = (0.5, 0.5, 0.5)
VALID_EXTS = {".jpg", ".jpeg", ".png"}


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_transforms(image_size: int = IMAGE_SIZE, augment: bool = False) -> transforms.Compose:
    ops = [transforms.Resize((image_size, image_size))]
    if augment:
        ops.extend([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
        ])
    ops.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=NORM_MEAN, std=NORM_STD),
    ])
    return transforms.Compose(ops)


class TrashDataset(Dataset):
    def __init__(self, samples: List[Tuple[str, int]], transform: transforms.Compose | None = None):
        self.samples = samples
        self.transform = transform
        # Cache decoded RGB images in RAM (~15MB total for 1486 resized images) for fast multi-epoch GPU training
        self._images: List[Image.Image] = []
        for path, _ in samples:
            with Image.open(path) as img:
                self._images.append(img.convert("RGB"))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        img = self._images[idx]
        if self.transform is not None:
            img = self.transform(img)
        return img, label, path


def scan_samples(data_dir: str | Path) -> List[Tuple[str, int]]:
    root = Path(data_dir)
    samples: List[Tuple[str, int]] = []
    for cls_name in CLASS_NAMES:
        cls_dir = root / cls_name
        if not cls_dir.is_dir():
            raise FileNotFoundError(f"Missing class directory: {cls_dir}")
        files = sorted(
            p for p in cls_dir.iterdir()
            if p.is_file() and p.suffix.lower() in VALID_EXTS
        )
        for p in files:
            samples.append((str(p), CLASS_TO_IDX[cls_name]))
    return samples


def stratified_split(
    data_dir: str | Path,
    seed: int = 42,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> Dict[str, List[Tuple[str, int]]]:
    samples = scan_samples(data_dir)
    labels = [y for _, y in samples]
    test_val_ratio = 1.0 - train_ratio
    train_s, temp_s, _, temp_y = train_test_split(
        samples, labels, test_size=test_val_ratio, random_state=seed, stratify=labels
    )
    rel_test = 1.0 - (val_ratio / test_val_ratio)
    val_s, test_s = train_test_split(
        temp_s, test_size=rel_test, random_state=seed, stratify=temp_y
    )
    return {"train": train_s, "val": val_s, "test": test_s}


def count_split_stats(splits: Dict[str, List[Tuple[str, int]]]) -> Dict[str, Dict[str, int]]:
    stats: Dict[str, Dict[str, int]] = {}
    for cls_name, idx in CLASS_TO_IDX.items():
        tr = sum(1 for _, y in splits["train"] if y == idx)
        va = sum(1 for _, y in splits["val"] if y == idx)
        te = sum(1 for _, y in splits["test"] if y == idx)
        stats[cls_name] = {"total": tr + va + te, "train": tr, "val": va, "test": te}
    stats["total"] = {
        "total": sum(v["total"] for v in stats.values()),
        "train": len(splits["train"]),
        "val": len(splits["val"]),
        "test": len(splits["test"]),
    }
    return stats


def create_dataloaders(
    data_dir: str | Path,
    batch_size: int = 32,
    seed: int = 42,
    augment: bool = False,
    image_size: int = IMAGE_SIZE,
):
    splits = stratified_split(data_dir, seed=seed)
    g = torch.Generator().manual_seed(seed)
    train_ds = TrashDataset(splits["train"], transform=get_transforms(image_size, augment=augment))
    val_ds = TrashDataset(splits["val"], transform=get_transforms(image_size, augment=False))
    test_ds = TrashDataset(splits["test"], transform=get_transforms(image_size, augment=False))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=g, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    return train_loader, val_loader, test_loader, count_split_stats(splits)
