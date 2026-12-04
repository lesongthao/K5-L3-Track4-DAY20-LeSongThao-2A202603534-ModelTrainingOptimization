"""Nạp dữ liệu Beans, thiết lập phép biến đổi ảnh và cố định seed tái lập."""
from __future__ import annotations

import os
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CLASSES = ["angular_leaf_spot", "bean_rust", "healthy"]


def seed_everything(seed: int) -> None:
    """Cố định seed cho Python, NumPy và PyTorch để kết quả có thể tái lập."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.use_deterministic_algorithms(False)


def build_transforms(imgsz: int, aug_mode: str) -> tuple[transforms.Compose, transforms.Compose]:
    """Tạo chuỗi tiền xử lý cho train (theo chế độ augmentation) và val/test."""
    eval_tf = transforms.Compose([
        transforms.Resize((imgsz, imgsz)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    if aug_mode == "none":
        return eval_tf, eval_tf

    if aug_mode == "field":
        # Mô phỏng biến thiên ánh sáng nắng/bóng râm và góc cầm điện thoại chụp lá tại ruộng.
        train_tf = transforms.Compose([
            transforms.RandomResizedCrop(imgsz, scale=(0.75, 1.0), ratio=(0.85, 1.15)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.35, contrast=0.35, saturation=0.35, hue=0.04),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
        return train_tf, eval_tf

    if aug_mode == "color_only":
        # Chỉ tăng cường ánh sáng và màu sắc (cô lập yếu tố môi trường sáng ngoài ruộng).
        train_tf = transforms.Compose([
            transforms.Resize((imgsz, imgsz)),
            transforms.ColorJitter(brightness=0.35, contrast=0.35, saturation=0.35, hue=0.04),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
        return train_tf, eval_tf

    raise ValueError(f"Chế độ augmentation không hợp lệ: {aug_mode}")


def stratified_subset_indices(targets: list[int], fraction: float, seed: int) -> list[int]:
    """Lấy tập con phân tầng theo tỷ lệ fraction cho thí nghiệm Learning Curve."""
    if fraction >= 1.0:
        return list(range(len(targets)))
    rng = random.Random(seed)
    by_class: dict[int, list[int]] = defaultdict(list)
    for idx, label in enumerate(targets):
        by_class[label].append(idx)
    chosen: list[int] = []
    for cls_indices in by_class.values():
        shuffled = list(cls_indices)
        rng.shuffle(shuffled)
        take = max(1, int(round(len(shuffled) * fraction)))
        chosen.extend(shuffled[:take])
    chosen.sort()
    return chosen


def build_loaders(
    data_dir: Path,
    imgsz: int,
    batch_size: int,
    aug_mode: str,
    seed: int,
    train_fraction: float = 1.0,
) -> tuple[DataLoader, DataLoader, list[str], list[str]]:
    """Tạo DataLoader cho train và val cùng danh sách tên lớp và đường dẫn ảnh val."""
    train_tf, eval_tf = build_transforms(imgsz, aug_mode)
    train_ds_full = datasets.ImageFolder(data_dir / "train", transform=train_tf)
    val_ds = datasets.ImageFolder(data_dir / "val", transform=eval_tf)

    if train_ds_full.classes != CLASSES or val_ds.classes != CLASSES:
        raise ValueError(f"Thứ tự lớp không khớp chuẩn {CLASSES}: {train_ds_full.classes}")

    if train_fraction < 1.0:
        indices = stratified_subset_indices(train_ds_full.targets, train_fraction, seed=42)
        train_ds: torch.utils.data.Dataset = Subset(train_ds_full, indices)
    else:
        train_ds = train_ds_full

    gen = torch.Generator()
    gen.manual_seed(seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        generator=gen,
        drop_last=False,
    )
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    val_paths = [p for p, _ in val_ds.samples]
    return train_loader, val_loader, list(val_ds.classes), val_paths


def build_split_loader(
    data_dir: Path,
    split: str,
    imgsz: int,
    batch_size: int,
) -> tuple[DataLoader, list[str], list[str]]:
    """Tạo DataLoader đánh giá (val hoặc test) kèm đường dẫn ảnh."""
    _, eval_tf = build_transforms(imgsz, "none")
    ds = datasets.ImageFolder(data_dir / split, transform=eval_tf)
    if ds.classes != CLASSES:
        raise ValueError(f"Thứ tự lớp ở {split} không khớp chuẩn {CLASSES}: {ds.classes}")
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    paths = [p for p, _ in ds.samples]
    return loader, list(ds.classes), paths
