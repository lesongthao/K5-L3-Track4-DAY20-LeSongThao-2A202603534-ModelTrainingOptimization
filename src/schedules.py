"""Kiến trúc mô hình nhẹ, các lịch học tốc độ học (Linear, Cosine, WSD, Constant) và Weight EMA."""
from __future__ import annotations

import copy
import math

import torch
from torch import nn
from torchvision import models


def build_model(arch: str, num_classes: int = 3, pretrained: bool = True) -> nn.Module:
    """Khởi tạo mô hình phân loại nhỏ (MobileNetV3-Small hoặc ResNet18) từ torchvision."""
    if arch == "mobilenet_v3_small":
        weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.mobilenet_v3_small(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        return model
    if arch == "resnet18":
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    raise ValueError(f"Kiến trúc không được hỗ trợ: {arch}")


def set_backbone_trainable(model: nn.Module, arch: str, trainable: bool) -> None:
    """Đóng băng hoặc mở băng toàn bộ phần trích xuất đặc trưng (cho kỹ thuật LP-FT)."""
    head_prefix = "classifier" if arch == "mobilenet_v3_small" else "fc"
    for name, param in model.named_parameters():
        if not name.startswith(head_prefix):
            param.requires_grad = trainable


def split_param_groups(
    model: nn.Module,
    arch: str,
    lr_head: float,
    backbone_lr_mult: float,
    weight_decay: float,
) -> list[dict]:
    """Tách nhóm tham số backbone và head để đặt tốc độ học khác nhau khi fine-tune."""
    head_prefix = "classifier" if arch == "mobilenet_v3_small" else "fc"
    backbone_params: list[nn.Parameter] = []
    head_params: list[nn.Parameter] = []
    for name, param in model.named_parameters():
        if name.startswith(head_prefix):
            head_params.append(param)
        else:
            backbone_params.append(param)
    return [
        {"params": backbone_params, "lr": lr_head * backbone_lr_mult, "weight_decay": weight_decay},
        {"params": head_params, "lr": lr_head, "weight_decay": weight_decay},
    ]


def schedule_factor(
    step: int,
    total_steps: int,
    schedule: str,
    warmup_ratio: float = 0.10,
    wsd_decay_ratio: float = 0.20,
    min_factor: float = 0.01,
) -> float:
    """Tính hệ số nhân LR tại mỗi bước (step) cho lịch Linear, Cosine, WSD và Constant."""
    if total_steps <= 1:
        return 1.0
    progress = min(max(step / float(total_steps - 1), 0.0), 1.0)
    warmup = min(max(warmup_ratio, 0.0), 0.4)

    # Giai đoạn khởi động (Warmup) tăng tuyến tính từ 0.1 lên 1.0 để tránh sốc gradient đầu.
    if warmup > 0.0 and progress < warmup:
        return 0.1 + 0.9 * (progress / warmup)

    after = (progress - warmup) / max(1.0 - warmup, 1e-8)

    if schedule == "constant":
        return 1.0
    if schedule == "linear":
        return max(min_factor, 1.0 - (1.0 - min_factor) * after)
    if schedule == "cosine":
        cos_val = 0.5 * (1.0 + math.cos(math.pi * after))
        return min_factor + (1.0 - min_factor) * cos_val
    if schedule == "wsd":
        # Warmup-Stable-Decay: giữ phẳng đỉnh LR rồi hạ nhanh theo cosine ở 20% cuối.
        decay_start = max(0.0, 1.0 - wsd_decay_ratio)
        if progress < decay_start:
            return 1.0
        tail = (progress - decay_start) / max(wsd_decay_ratio, 1e-8)
        cos_tail = 0.5 * (1.0 + math.cos(math.pi * min(tail, 1.0)))
        return min_factor + (1.0 - min_factor) * cos_tail

    raise ValueError(f"Lịch LR không hợp lệ: {schedule}")


class ModelEMA:
    """Trung bình trượt lũy thừa của trọng số mô hình (Weight EMA — Polyak-Ruppert)."""

    def __init__(self, model: nn.Module, decay: float = 0.99) -> None:
        self.decay = decay
        self.ema = copy.deepcopy(model).eval()
        for param in self.ema.parameters():
            param.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        """Cập nhật trọng số trung bình trượt và thống kê BatchNorm sau mỗi bước tối ưu."""
        d = self.decay
        msd = model.state_dict()
        for key, val in self.ema.state_dict().items():
            src = msd[key].detach()
            if val.dtype.is_floating_point:
                val.mul_(d).add_(src, alpha=1.0 - d)
            else:
                val.copy_(src)
