"""Huấn luyện và đánh giá tập val cho một cấu hình phân loại bệnh lá đậu (Lab N20)."""
from __future__ import annotations

import argparse
import csv
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
import yaml

from src.data_utils import build_loaders, seed_everything
from src.metrics import compute_metrics, export_error_gallery
from src.schedules import ModelEMA, build_model, schedule_factor, set_backbone_trainable, split_param_groups

LAB_ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = LAB_ROOT / "runs"


def collect_env() -> dict[str, str]:
    """Ghi nhận phiên bản Python, PyTorch, thiết bị và mã commit Git để tái lập."""
    try:
        git_rev = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=LAB_ROOT, capture_output=True, text=True, timeout=5, check=False,
        ).stdout.strip() or "no-git"
    except OSError:
        git_rev = "no-git"
    return {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "cpu_threads": str(torch.get_num_threads()),
        "platform": platform.platform(),
        "git": git_rev,
    }


@torch.no_grad()
def predict_probs(model: nn.Module, loader: torch.utils.data.DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray, float]:
    """Chạy suy luận trên DataLoader, trả về (y_true, probs, avg_loss)."""
    model.eval()
    criterion = nn.CrossEntropyLoss()
    all_probs: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    total_loss = 0.0
    total_n = 0
    for images, targets in loader:
        images = images.to(device)
        targets = targets.to(device)
        logits = model(images)
        loss = criterion(logits, targets)
        probs = torch.softmax(logits, dim=1)
        total_loss += float(loss.item()) * targets.size(0)
        total_n += targets.size(0)
        all_probs.append(probs.cpu().numpy())
        all_targets.append(targets.cpu().numpy())
    return np.concatenate(all_targets), np.concatenate(all_probs), total_loss / max(total_n, 1)


def apply_mixup(images: torch.Tensor, targets: torch.Tensor, alpha: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Trộn ngẫu nhiên cặp ảnh trong batch theo phân phối Beta(alpha, alpha)."""
    lam = float(np.random.beta(alpha, alpha))
    perm = torch.randperm(images.size(0), device=images.device)
    mixed = lam * images + (1.0 - lam) * images[perm]
    return mixed, targets, targets[perm], lam


def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    args: argparse.Namespace,
    start_step: int,
    total_steps: int,
    ema_helper: ModelEMA | None,
) -> tuple[float, float, int]:
    """Huấn luyện đúng 1 epoch, cập nhật lịch LR theo từng step và trả về (loss, lr_last, step)."""
    model.train()
    running_loss = 0.0
    total_n = 0
    step = start_step
    last_lr = args.lr0

    for images, targets in loader:
        factor = schedule_factor(
            step=step,
            total_steps=total_steps,
            schedule=args.schedule,
            warmup_ratio=args.warmup_ratio,
            wsd_decay_ratio=args.wsd_decay,
        )
        optimizer.param_groups[0]["lr"] = args.lr0 * args.backbone_lr_mult * factor
        optimizer.param_groups[1]["lr"] = args.lr0 * factor
        last_lr = optimizer.param_groups[1]["lr"]

        images, targets = images.to(device), targets.to(device)
        optimizer.zero_grad(set_to_none=True)

        if args.mixup_alpha > 0.0:
            mixed, y_a, y_b, lam = apply_mixup(images, targets, args.mixup_alpha)
            logits = model(mixed)
            loss = lam * criterion(logits, y_a) + (1.0 - lam) * criterion(logits, y_b)
        else:
            logits = model(images)
            loss = criterion(logits, targets)

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        optimizer.step()
        if ema_helper is not None:
            ema_helper.update(model)

        running_loss += float(loss.item()) * targets.size(0)
        total_n += targets.size(0)
        step += 1

    return running_loss / max(total_n, 1), last_lr, step


def save_run_artifacts(
    run_dir: Path,
    args: argparse.Namespace,
    rows: list[dict],
    log_lines: list[str],
    val_metrics: dict,
    best_epoch: int,
    lr_peak: float,
    minutes: float,
) -> None:
    """Ghi đồng bộ results.csv, training.log, args.yaml, run.json và eval_val.json."""
    fieldnames = [
        "epoch", "train_loss", "val_loss", "val_macro_f1",
        "val_accuracy", "val_disease_recall", "lr_head", "lr_backbone", "phase",
    ]
    with (run_dir / "results.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    (run_dir / "training.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    args_dict = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    with (run_dir / "args.yaml").open("w", encoding="utf-8") as fh:
        yaml.safe_dump(args_dict, fh, sort_keys=False, allow_unicode=True)

    run_meta = {
        "name": args.name,
        "args": args_dict,
        "optimizer_actual": f"AdamW(lr_head={args.lr0}, lr_backbone={args.lr0 * args.backbone_lr_mult}, weight_decay={args.weight_decay})",
        "lr_peak_actual": round(lr_peak, 6),
        "best_epoch": best_epoch,
        "best_val_macro_f1": val_metrics["macro_f1"],
        "minutes": round(minutes, 3),
        "env": collect_env(),
    }
    (run_dir / "run.json").write_text(json.dumps(run_meta, indent=2, ensure_ascii=False), encoding="utf-8")

    eval_payload = {
        "run": args.name,
        "split": "val",
        "seed": args.seed,
        "imgsz": args.imgsz,
        "best_epoch": best_epoch,
        "threshold_default": 0.50,
        **val_metrics,
    }
    (run_dir / "eval_val.json").write_text(json.dumps(eval_payload, indent=1, ensure_ascii=False), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    """Đọc tham số dòng lệnh cho một lượt huấn luyện độc lập."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--name", required=True, help="Tên run chuẩn dạng <config>_s<seed>, ví dụ base_s0")
    ap.add_argument("--data", type=Path, default=LAB_ROOT / "data" / "beans")
    ap.add_argument("--arch", default="mobilenet_v3_small", choices=["mobilenet_v3_small", "resnet18"])
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--imgsz", type=int, default=160)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr0", type=float, default=1e-3)
    ap.add_argument("--backbone-lr-mult", type=float, default=1.0)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--schedule", default="linear", choices=["linear", "cosine", "wsd", "constant"])
    ap.add_argument("--warmup-ratio", type=float, default=0.10)
    ap.add_argument("--wsd-decay", type=float, default=0.20)
    ap.add_argument("--aug", default="none", choices=["none", "field", "color_only"])
    ap.add_argument("--lpft-epochs", type=int, default=0, help="Số epoch đầu đóng băng backbone (LP-FT)")
    ap.add_argument("--label-smoothing", type=float, default=0.0)
    ap.add_argument("--mixup-alpha", type=float, default=0.0)
    ap.add_argument("--ema-decay", type=float, default=0.0, help=">0 bật Model Weight EMA, ví dụ 0.985")
    ap.add_argument("--train-fraction", type=float, default=1.0)
    ap.add_argument("--save-errors", type=Path, default=None, help="Đường dẫn PNG xuất ảnh lỗi tập val")
    ap.add_argument("--out-root", type=Path, default=RUNS_DIR)
    return ap.parse_args()


def finalize_best_val(
    run_dir: Path,
    args: argparse.Namespace,
    val_loader: torch.utils.data.DataLoader,
    val_paths: list[str],
    device: torch.device,
    best_epoch: int,
) -> dict:
    """Nạp checkpoint tốt nhất để đo đầy đủ trên tập val kèm curves và ảnh lỗi."""
    ckpt = torch.load(run_dir / "weights" / "best.pt", map_location=device, weights_only=True)
    best_model = build_model(args.arch, num_classes=3, pretrained=False).to(device)
    best_model.load_state_dict(ckpt["state_dict"])
    y_val, p_val, _ = predict_probs(best_model, val_loader, device)
    final_val = compute_metrics(y_val, p_val, threshold=0.50, include_curves=True)

    if args.save_errors is not None:
        errors = export_error_gallery(
            val_paths, y_val, p_val, args.save_errors,
            title=f"Ảnh dự đoán sai trên tập VAL — {args.name} (epoch {best_epoch})",
        )
        (run_dir / "val_errors_summary.json").write_text(
            json.dumps(errors, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    return final_val


def execute_epochs(
    model: nn.Module,
    train_loader: torch.utils.data.DataLoader,
    val_loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    ema_helper: ModelEMA | None,
    device: torch.device,
    args: argparse.Namespace,
    weights_dir: Path,
    log_lines: list[str],
) -> tuple[list[dict], int, float]:
    """Vòng lặp huấn luyện nhiều epoch, quản lý giai đoạn LP-FT và lưu checkpoint tốt nhất."""
    total_steps = args.epochs * len(train_loader)
    rows: list[dict] = []
    best_f1, best_epoch, lr_peak, step = -1.0, 1, 0.0, 0

    for epoch in range(1, args.epochs + 1):
        if args.lpft_epochs > 0 and epoch == args.lpft_epochs + 1:
            set_backbone_trainable(model, args.arch, trainable=True)
            log_lines.append(f"[epoch {epoch}] LP-FT: mở băng toàn bộ backbone (lr_mult={args.backbone_lr_mult})")

        phase = "lp" if (args.lpft_epochs > 0 and epoch <= args.lpft_epochs) else "ft"
        train_loss, last_lr, step = train_one_epoch(
            model, train_loader, optimizer, criterion, device, args, step, total_steps, ema_helper
        )
        lr_peak = max(lr_peak, last_lr)
        lr_bb = 0.0 if phase == "lp" else optimizer.param_groups[0]["lr"]

        eval_model = ema_helper.ema if ema_helper is not None else model
        y_val, p_val, val_loss = predict_probs(eval_model, val_loader, device)
        ep_metrics = compute_metrics(y_val, p_val, threshold=0.50, include_curves=False)
        rows.append({
            "epoch": epoch, "train_loss": round(train_loss, 5), "val_loss": round(val_loss, 5),
            "val_macro_f1": ep_metrics["macro_f1"], "val_accuracy": ep_metrics["accuracy"],
            "val_disease_recall": ep_metrics["disease_recall"], "lr_head": round(last_lr, 6),
            "lr_backbone": round(lr_bb, 6), "phase": phase,
        })
        msg = (
            f"epoch {epoch:02d}/{args.epochs} [{phase}] | train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | val_f1={ep_metrics['macro_f1']:.4f} | "
            f"val_acc={ep_metrics['accuracy']:.4f} | dis_rec={ep_metrics['disease_recall']:.4f} | lr={last_lr:.6f}"
        )
        log_lines.append(msg)
        print(msg, flush=True)
        if ep_metrics["macro_f1"] > best_f1:
            best_f1, best_epoch = ep_metrics["macro_f1"], epoch
            torch.save({
                "arch": args.arch, "imgsz": args.imgsz, "seed": args.seed,
                "best_epoch": best_epoch, "state_dict": eval_model.state_dict(),
            }, weights_dir / "best.pt")

    return rows, best_epoch, lr_peak


def run_training(args: argparse.Namespace) -> dict:
    """Thực thi trọn vẹn quy trình huấn luyện, chọn best checkpoint trên val và ghi hồ sơ."""
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = args.out_root / args.name
    weights_dir = run_dir / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, _, val_paths = build_loaders(
        args.data, args.imgsz, args.batch, args.aug, args.seed, args.train_fraction
    )
    model = build_model(args.arch, num_classes=3, pretrained=True).to(device)
    if args.lpft_epochs > 0:
        set_backbone_trainable(model, args.arch, trainable=False)

    param_groups = split_param_groups(model, args.arch, args.lr0, args.backbone_lr_mult, args.weight_decay)
    optimizer = torch.optim.AdamW(param_groups)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    ema_helper = ModelEMA(model, decay=args.ema_decay) if args.ema_decay > 0.0 else None

    log_lines = [
        f"run: {args.name} | arch: {args.arch} | imgsz: {args.imgsz} | batch: {args.batch} | seed: {args.seed}",
        f"optimizer: AdamW(lr_head={args.lr0}, lr_backbone={args.lr0 * args.backbone_lr_mult}, weight_decay={args.weight_decay})",
        f"schedule: {args.schedule} (warmup={args.warmup_ratio}, wsd_decay={args.wsd_decay}) | aug: {args.aug} | lpft: {args.lpft_epochs} | ls: {args.label_smoothing} | mixup: {args.mixup_alpha} | ema: {args.ema_decay}",
    ]
    print(log_lines[0])
    print(log_lines[1])

    t0 = time.perf_counter()
    rows, best_epoch, lr_peak = execute_epochs(
        model, train_loader, val_loader, optimizer, criterion, ema_helper, device, args, weights_dir, log_lines
    )
    minutes = (time.perf_counter() - t0) / 60.0
    final_val = finalize_best_val(run_dir, args, val_loader, val_paths, device, best_epoch)

    log_lines.append(
        f"DONE {args.name} in {minutes:.2f} min | best_epoch={best_epoch} | "
        f"val_macro_f1={final_val['macro_f1']:.4f} | val_acc={final_val['accuracy']:.4f} | "
        f"val_dis_rec={final_val['disease_recall']:.4f}"
    )
    print(log_lines[-1])
    save_run_artifacts(run_dir, args, rows, log_lines, final_val, best_epoch, lr_peak, minutes)
    return final_val


def main() -> None:
    """Điểm vào CLI."""
    run_training(parse_args())


if __name__ == "__main__":
    main()
