"""Các thí nghiệm Bonus (+10đ): LR Sweep ngân sách, Learning Curve và Export ONNX FP32/INT8."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_dynamic, quantize_static
from PIL import Image
import torch

from src.data_utils import build_split_loader, build_transforms
from src.metrics import compute_metrics
from src.schedules import build_model
from src.train_cls import predict_probs, run_training

LAB_ROOT = Path(__file__).resolve().parents[1]
FIGURES_DIR = LAB_ROOT / "figures"


class ValCalibrationReader(CalibrationDataReader):
    """Bộ cấp mẫu hiệu chuẩn (Calibration Reader) trên tập train cho lượng tử hóa tĩnh INT8."""

    def __init__(self, input_name: str, samples: list[np.ndarray]) -> None:
        self.input_name = input_name
        self._iter = iter([{self.input_name: arr} for arr in samples])

    def get_next(self) -> dict[str, np.ndarray] | None:
        return next(self._iter, None)


def run_lr_sweep(data_dir: Path, arch: str, imgsz: int, aug: str, out_dir: Path) -> list[dict]:
    """Sàng lọc 5 mức LR trong ngân sách 8 epoch trên seed=0 để tìm vùng LR tối ưu."""
    lrs = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
    results: list[dict] = []
    sweep_root = LAB_ROOT / "runs" / "_sweep"
    for lr_val in lrs:
        tag = f"lr_{str(lr_val).replace('.', 'p').replace('-', 'm')}_s0"
        args = SimpleNamespace(
            name=tag, data=data_dir, arch=arch, epochs=8, imgsz=imgsz, batch=32,
            seed=0, lr0=lr_val, backbone_lr_mult=1.0, weight_decay=1e-4,
            schedule="linear", warmup_ratio=0.10, wsd_decay=0.20, aug=aug,
            lpft_epochs=0, label_smoothing=0.0, mixup_alpha=0.0, ema_decay=0.0,
            train_fraction=1.0, save_errors=None, out_root=sweep_root,
        )
        t0 = time.perf_counter()
        metrics = run_training(args)
        mins = (time.perf_counter() - t0) / 60.0
        results.append({
            "lr0": lr_val,
            "val_macro_f1": metrics["macro_f1"],
            "val_accuracy": metrics["accuracy"],
            "val_disease_recall": metrics["disease_recall"],
            "minutes": round(mins, 3),
        })

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "lr_sweep.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=150)
    xs = [r["lr0"] for r in results]
    ys = [r["val_macro_f1"] for r in results]
    ax.plot(xs, ys, marker="o", lw=2.2, color="#2b6cb0")
    ax.set_xscale("log")
    for x_val, y_val in zip(xs, ys):
        ax.annotate(f"{y_val:.3f}", (x_val, y_val), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5)
    ax.set_xlabel("Learning Rate khởi điểm lr0 (log scale)")
    ax.set_ylabel("Val Macro-F1 (8 epochs, seed=0)")
    ax.set_title("Sàng lọc LR theo ngân sách (5 mức × 8 epochs trên VAL)", fontsize=10.5, fontweight="bold")
    ax.grid(alpha=0.25)
    ax.set_ylim(max(0.0, min(ys) - 0.08), min(1.03, max(ys) + 0.07))
    fig.tight_layout()
    fig.savefig(out_dir / "lr_sweep.png")
    plt.close(fig)
    print("Saved:", out_dir / "lr_sweep.png")
    return results


def plot_learning_curve(results: list[dict], out_path: Path) -> None:
    """Vẽ biểu đồ Learning Curve đối chiếu Macro-F1 và Disease Recall theo cỡ tập train."""
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=150)
    xs = [r["n_train"] for r in results]
    ys_f1 = [r["val_macro_f1"] for r in results]
    ys_rec = [r["val_disease_recall"] for r in results]
    ax.plot(xs, ys_f1, marker="o", lw=2.2, color="#2b6cb0", label="Val Macro-F1")
    ax.plot(xs, ys_rec, marker="s", lw=1.8, ls="--", color="#2f855a", label="Val Disease Recall (@0.50)")
    for x_v, y_v in zip(xs, ys_f1):
        ax.annotate(f"{y_v:.3f}", (x_v, y_v), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5)
    ax.set_xlabel("Số ảnh huấn luyện (Train images)")
    ax.set_ylabel("Chỉ số trên tập VAL cố định")
    ax.set_title("Learning Curve — Độ nhạy theo cỡ tập dữ liệu huấn luyện", fontsize=10.5, fontweight="bold")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5)
    ax.set_ylim(max(0.0, min(ys_f1 + ys_rec) - 0.08), 1.03)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print("Saved:", out_path)


def run_learning_curve(cfg: argparse.Namespace) -> list[dict]:
    """Đo đường cong học (Learning Curve) tại 25%, 50%, 75%, 100% tập train trên cùng val."""
    lc_root = LAB_ROOT / "runs" / "_lc"
    train_total = sum(1 for _ in (cfg.data / "train").rglob("*.jpg"))
    results: list[dict] = []

    for frac in (0.25, 0.50, 0.75, 1.00):
        pct = int(round(frac * 100))
        args = SimpleNamespace(
            name=f"lc_{pct}pct_s0", data=cfg.data, arch=cfg.arch, epochs=cfg.epochs, imgsz=cfg.imgsz,
            batch=32, seed=0, lr0=cfg.lr0, backbone_lr_mult=cfg.backbone_lr_mult, weight_decay=1e-4,
            schedule=cfg.schedule, warmup_ratio=0.10, wsd_decay=0.20, aug=cfg.aug,
            lpft_epochs=cfg.lpft_epochs, label_smoothing=cfg.label_smoothing, mixup_alpha=cfg.mixup_alpha,
            ema_decay=cfg.ema_decay, train_fraction=frac, save_errors=None, out_root=lc_root,
        )
        t0 = time.perf_counter()
        metrics = run_training(args)
        results.append({
            "fraction": frac,
            "n_train": int(round(train_total * frac)),
            "val_macro_f1": metrics["macro_f1"],
            "val_disease_recall": metrics["disease_recall"],
            "minutes": round((time.perf_counter() - t0) / 60.0, 3),
        })

    cfg.out.mkdir(parents=True, exist_ok=True)
    (cfg.out / "learning_curve.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    plot_learning_curve(results, cfg.out / "learning_curve.png")
    return results


def _measure_e2e_ms(
    sample_path: str,
    imgsz: int,
    infer_fn,
    threshold: float,
    warmup: int = 15,
    runs: int = 100,
) -> float:
    """Đo độ trễ end-to-end (đọc ảnh PIL + tiền xử lý + forward + softmax + ngưỡng)."""
    _, eval_tf = build_transforms(imgsz, "none")

    def one_step() -> bool:
        with Image.open(sample_path) as im:
            tensor = eval_tf(im.convert("RGB")).unsqueeze(0)
        logits = infer_fn(tensor)
        shifted = logits - logits.max(axis=1, keepdims=True)
        exps = np.exp(shifted)
        probs = exps / exps.sum(axis=1, keepdims=True)
        return bool((1.0 - probs[0, 2]) >= threshold)

    for _ in range(warmup):
        one_step()
    t0 = time.perf_counter()
    for _ in range(runs):
        one_step()
    return round((time.perf_counter() - t0) * 1000.0 / runs, 3)


def eval_ort_session(
    sess: ort.InferenceSession,
    loader: torch.utils.data.DataLoader,
    threshold: float,
    sample_path: str,
    imgsz: int,
) -> tuple[dict, float, float]:
    """Đánh giá mô hình ONNX Runtime trên val, đo forward ms/ảnh và end-to-end ms/ảnh."""
    input_name = sess.get_inputs()[0].name
    all_probs: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    sample_one: np.ndarray | None = None

    for images, targets in loader:
        arr = images.numpy().astype(np.float32)
        if sample_one is None:
            sample_one = arr[:1]
        logits = sess.run(None, {input_name: arr})[0]
        shifted = logits - logits.max(axis=1, keepdims=True)
        exps = np.exp(shifted)
        probs = exps / exps.sum(axis=1, keepdims=True)
        all_probs.append(probs)
        all_targets.append(targets.numpy())

    metrics = compute_metrics(np.concatenate(all_targets), np.concatenate(all_probs), threshold=threshold, include_curves=False)
    assert sample_one is not None
    for _ in range(20):
        sess.run(None, {input_name: sample_one})
    t0 = time.perf_counter()
    for _ in range(150):
        sess.run(None, {input_name: sample_one})
    fwd_ms = round((time.perf_counter() - t0) * 1000.0 / 150, 3)
    e2e_ms = _measure_e2e_ms(
        sample_path, imgsz,
        lambda t: sess.run(None, {input_name: t.numpy().astype(np.float32)})[0],
        threshold,
    )
    return metrics, fwd_ms, e2e_ms


def export_onnx_variants(
    model: torch.nn.Module,
    weights_dir: Path,
    imgsz: int,
    train_loader: torch.utils.data.DataLoader,
) -> tuple[Path, Path, Path]:
    """Xuất mô hình sang ONNX FP32 rồi lượng tử hóa Dynamic INT8 và Static QDQ INT8."""
    onnx_fp32 = weights_dir / "model_fp32.onnx"
    onnx_int8_dyn = weights_dir / "model_int8_dynamic.onnx"
    onnx_int8_qdq = weights_dir / "model_int8_static.onnx"
    dummy = torch.randn(1, 3, imgsz, imgsz)

    torch.onnx.export(
        model, dummy, str(onnx_fp32), input_names=["image"], output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}}, opset_version=18, dynamo=False,
    )
    quantize_dynamic(str(onnx_fp32), str(onnx_int8_dyn), weight_type=QuantType.QUInt8)

    calib_samples: list[np.ndarray] = []
    for i, (img, _) in enumerate(train_loader):
        calib_samples.append(img.numpy().astype(np.float32))
        if i >= 63:
            break
    quantize_static(
        str(onnx_fp32), str(onnx_int8_qdq),
        calibration_data_reader=ValCalibrationReader("image", calib_samples),
        quant_format=QuantFormat.QDQ, activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
    )
    return onnx_fp32, onnx_int8_dyn, onnx_int8_qdq


def plot_onnx_benchmark(summary: dict, out_path: Path) -> None:
    """Vẽ biểu đồ 2 ô đối chiếu độ trễ ms/ảnh và Macro-F1 / Disease Recall sau nén INT8."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=150)
    variants = summary["variants"]
    names = [v["name"] for v in variants]
    lat = [v["ms_per_img"] for v in variants]
    f1s = [v["val_macro_f1"] for v in variants]
    recs = [v["val_disease_recall"] for v in variants]
    x = np.arange(len(names))

    ax1.bar(x, lat, width=0.55, color=["#718096", "#2b6cb0", "#2f855a", "#c05621"])
    for i, v in enumerate(lat):
        ax1.text(i, v + max(lat) * 0.03, f"{v:.2f} ms", ha="center", fontsize=8.5)
    ax1.set_xticks(x, names, rotation=15, ha="right", fontsize=8)
    ax1.set_ylabel("Độ trễ CPU batch=1 (ms/ảnh)")
    ax1.set_title("Tốc độ suy luận (thấp hơn là tốt hơn)", fontsize=9.5, fontweight="bold")
    ax1.set_ylim(0, max(lat) * 1.22)
    ax1.grid(axis="y", alpha=0.25)

    w = 0.34
    ax2.bar(x - w / 2, f1s, width=w, color="#2b6cb0", label="Val Macro-F1")
    ax2.bar(x + w / 2, recs, width=w, color="#2f855a", label=f"Val Disease Recall (@{summary['threshold']:.2f})")
    for i, (f_v, r_v) in enumerate(zip(f1s, recs)):
        ax2.text(i - w / 2, f_v + 0.012, f"{f_v:.3f}", ha="center", fontsize=7.5)
        ax2.text(i + w / 2, r_v + 0.012, f"{r_v:.3f}", ha="center", fontsize=7.5)
    ax2.set_xticks(x, names, rotation=15, ha="right", fontsize=8)
    ax2.set_ylabel("Điểm số trên VAL")
    ax2.set_title("Độ chính xác & Recall sau xuất ONNX / INT8", fontsize=9.5, fontweight="bold")
    ax2.set_ylim(0, 1.12)
    ax2.legend(fontsize=8)
    ax2.grid(axis="y", alpha=0.25)

    fig.suptitle(f"Triển khai biên: PyTorch FP32 vs ONNX FP32 vs INT8 ({summary['run']})", fontsize=10.5, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path)
    plt.close(fig)
    print("Saved:", out_path)


def run_onnx_int8_benchmark(run_dir: Path, data_dir: Path, out_dir: Path) -> dict:
    """Đo tốc độ và độ chính xác của PyTorch FP32, ONNX FP32, Dynamic INT8 và Static INT8."""
    ckpt = torch.load(run_dir / "weights" / "best.pt", map_location="cpu", weights_only=True)
    threshold = float(json.loads((run_dir / "threshold.json").read_text(encoding="utf-8"))["chosen"]["conf"])
    imgsz = int(ckpt["imgsz"])

    model = build_model(ckpt["arch"], num_classes=3, pretrained=False).eval()
    model.load_state_dict(ckpt["state_dict"])
    val_loader, _, val_paths = build_split_loader(data_dir, "val", imgsz=imgsz, batch_size=32)
    train_loader, _, _ = build_split_loader(data_dir, "train", imgsz=imgsz, batch_size=1)
    sample_path = val_paths[0]

    y_val, p_val, _ = predict_probs(model, val_loader, torch.device("cpu"))
    pt_m = compute_metrics(y_val, p_val, threshold=threshold, include_curves=False)
    dummy = torch.randn(1, 3, imgsz, imgsz)
    with torch.no_grad():
        for _ in range(20):
            model(dummy)
        t0 = time.perf_counter()
        for _ in range(150):
            model(dummy)
        pt_ms = round((time.perf_counter() - t0) * 1000.0 / 150, 3)
        pt_e2e = _measure_e2e_ms(sample_path, imgsz, lambda t: model(t).numpy(), threshold)

    fp32_p, dyn_p, qdq_p = export_onnx_variants(model, run_dir / "weights", imgsz, train_loader)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    rows = [("PyTorch FP32", run_dir / "weights" / "best.pt", pt_ms, pt_e2e, pt_m)]
    for label, path in (("ONNX FP32", fp32_p), ("ONNX INT8 (Dynamic)", dyn_p), ("ONNX INT8 (Static QDQ)", qdq_p)):
        sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        m, ms, e2e = eval_ort_session(sess, val_loader, threshold, sample_path, imgsz)
        rows.append((label, path, ms, e2e, m))

    summary = {
        "run": run_dir.name, "threshold": threshold, "imgsz": imgsz,
        "variants": [
            {
                "name": name, "size_mb": round(path.stat().st_size / 1e6, 2),
                "ms_per_img": ms, "e2e_ms_per_img": e2e,
                "val_macro_f1": m["macro_f1"],
                "val_bean_rust_f1": m["per_class_f1"]["bean_rust"],
                "val_disease_recall": m["disease_recall"],
            }
            for name, path, ms, e2e, m in rows
        ],
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "onnx_int8_benchmark.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot_onnx_benchmark(summary, out_dir / "onnx_int8_benchmark.png")
    return summary


def main() -> None:
    """Điều phối chạy từng hạng mục bonus theo lệnh chọn."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("task", choices=["lr_sweep", "learning_curve", "onnx_int8"])
    ap.add_argument("--data", type=Path, default=LAB_ROOT / "data" / "beans")
    ap.add_argument("--run", type=Path, default=None, help="Run đã chốt cho task onnx_int8")
    ap.add_argument("--arch", default="mobilenet_v3_small")
    ap.add_argument("--imgsz", type=int, default=160)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr0", type=float, default=1e-3)
    ap.add_argument("--backbone-lr-mult", type=float, default=1.0)
    ap.add_argument("--schedule", default="linear")
    ap.add_argument("--aug", default="none")
    ap.add_argument("--lpft-epochs", type=int, default=0)
    ap.add_argument("--label-smoothing", type=float, default=0.0)
    ap.add_argument("--mixup-alpha", type=float, default=0.0)
    ap.add_argument("--ema-decay", type=float, default=0.0)
    ap.add_argument("--out", type=Path, default=FIGURES_DIR)
    args = ap.parse_args()

    if args.task == "lr_sweep":
        res = run_lr_sweep(args.data, args.arch, args.imgsz, args.aug, args.out)
    elif args.task == "learning_curve":
        res = run_learning_curve(args)
    else:
        if args.run is None:
            raise SystemExit("Cần truyền --run runs/<winner>_s0 cho task onnx_int8")
        res = run_onnx_int8_benchmark(args.run.resolve(), args.data, args.out)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
