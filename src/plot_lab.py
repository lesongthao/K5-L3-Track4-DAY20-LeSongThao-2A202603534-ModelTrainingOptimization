"""Vẽ biểu đồ đường cong chẩn đoán (n20_curves.png) và biểu đồ cột so sánh các run."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PALETTE = ["#2b6cb0", "#c05621", "#2f855a", "#6b46c1", "#b83280", "#718096", "#d69e2e"]


def read_results_csv(run_dir: Path) -> dict[str, list[float]]:
    """Đọc toàn bộ cột số từ results.csv của một run."""
    with (run_dir / "results.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    out: dict[str, list[float]] = {}
    for key in rows[0]:
        try:
            out[key.strip()] = [float(r[key]) for r in rows]
        except ValueError:
            continue
    return out


def diagnose_curves(data: dict[str, list[float]]) -> str:
    """Đưa ra nhận xét sơ bộ từ đường cong train/val loss và macro-F1."""
    tl, vl, f1 = data["train_loss"], data["val_loss"], data["val_macro_f1"]
    n = len(f1)
    tail = max(2, n // 4)
    best_ep = max(range(n), key=lambda i: f1[i]) + 1
    notes: list[str] = []
    if vl[-1] > min(vl) * 1.10 and tl[-1] < tl[-tail]:
        notes.append(f"val_loss tăng ({min(vl):.3f} -> {vl[-1]:.3f}) trong khi train_loss giảm: dấu hiệu overfit")
    if best_ep >= n - 1:
        notes.append(f"best val_macro_f1 ở epoch {best_ep}/{n}: đường cong vẫn đang cải thiện ở cuối")
    if max(f1) < 0.45:
        notes.append("val_macro_f1 thấp (<0.45): kiểm tra LR hoặc đường ống dữ liệu")
    if not notes:
        notes.append(f"best epoch {best_ep}/{n} (val_macro_f1={max(f1):.4f}), gap train/val ổn định")
    return "; ".join(notes)


def plot_curves(run_dirs: list[Path], out_path: Path) -> None:
    """Vẽ 4 biểu đồ 2x2: Train Loss, Val Loss, Val Macro-F1 và Learning Rate thực tế."""
    panels = [
        ("Train Loss", "train_loss"),
        ("Val Loss", "val_loss"),
        ("Val Macro-F1", "val_macro_f1"),
        ("Learning Rate thực tế (head)", "lr_head"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.6), dpi=150)
    for idx, run_dir in enumerate(run_dirs):
        data = read_results_csv(run_dir)
        epochs = data["epoch"]
        color = PALETTE[idx % len(PALETTE)]
        for ax, (title, col) in zip(axes.flat, panels):
            if col in data:
                ax.plot(epochs, data[col], color=color, lw=2.0, label=run_dir.name)
                ax.set_title(title, fontsize=9.5, fontweight="bold")
                ax.grid(alpha=0.25)
        print(f"{run_dir.name}: {diagnose_curves(data)}")

    axes[0, 0].legend(fontsize=8)
    for ax in axes[1]:
        ax.set_xlabel("Epoch", fontsize=8.5)
    fig.suptitle("Đường cong huấn luyện & chẩn đoán (Lab N20 · Beans)", fontsize=11, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    print("plot:", out_path)


def plot_bars(run_dirs: list[Path], out_path: Path, metric: str) -> None:
    """Vẽ biểu đồ cột đối chiếu metric trên tập val giữa các run."""
    names: list[str] = []
    values: list[float] = []
    for run_dir in run_dirs:
        ev = json.loads((run_dir / "eval_val.json").read_text(encoding="utf-8"))
        names.append(run_dir.name)
        values.append(float(ev[metric]))

    fig, ax = plt.subplots(figsize=(max(6.5, 0.95 * len(names) + 2.0), 4.2), dpi=150)
    x = list(range(len(names)))
    colors = ["#718096" if n.startswith("base_") else "#2b6cb0" for n in names]
    bars = ax.bar(x, values, width=0.62, color=colors)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2.0, val + 0.008, f"{val:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x, names, rotation=22, ha="right", fontsize=8.5)
    ax.set_ylabel(f"val {metric}", fontsize=9)
    ax.set_ylim(0.0, min(1.08, max(values) * 1.15))
    ax.grid(axis="y", alpha=0.25)
    ax.set_title(f"So sánh các lượt huấn luyện trên tập VAL ({metric})", fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    print("plot:", out_path)


def main() -> None:
    """Điểm vào dòng lệnh vẽ đường cong hoặc biểu đồ cột."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--bars", action="store_true")
    ap.add_argument("--metric", default="macro_f1")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    out = args.out or (args.runs[0] / ("n20_bars.png" if args.bars else "n20_curves.png"))
    if args.bars:
        plot_bars(args.runs, out, args.metric)
    else:
        plot_curves(args.runs, out)


if __name__ == "__main__":
    main()
