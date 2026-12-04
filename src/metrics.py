"""Tính chỉ số đánh giá phân loại 3 lớp, đường cong ngưỡng phát hiện bệnh và xuất ảnh lỗi."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

CLASSES = ["angular_leaf_spot", "bean_rust", "healthy"]
HEALTHY_IDX = 2


def compute_disease_curves(y_true: np.ndarray, probs: np.ndarray) -> dict[str, list[float]]:
    """Quét 101 ngưỡng conf trên P(disease) = 1 - P(healthy) tương thích tools/calibrate.py."""
    y_dis = (y_true != HEALTHY_IDX).astype(np.int32)
    p_dis = 1.0 - probs[:, HEALTHY_IDX]
    thresholds = np.linspace(0.0, 1.0, 101)
    prec_list: list[float] = []
    rec_list: list[float] = []
    f1_list: list[float] = []

    for thr in thresholds:
        pred = (p_dis >= thr).astype(np.int32)
        tp = int(((pred == 1) & (y_dis == 1)).sum())
        fp = int(((pred == 1) & (y_dis == 0)).sum())
        fn = int(((pred == 0) & (y_dis == 1)).sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 1.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2.0 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        prec_list.append(round(float(prec), 5))
        rec_list.append(round(float(rec), 5))
        f1_list.append(round(float(f1), 5))

    return {
        "conf": [round(float(t), 4) for t in thresholds],
        "precision": prec_list,
        "recall": rec_list,
        "f1": f1_list,
    }


def predict_with_disease_threshold(probs: np.ndarray, threshold: float) -> np.ndarray:
    """Áp ngưỡng cảnh báo bệnh P(disease) >= threshold để ra nhãn 3 lớp nhất quán."""
    p_dis = 1.0 - probs[:, HEALTHY_IDX]
    is_dis = p_dis >= threshold
    best_disease_cls = np.argmax(probs[:, :HEALTHY_IDX], axis=1)
    return np.where(is_dis, best_disease_cls, HEALTHY_IDX)


def compute_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    threshold: float = 0.50,
    include_curves: bool = True,
) -> dict:
    """Tính toàn bộ metric phân loại 3 lớp và phát hiện bệnh ở ngưỡng chỉ định."""
    y_pred_argmax = np.argmax(probs, axis=1)
    macro_f1 = float(f1_score(y_true, y_pred_argmax, average="macro", zero_division=0))
    acc = float(accuracy_score(y_true, y_pred_argmax))
    per_cls = f1_score(y_true, y_pred_argmax, average=None, labels=[0, 1, 2], zero_division=0)

    # Metric phát hiện có bệnh (nhị phân) ở ngưỡng threshold trên P(disease) = 1 - P(healthy).
    y_dis_true = (y_true != HEALTHY_IDX).astype(np.int32)
    p_dis = 1.0 - probs[:, HEALTHY_IDX]
    y_dis_pred = (p_dis >= threshold).astype(np.int32)
    dis_rec = float(recall_score(y_dis_true, y_dis_pred, zero_division=0))
    dis_prec = float(precision_score(y_dis_true, y_dis_pred, zero_division=0))
    dis_f1 = float(f1_score(y_dis_true, y_dis_pred, zero_division=0))

    # Metric 3 lớp khi áp dụng đúng ngưỡng vận hành threshold.
    y_pred_thr = predict_with_disease_threshold(probs, threshold)
    macro_f1_thr = float(f1_score(y_true, y_pred_thr, average="macro", zero_division=0))
    cm = confusion_matrix(y_true, y_pred_argmax, labels=[0, 1, 2]).tolist()

    out = {
        "macro_f1": round(macro_f1, 5),
        "accuracy": round(acc, 5),
        "disease_recall": round(dis_rec, 5),
        "disease_precision": round(dis_prec, 5),
        "disease_f1": round(dis_f1, 5),
        "macro_f1_at_threshold": round(macro_f1_thr, 5),
        "per_class_f1": {cls: round(float(val), 5) for cls, val in zip(CLASSES, per_cls)},
        "confusion_matrix": cm,
        "n_classes_seen": int(len(np.unique(y_true))),
    }
    if include_curves:
        out["curves"] = compute_disease_curves(y_true, probs)
    return out


def export_error_gallery(
    paths: list[str],
    y_true: np.ndarray,
    probs: np.ndarray,
    out_path: Path,
    title: str,
    max_items: int = 6,
) -> list[dict]:
    """Lưu lưới tối đa 6 ảnh dự đoán sai tự tin nhất (ưu tiên FN bỏ sót bệnh trước)."""
    y_pred = np.argmax(probs, axis=1)
    wrong_idx = np.where(y_pred != y_true)[0]
    if len(wrong_idx) == 0:
        return []

    # Ưu tiên lỗi bỏ sót bệnh (true != healthy, pred == healthy), sau đó xếp theo độ tự tin sai.
    records: list[dict] = []
    for idx in wrong_idx:
        t_id, p_id = int(y_true[idx]), int(y_pred[idx])
        is_fn_disease = (t_id != HEALTHY_IDX) and (p_id == HEALTHY_IDX)
        records.append({
            "index": int(idx),
            "path": paths[idx],
            "file": Path(paths[idx]).name,
            "true": CLASSES[t_id],
            "pred": CLASSES[p_id],
            "pred_conf": round(float(probs[idx, p_id]), 4),
            "p_disease": round(float(1.0 - probs[idx, HEALTHY_IDX]), 4),
            "is_fn_disease": is_fn_disease,
        })
    records.sort(key=lambda r: (not r["is_fn_disease"], -r["pred_conf"]))
    chosen = records[:max_items]

    cols = min(3, len(chosen))
    rows = int(np.ceil(len(chosen) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 4.1 * rows), dpi=150)
    axes_arr = np.atleast_1d(axes).ravel()
    for ax, item in zip(axes_arr, chosen):
        with Image.open(item["path"]) as im:
            ax.imshow(im.convert("RGB"))
        tag = "FN BỎ SÓT BỆNH" if item["is_fn_disease"] else "NHẦM LỚP"
        ax.set_title(
            f"[{tag}] {item['file']}\nThật: {item['true']} | Đoán: {item['pred']} ({item['pred_conf']:.2f})\n"
            f"P(disease) = {item['p_disease']:.2f}",
            fontsize=8,
            color="#c53030" if item["is_fn_disease"] else "#2b6cb0",
        )
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in axes_arr[len(chosen):]:
        ax.axis("off")

    fig.suptitle(title, fontsize=10.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return chosen
