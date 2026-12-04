"""Tải bộ ảnh thật Beans (Makerere AI Lab, MIT), khử trùng/gần trùng và chia sạch train/val/test."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import shutil
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import pyarrow.parquet as pq

LAB_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = LAB_ROOT / "data" / "beans_raw"
OUT_DIR = LAB_ROOT / "data" / "beans"
CLASSES = ["angular_leaf_spot", "bean_rust", "healthy"]

PARQUET_URLS = {
    "train": "https://huggingface.co/datasets/AI-Lab-Makerere/beans/resolve/main/data/train-00000-of-00001.parquet",
    "validation": "https://huggingface.co/datasets/AI-Lab-Makerere/beans/resolve/main/data/validation-00000-of-00001.parquet",
    "test": "https://huggingface.co/datasets/AI-Lab-Makerere/beans/resolve/main/data/test-00000-of-00001.parquet",
}


def download_raw_parquets(raw_dir: Path) -> dict[str, Path]:
    """Tải 3 tệp parquet chính thức của Beans nếu chưa có trên đĩa."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for split, url in PARQUET_URLS.items():
        target = raw_dir / f"{split}.parquet"
        if not target.is_file() or target.stat().st_size == 0:
            print(f"[download] {split} <- {url}")
            urllib.request.urlretrieve(url, target)
        paths[split] = target
    return paths


def compute_dhash(img: Image.Image, hash_size: int = 8) -> int:
    """Tính mã băm cảm nhận dHash 64-bit để phát hiện ảnh chụp gần giống nhau."""
    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    pixels = np.asarray(gray, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]
    bits = diff.flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def hamming_distance(a: int, b: int) -> int:
    """Tính khoảng cách Hamming giữa hai mã dHash 64-bit."""
    return (a ^ b).bit_count()


def load_records(parquet_paths: dict[str, Path]) -> list[dict]:
    """Đọc toàn bộ ảnh, nhãn, mã SHA-256 và dHash từ 3 tệp parquet."""
    records: list[dict] = []
    idx = 0
    for orig_split, path in parquet_paths.items():
        table = pq.read_table(path)
        images = table["image"].to_pylist()
        labels = table["labels"].to_pylist()
        for img_obj, label_id in zip(images, labels):
            raw_bytes = img_obj["bytes"]
            sha = hashlib.sha256(raw_bytes).hexdigest()
            with Image.open(io.BytesIO(raw_bytes)) as im:
                rgb = im.convert("RGB")
                dhash = compute_dhash(rgb)
                size = rgb.size
            records.append({
                "id": idx,
                "orig_split": orig_split,
                "label": int(label_id),
                "class_name": CLASSES[int(label_id)],
                "sha256": sha,
                "dhash": dhash,
                "size": size,
                "bytes": raw_bytes,
            })
            idx += 1
    return records


def _group_near_duplicates(unique_records: list[dict], dhash_thresh: int) -> tuple[dict[int, list[dict]], int, int]:
    """Gom cụm ảnh gần trùng bằng Union-Find theo khoảng cách Hamming dHash <= ngưỡng."""
    n = len(unique_records)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    near_pairs, orig_cross_near = 0, 0
    dhashes = [r["dhash"] for r in unique_records]
    for i in range(n):
        hi = dhashes[i]
        for j in range(i + 1, n):
            if hamming_distance(hi, dhashes[j]) <= dhash_thresh:
                near_pairs += 1
                if unique_records[i]["orig_split"] != unique_records[j]["orig_split"]:
                    orig_cross_near += 1
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri

    clusters: dict[int, list[dict]] = defaultdict(list)
    for i, rec in enumerate(unique_records):
        root = find(i)
        rec["group_id"] = root
        clusters[root].append(rec)
    return clusters, near_pairs, orig_cross_near


def audit_and_group(records: list[dict], dhash_thresh: int = 6) -> tuple[list[dict], dict]:
    """Khử bản trùng tuyệt đối (SHA-256) và gom cụm ảnh gần trùng (dHash) bằng Union-Find."""
    by_sha: dict[str, list[dict]] = defaultdict(list)
    for rec in records:
        by_sha[rec["sha256"]].append(rec)

    exact_dup_groups = [g for g in by_sha.values() if len(g) > 1]
    orig_cross_exact = sum(1 for g in exact_dup_groups if len({r["orig_split"] for r in g}) > 1)
    unique_records = sorted((g[0] for g in by_sha.values()), key=lambda r: r["id"])

    clusters, near_pairs, orig_cross_near = _group_near_duplicates(unique_records, dhash_thresh)
    multi_clusters = [c for c in clusters.values() if len(c) > 1]
    audit = {
        "total_raw": len(records),
        "exact_duplicate_groups": len(exact_dup_groups),
        "exact_duplicates_removed": len(records) - len(unique_records),
        "orig_cross_split_exact_groups": orig_cross_exact,
        "dhash_threshold": dhash_thresh,
        "near_duplicate_pairs": near_pairs,
        "orig_cross_split_near_pairs": orig_cross_near,
        "unique_images": len(unique_records),
        "n_groups": len(clusters),
        "multi_image_groups": len(multi_clusters),
        "max_group_size": max(len(c) for c in clusters.values()),
    }
    return unique_records, audit


def stratified_group_split(
    records: list[dict],
    ratios: tuple[float, float, float] = (0.60, 0.20, 0.20),
    seed: int = 42,
) -> dict[str, list[dict]]:
    """Chia tầng theo nhóm dHash để cân bằng lớp và đảm bảo 0 nhóm bị cắt ngang hai tập."""
    rng = random.Random(seed)
    groups_by_id: dict[int, list[dict]] = defaultdict(list)
    for rec in records:
        groups_by_id[rec["group_id"]].append(rec)

    # Xếp nhóm theo lớp chiếm đa số; ưu tiên phân bổ nhóm lớn trước để giữ đúng tỷ lệ 60/20/20.
    grouped: list[tuple[int, int, list[dict]]] = []
    for gid, items in groups_by_id.items():
        major_cls = Counter(r["label"] for r in items).most_common(1)[0][0]
        grouped.append((len(items), major_cls, items))
    rng.shuffle(grouped)
    grouped.sort(key=lambda t: t[0], reverse=True)

    total_per_cls = Counter(r["label"] for r in records)
    split_names = ("train", "val", "test")
    targets = {
        s: {c: total_per_cls[c] * ratio for c in range(len(CLASSES))}
        for s, ratio in zip(split_names, ratios)
    }
    current = {s: Counter() for s in split_names}
    splits: dict[str, list[dict]] = {s: [] for s in split_names}

    for _, _, items in grouped:
        cls_counts = Counter(r["label"] for r in items)
        # Chọn split có mức thiếu hụt tương đối lớn nhất đối với các lớp trong nhóm này.
        best_split = max(
            split_names,
            key=lambda s: sum(
                (targets[s][c] - current[s][c]) / max(targets[s][c], 1.0) * cnt
                for c, cnt in cls_counts.items()
            ),
        )
        splits[best_split].extend(items)
        for c, cnt in cls_counts.items():
            current[best_split][c] += cnt

    # Xác minh bất biến không rò rỉ giữa 3 tập.
    group_sets = {s: {r["group_id"] for r in items} for s, items in splits.items()}
    assert not (group_sets["train"] & group_sets["val"]), "Rò rỉ nhóm giữa train và val"
    assert not (group_sets["train"] & group_sets["test"]), "Rò rỉ nhóm giữa train và test"
    assert not (group_sets["val"] & group_sets["test"]), "Rò rỉ nhóm giữa val và test"
    return splits


def export_splits(splits: dict[str, list[dict]], out_dir: Path, audit: dict, seed: int) -> dict:
    """Ghi ảnh ra cây thư mục ImageFolder (train/val/test) và xuất manifest.json."""
    if out_dir.exists():
        shutil.rmtree(out_dir)

    summary_counts: dict[str, dict[str, int]] = {}
    for split, items in splits.items():
        summary_counts[split] = {cls: 0 for cls in CLASSES}
        for i, rec in enumerate(sorted(items, key=lambda r: r["id"])):
            cls = rec["class_name"]
            dst_dir = out_dir / split / cls
            dst_dir.mkdir(parents=True, exist_ok=True)
            fname = f"beans_{rec['id']:04d}_g{rec['group_id']:04d}.jpg"
            with Image.open(io.BytesIO(rec["bytes"])) as im:
                im.convert("RGB").save(dst_dir / fname, format="JPEG", quality=95)
            summary_counts[split][cls] += 1

    manifest = {
        "dataset": "AI-Lab-Makerere/beans",
        "source_url": "https://huggingface.co/datasets/AI-Lab-Makerere/beans",
        "license": "MIT",
        "classes": CLASSES,
        "seed": seed,
        "ratios": [0.60, 0.20, 0.20],
        "audit": audit,
        "counts": summary_counts,
        "totals": {s: sum(c.values()) for s, c in summary_counts.items()},
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest


def save_sample_grid(out_dir: Path, fig_path: Path) -> None:
    """Vẽ lưới 3x4 ảnh mẫu thật từ tập train minh họa trực quan 3 lớp bệnh lá đậu."""
    fig, axes = plt.subplots(3, 4, figsize=(10.5, 7.6), dpi=150)
    titles_vi = {
        "angular_leaf_spot": "angular_leaf_spot\n(Đốm góc vi khuẩn)",
        "bean_rust": "bean_rust\n(Bệnh gỉ sắt nấm)",
        "healthy": "healthy\n(Lá khỏe mạnh)",
    }
    for row, cls in enumerate(CLASSES):
        imgs = sorted((out_dir / "train" / cls).glob("*.jpg"))[:4]
        for col, img_path in enumerate(imgs):
            ax = axes[row, col]
            with Image.open(img_path) as im:
                ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            if col == 0:
                ax.set_ylabel(titles_vi[cls], fontsize=9, fontweight="bold")
    fig.suptitle("Mẫu ảnh chụp thật ngoài ruộng — Bộ dữ liệu Beans (Makerere AI Lab, MIT)", fontsize=11, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path)
    plt.close(fig)


def main() -> None:
    """Điểm vào dòng lệnh chuẩn bị dữ liệu sạch cho bài thí nghiệm."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dhash-thresh", type=int, default=6)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    args = ap.parse_args()

    parquet_paths = download_raw_parquets(RAW_DIR)
    records = load_records(parquet_paths)
    unique_records, audit = audit_and_group(records, dhash_thresh=args.dhash_thresh)
    splits = stratified_group_split(unique_records, ratios=(0.60, 0.20, 0.20), seed=args.seed)
    manifest = export_splits(splits, args.out, audit, seed=args.seed)
    save_sample_grid(args.out, LAB_ROOT / "figures" / "dataset_samples.png")

    print("=== KIỂM TOÁN CHỐNG RÒ RỈ BEANS ===")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
