"""Đánh giá tập TEST đúng một lần cho cấu hình đã chốt trên val và ghi runs/TEST_LOG.txt."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path

import torch

from src.data_utils import build_split_loader
from src.metrics import compute_metrics, export_error_gallery
from src.schedules import build_model
from src.train_cls import predict_probs

LAB_ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = LAB_ROOT / "runs"


def read_chosen_threshold(run_dir: Path) -> float:
    """Đọc ngưỡng P(disease) đã hiệu chuẩn trên tập val từ threshold.json."""
    thr_path = run_dir / "threshold.json"
    if not thr_path.is_file():
        raise SystemExit(
            f"Thiếu {thr_path}: phải chạy `python tools/calibrate.py {run_dir}` trên val trước khi mở test."
        )
    data = json.loads(thr_path.read_text(encoding="utf-8"))
    chosen = data.get("chosen", {})
    conf = chosen.get("conf")
    if not isinstance(conf, (int, float)) or not (0.0 <= float(conf) <= 1.0):
        raise SystemExit(f"Ngưỡng không hợp lệ trong {thr_path}: {chosen}")
    return float(conf)


def evaluate_sealed_test(
    run_dir: Path,
    data_dir: Path,
    threshold: float,
    timestamp: str,
    save_errors: Path | None,
) -> dict:
    """Chạy suy luận 1 lượt trên tập test bằng checkpoint tốt nhất và trả về báo cáo JSON."""
    run_name = run_dir.name
    weights_path = run_dir / "weights" / "best.pt"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(weights_path, map_location=device, weights_only=True)
    model = build_model(ckpt["arch"], num_classes=3, pretrained=False).to(device)
    model.load_state_dict(ckpt["state_dict"])

    test_loader, _, test_paths = build_split_loader(data_dir, "test", imgsz=int(ckpt["imgsz"]), batch_size=32)
    y_test, p_test, _ = predict_probs(model, test_loader, device)
    metrics = compute_metrics(y_test, p_test, threshold=threshold, include_curves=False)

    payload = {
        "run": run_name,
        "split": "test",
        "threshold": threshold,
        "imgsz": int(ckpt["imgsz"]),
        "seed": int(ckpt["seed"]),
        "weights": f"runs/{run_name}/weights/best.pt",
        "evaluated_at": timestamp,
        **metrics,
    }
    if save_errors is not None:
        export_error_gallery(
            test_paths, y_test, p_test, save_errors,
            title=f"Ảnh lỗi trên tập TEST (đo 1 lần) — {run_name}",
        )
    return payload


def main() -> None:
    """Đánh giá duy nhất một lần trên tập test niêm phong và đối chiếu TEST_LOG.txt."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run", type=Path, help="Thư mục run đã chốt, ví dụ runs/aug_s0")
    ap.add_argument("--data", type=Path, default=LAB_ROOT / "data" / "beans")
    ap.add_argument("--final", action="store_true", help="Bắt buộc xác nhận mở niêm phong tập test")
    ap.add_argument("--reuse", action="store_true", help="Dùng lại eval_test.json nếu đã đo cùng ngưỡng")
    ap.add_argument("--save-errors", type=Path, default=None)
    args = ap.parse_args()

    if not args.final:
        raise SystemExit("Từ chối chạy tập test: bắt buộc truyền cờ --final sau khi chốt model và ngưỡng trên val.")

    run_dir = args.run.resolve()
    run_name = run_dir.name
    threshold = read_chosen_threshold(run_dir)
    out_path = run_dir / "eval_test.json"

    if out_path.is_file():
        existing = json.loads(out_path.read_text(encoding="utf-8"))
        if args.reuse and existing.get("run") == run_name and existing.get("threshold") == threshold:
            print(f"[reuse] Dùng lại kết quả test đã niêm phong tại {out_path}")
            return
        raise SystemExit(
            f"Đã tồn tại {out_path}. Không được đo lặp tập test; truyền --reuse nếu chỉ muốn giữ kết quả cũ."
        )

    if not (run_dir / "weights" / "best.pt").is_file():
        raise SystemExit(f"Không tìm thấy checkpoint: {run_dir / 'weights' / 'best.pt'}")

    # Ghi nhật ký lượt mở test trước khi chạy suy luận đúng chuẩn verify.py.
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    test_log = RUNS_DIR / "TEST_LOG.txt"
    test_log.parent.mkdir(parents=True, exist_ok=True)
    with test_log.open("a", encoding="utf-8") as fh:
        fh.write(f"{timestamp}\t{run_name}\tthreshold={threshold}\n")

    payload = evaluate_sealed_test(run_dir, args.data, threshold, timestamp, args.save_errors)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"=== KẾT QUẢ TEST NIÊM PHONG ({run_name}, threshold={threshold}) ===")
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
