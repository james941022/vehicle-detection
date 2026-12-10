"""Extract video frames and generate YOLO segmentation pseudo-labels."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="從影片抽幀並使用預訓練 YOLO11-seg 自動產生 YOLO 分割標註資料集（pseudo-label）",
    )
    parser.add_argument(
        "--source",
        required=True,
        help="輸入影片路徑（例如 traffic.mp4）",
    )
    parser.add_argument(
        "--output",
        default="datasets/auto_labeled",
        help="輸出資料集資料夾（預設 datasets/auto_labeled）",
    )
    parser.add_argument(
        "--model",
        default="yolo11n-seg.pt",
        help="用來自動標註的預訓練模型（預設 yolo11n-seg.pt）",
    )
    parser.add_argument(
        "--classes",
        default="car,motorcycle,bus,truck",
        help="要標註的類別，以逗號分隔（預設 car,motorcycle,bus,truck）",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.35,
        help="自動標註信心度門檻（預設 0.35，調高可減少誤標）",
    )
    parser.add_argument(
        "--interval",
        type=int,
        default=15,
        help="每隔幾幀抽取一張圖片（預設 15）",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="最多抽取幾張有效標註圖片（0 表示不限制，預設 0）",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.0,
        help="驗證集比例（0.0 ~ 0.5，預設 0.0 表示全部放入 train）",
    )
    return parser.parse_args()


def resolve_class_mapping(model, class_arg: str) -> tuple[list[int], dict[int, int], list[str]]:
    """Map requested class names to model IDs and sequential dataset IDs (0..K-1)."""
    requested = [c.strip().lower() for c in class_arg.split(",") if c.strip()]
    if not requested:
        raise ValueError("--classes 不可為空。")

    names_map = {str(name).lower(): int(idx) for idx, name in model.names.items()}
    model_class_ids: list[int] = []
    remap: dict[int, int] = {}
    dataset_names: list[str] = []
    missing: list[str] = []

    for req in requested:
        if req in names_map:
            orig_id = names_map[req]
            if orig_id not in remap:
                remap[orig_id] = len(dataset_names)
                model_class_ids.append(orig_id)
                dataset_names.append(str(model.names[orig_id]))
        else:
            missing.append(req)

    if missing:
        available = ", ".join(str(v) for v in model.names.values())
        raise ValueError(
            f"模型中找不到類別: {', '.join(missing)}。可用類別包含: {available}"
        )
    return model_class_ids, remap, dataset_names


def write_dataset_yaml(output_dir: Path, dataset_names: list[str], has_val: bool) -> Path:
    """Write a ready-to-train data.yaml inside the output dataset directory."""
    yaml_path = output_dir / "data.yaml"
    val_split = "images/val" if has_val else "images/train"
    lines = [
        f"path: {output_dir.resolve()}",
        "train: images/train",
        f"val: {val_split}",
        "",
        "names:",
    ]
    for idx, name in enumerate(dataset_names):
        lines.append(f"  {idx}: {name}")
    yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return yaml_path


def main() -> int:
    """CLI entry point."""
    args = parse_args()

    if args.interval < 1:
        print("錯誤：--interval 必須 >= 1", file=sys.stderr)
        return 1
    if not (0.0 <= args.val_ratio <= 0.5):
        print("錯誤：--val-ratio 必須介於 0.0 與 0.5 之間", file=sys.stderr)
        return 1

    source_path = Path(args.source)
    if not source_path.is_file():
        print(f"錯誤：找不到輸入影片 {source_path}", file=sys.stderr)
        return 1

    import cv2
    import numpy as np
    import torch
    from ultralytics import YOLO

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"載入預訓練模型：{args.model}（裝置：{device}）...")
    model = YOLO(args.model)

    try:
        model_class_ids, remap, dataset_names = resolve_class_mapping(model, args.classes)
    except ValueError as exc:
        print(f"錯誤：{exc}", file=sys.stderr)
        return 1

    output_dir = Path(args.output)
    train_img_dir = output_dir / "images" / "train"
    train_lbl_dir = output_dir / "labels" / "train"
    train_img_dir.mkdir(parents=True, exist_ok=True)
    train_lbl_dir.mkdir(parents=True, exist_ok=True)

    has_val = args.val_ratio > 0.0
    val_img_dir = output_dir / "images" / "val"
    val_lbl_dir = output_dir / "labels" / "val"
    if has_val:
        val_img_dir.mkdir(parents=True, exist_ok=True)
        val_lbl_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(source_path))
    if not cap.isOpened():
        print(f"錯誤：無法開啟影片 {source_path}", file=sys.stderr)
        return 1

    frame_idx = 0
    saved_count = 0
    total_annotations = 0
    val_stride = round(1.0 / args.val_ratio) if has_val else 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if frame_idx % args.interval != 0:
                frame_idx += 1
                continue

            results = model.predict(
                frame,
                conf=args.conf,
                classes=model_class_ids,
                device=device,
                verbose=False,
            )
            result = results[0]
            boxes = result.boxes
            masks = result.masks

            label_lines: list[str] = []
            if boxes is not None and masks is not None and len(boxes) > 0:
                cls_ids = boxes.cls.int().cpu().tolist()
                for orig_cls, poly in zip(cls_ids, masks.xyn):
                    if len(poly) < 3 or orig_cls not in remap:
                        continue
                    clipped = np.clip(poly, 0.0, 1.0)
                    coords = " ".join(f"{x:.6f} {y:.6f}" for x, y in clipped)
                    label_lines.append(f"{remap[orig_cls]} {coords}")

            if label_lines:
                is_val = has_val and val_stride > 0 and ((saved_count + 1) % val_stride == 0)
                img_dir = val_img_dir if is_val else train_img_dir
                lbl_dir = val_lbl_dir if is_val else train_lbl_dir

                stem = f"{source_path.stem}_f{frame_idx:06d}"
                img_path = img_dir / f"{stem}.jpg"
                lbl_path = lbl_dir / f"{stem}.txt"

                cv2.imwrite(str(img_path), frame)
                lbl_path.write_text("\n".join(label_lines) + "\n", encoding="utf-8")

                saved_count += 1
                total_annotations += len(label_lines)

                if args.max_frames > 0 and saved_count >= args.max_frames:
                    break

            frame_idx += 1
    finally:
        cap.release()

    yaml_path = write_dataset_yaml(output_dir, dataset_names, has_val=has_val)
    print(f"自動標註完成！共處理 {frame_idx} 幀，輸出 {saved_count} 張圖片、{total_annotations} 筆分割標註。")
    print(f"資料集路徑：{output_dir.resolve()}")
    print(f"設定檔已生成：{yaml_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
