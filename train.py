"""Fine-tune YOLO11-seg on a custom segmentation dataset."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="使用預訓練 YOLO11-seg 權重在自備分割資料集上微調訓練",
    )
    parser.add_argument(
        "--data",
        default="data.yaml",
        help="資料集設定檔路徑（預設 data.yaml）",
    )
    parser.add_argument(
        "--model",
        default="yolo11n-seg.pt",
        help="微調起點權重（預設 yolo11n-seg.pt）",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="訓練輪數（預設 50）",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="訓練影像尺寸（預設 640）",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=8,
        help="批次大小（CPU 建議 4~8，預設 8）",
    )
    parser.add_argument(
        "--project",
        default="runs/segment",
        help="訓練結果儲存根目錄（預設 runs/segment）",
    )
    parser.add_argument(
        "--name",
        default="train",
        help="本次訓練實驗名稱（預設 train）",
    )
    return parser.parse_args()


def validate_data_yaml(data_path: Path) -> Path:
    """Validate that data.yaml exists and points to an existing train image directory."""
    if not data_path.is_file():
        raise FileNotFoundError(f"找不到資料集設定檔：{data_path}")

    from ultralytics.utils import YAML

    config = YAML.load(data_path) or {}
    root = config.get("path", ".")
    train_rel = config.get("train")
    if not train_rel:
        raise ValueError(f"{data_path} 缺少 'train' 欄位。")

    root_path = Path(root)
    if not root_path.is_absolute():
        # Ultralytics resolves relative 'path' against current working directory or yaml parent.
        cwd_candidate = Path.cwd() / root_path
        yaml_candidate = data_path.parent / root_path
        root_path = cwd_candidate if cwd_candidate.exists() else yaml_candidate

    train_path = Path(train_rel)
    if not train_path.is_absolute():
        train_path = root_path / train_path

    if not train_path.exists():
        raise FileNotFoundError(
            f"找不到訓練圖片資料夾：{train_path}\n"
            "請先準備資料集，或先執行 auto_label.py 從影片自動產生標註資料。"
        )
    return data_path.resolve()


def main() -> int:
    """CLI entry point."""
    args = parse_args()
    data_path = Path(args.data)

    try:
        resolved_data = validate_data_yaml(data_path)
    except Exception as exc:
        print(f"錯誤：{exc}", file=sys.stderr)
        return 1

    import torch
    from ultralytics import YOLO

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"開始微調訓練：base={args.model}, data={resolved_data}, epochs={args.epochs}, imgsz={args.imgsz}, device={device}")

    model = YOLO(args.model)
    results = model.train(
        data=str(resolved_data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        project=args.project,
        name=args.name,
    )

    save_dir = getattr(results, "save_dir", Path(args.project) / args.name)
    best_pt = Path(save_dir) / "weights" / "best.pt"
    print(f"訓練完成！最佳權重路徑：{best_pt}")
    print(f"可使用以下指令測試微調模型：\n  python detect.py --source test.mp4 --model {best_pt}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
