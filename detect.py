"""Vehicle detection, segmentation, and multi-object tracking CLI using YOLO11-seg."""

from __future__ import annotations

import argparse
import colorsys
import os
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
DEFAULT_CLASSES = ["car", "motorcycle", "bus", "truck"]


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="使用 Ultralytics YOLO11-seg 進行車輛分割辨識與跨幀追蹤（CPU 可執行）",
    )
    parser.add_argument(
        "--source",
        required=True,
        help="輸入圖片（jpg/png）或影片（mp4/mov）路徑",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="輸出檔案路徑（預設儲存於 outputs/<檔名>_detected.<副檔名>）",
    )
    parser.add_argument(
        "--model",
        default="yolo11n-seg.pt",
        help="YOLO11-seg 模型權重（預設 yolo11n-seg.pt，可改為 yolo11s-seg.pt 或自訓權重）",
    )
    parser.add_argument(
        "--classes",
        default=",".join(DEFAULT_CLASSES),
        help="要辨識的車輛類別，以逗號分隔（預設 car,motorcycle,bus,truck）",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="信心度門檻（預設 0.25）",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="不開啟即時預覽視窗（無桌面環境建議加上此參數）",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="影片僅處理前 N 幀方便快速測試（0 表示全部處理，預設 0）",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=1080,
        help="輸出影像寬度，依比例縮放（預設 1080，設為 0 表示維持原始解析度）",
    )
    return parser.parse_args()


def color_for_id(identifier: int) -> tuple[int, int, int]:
    """Return a deterministic, high-contrast BGR color for an integer ID."""
    # Golden-ratio hue step keeps consecutive IDs visually distinct.
    hue = (identifier * 0.618033988749895) % 1.0
    saturation = 0.85
    value = 0.95
    r, g, b = colorsys.hsv_to_rgb(hue, saturation, value)
    return int(b * 255), int(g * 255), int(r * 255)


def resolve_target_classes(model: YOLO, class_arg: str) -> tuple[list[int], list[str]]:
    """Map requested class names to model class IDs."""
    requested = [c.strip().lower() for c in class_arg.split(",") if c.strip()]
    if not requested:
        raise ValueError("--classes 不可為空。")

    names_map = {str(name).lower(): int(idx) for idx, name in model.names.items()}
    class_ids: list[int] = []
    resolved_names: list[str] = []
    missing: list[str] = []

    for req in requested:
        if req in names_map:
            idx = names_map[req]
            if idx not in class_ids:
                class_ids.append(idx)
                resolved_names.append(str(model.names[idx]))
        else:
            missing.append(req)

    if missing:
        available = ", ".join(str(v) for v in model.names.values())
        raise ValueError(
            f"模型中找不到類別: {', '.join(missing)}。可用類別包含: {available}"
        )
    return class_ids, resolved_names


def compute_output_size(orig_w: int, orig_h: int, target_width: int) -> tuple[int, int]:
    """Compute even (width, height) preserving aspect ratio."""
    if target_width > 0:
        w = max(2, (target_width // 2) * 2)
        h = max(2, (round(orig_h * w / orig_w) // 2) * 2)
        return w, h
    w = max(2, (orig_w // 2) * 2)
    h = max(2, (orig_h // 2) * 2)
    return w, h


def resize_frame(frame: np.ndarray, target_size: tuple[int, int]) -> np.ndarray:
    """Resize frame if its dimensions differ from target_size."""
    h, w = frame.shape[:2]
    if (w, h) == target_size:
        return frame
    interp = cv2.INTER_AREA if target_size[0] < w else cv2.INTER_LINEAR
    return cv2.resize(frame, target_size, interpolation=interp)


def draw_label_pill(
    image: np.ndarray,
    text: str,
    anchor_x: int,
    anchor_y: int,
    bg_color: tuple[int, int, int],
) -> None:
    """Draw a readable text badge clamped within frame boundaries."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.55
    thickness = 2
    (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    pad_x, pad_y = 6, 4

    img_h, img_w = image.shape[:2]
    box_w = text_w + pad_x * 2
    box_h = text_h + baseline + pad_y * 2

    x1 = max(0, min(anchor_x, img_w - box_w))
    y1 = anchor_y - box_h
    if y1 < 0:
        y1 = min(anchor_y + 2, max(0, img_h - box_h))
    x2 = min(img_w, x1 + box_w)
    y2 = min(img_h, y1 + box_h)

    cv2.rectangle(image, (x1, y1), (x2, y2), bg_color, -1)

    # Pick black or white text depending on perceived brightness of bg_color (BGR).
    luminance = 0.114 * bg_color[0] + 0.587 * bg_color[1] + 0.299 * bg_color[2]
    text_color = (0, 0, 0) if luminance > 150 else (255, 255, 255)
    text_org = (x1 + pad_x, y2 - pad_y - baseline + 2)
    cv2.putText(image, text, text_org, font, font_scale, text_color, thickness, cv2.LINE_AA)


def draw_hud(
    image: np.ndarray,
    counts: Counter[str],
    class_order: list[str],
    frame_info: str | None = None,
    unique_total: int | None = None,
) -> None:
    """Draw per-class vehicle counts in the top-left corner."""
    lines = [f"{name}: {counts.get(name, 0)}" for name in class_order]
    lines.append(f"Total: {sum(counts.values())}")
    if unique_total is not None:
        lines.append(f"Unique IDs: {unique_total}")
    if frame_info:
        lines.append(frame_info)

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    thickness = 2
    line_gap = 8
    pad = 12

    text_sizes = [cv2.getTextSize(line, font, font_scale, thickness)[0] for line in lines]
    panel_w = max(w for w, _ in text_sizes) + pad * 2
    line_h = max(h for _, h in text_sizes)
    panel_h = len(lines) * line_h + (len(lines) - 1) * line_gap + pad * 2

    margin = 12
    x1, y1 = margin, margin
    x2 = min(image.shape[1] - 1, x1 + panel_w)
    y2 = min(image.shape[0] - 1, y1 + panel_h)

    roi = image[y1:y2, x1:x2]
    dark = np.zeros_like(roi)
    cv2.addWeighted(dark, 0.65, roi, 0.35, 0, dst=roi)
    cv2.rectangle(image, (x1, y1), (x2, y2), (200, 200, 200), 1)

    y_cursor = y1 + pad + line_h
    for idx, line in enumerate(lines):
        color = (120, 255, 160) if idx == len(class_order) else (255, 255, 255)
        cv2.putText(
            image,
            line,
            (x1 + pad, y_cursor),
            font,
            font_scale,
            color,
            thickness,
            cv2.LINE_AA,
        )
        y_cursor += line_h + line_gap


def annotate_frame(
    frame: np.ndarray,
    result,
    model: YOLO,
    class_order: list[str],
    is_video: bool,
    frame_info: str | None = None,
    seen_ids_by_class: dict[str, set[int]] | None = None,
) -> tuple[np.ndarray, Counter[str]]:
    """Render semi-transparent masks, contours, labels, and HUD on a frame."""
    annotated = frame.copy()
    h, w = annotated.shape[:2]
    counts: Counter[str] = Counter()

    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        unique_total = (
            sum(len(s) for s in seen_ids_by_class.values())
            if seen_ids_by_class is not None
            else None
        )
        draw_hud(annotated, counts, class_order, frame_info=frame_info, unique_total=unique_total)
        return annotated, counts

    cls_ids = boxes.cls.int().cpu().tolist()
    confs = boxes.conf.cpu().tolist()
    xyxys = boxes.xyxy.int().cpu().tolist()
    track_ids = boxes.id.int().cpu().tolist() if boxes.id is not None else [None] * len(cls_ids)

    masks_tensor = result.masks.data if result.masks is not None else None
    masks_np = masks_tensor.cpu().numpy() if masks_tensor is not None else None

    mask_layer = np.zeros_like(annotated)
    has_mask = np.zeros((h, w), dtype=bool)
    contours_to_draw: list[tuple[list[np.ndarray], tuple[int, int, int]]] = []
    labels_to_draw: list[tuple[str, int, int, tuple[int, int, int]]] = []

    for i, (cls_id, conf, box, track_id) in enumerate(zip(cls_ids, confs, xyxys, track_ids)):
        cls_name = str(model.names[cls_id])
        counts[cls_name] += 1

        if is_video and track_id is not None:
            color = color_for_id(track_id)
            label = f"{cls_name} #{track_id} {conf:.2f}"
            if seen_ids_by_class is not None:
                seen_ids_by_class.setdefault(cls_name, set()).add(track_id)
        else:
            color = color_for_id(cls_id * 17 + (i + 1) if not is_video else cls_id + 1)
            label = f"{cls_name} {conf:.2f}"

        if masks_np is not None and i < len(masks_np):
            m = masks_np[i]
            if m.shape[0] != h or m.shape[1] != w:
                m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
            binary_mask = (m > 0.5).astype(np.uint8)
            mask_bool = binary_mask.astype(bool)
            mask_layer[mask_bool] = color
            has_mask |= mask_bool

            contours, _ = cv2.findContours(
                binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            if contours:
                contours_to_draw.append((list(contours), color))
        else:
            x1, y1, x2, y2 = box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

        labels_to_draw.append((label, box[0], box[1], color))

    if np.any(has_mask):
        alpha = 0.40
        annotated[has_mask] = (
            annotated[has_mask].astype(np.float32) * (1.0 - alpha)
            + mask_layer[has_mask].astype(np.float32) * alpha
        ).astype(np.uint8)

    for contours, color in contours_to_draw:
        cv2.drawContours(annotated, contours, -1, color, 2, lineType=cv2.LINE_AA)

    for label, x1, y1, color in labels_to_draw:
        draw_label_pill(annotated, label, x1, y1, color)

    unique_total = (
        sum(len(s) for s in seen_ids_by_class.values())
        if seen_ids_by_class is not None
        else None
    )
    draw_hud(annotated, counts, class_order, frame_info=frame_info, unique_total=unique_total)
    return annotated, counts


def build_default_output_path(source_path: Path, is_video: bool) -> Path:
    """Create default output path under outputs/."""
    out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    ext = ".mp4" if is_video else (source_path.suffix.lower() or ".jpg")
    return out_dir / f"{source_path.stem}_detected{ext}"


def has_audio_stream(video_path: Path) -> bool:
    """Return True if the source video contains at least one audio stream."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return False
    cmd = [
        ffprobe,
        "-v",
        "error",
        "-select_streams",
        "a",
        "-show_entries",
        "stream=index",
        "-of",
        "csv=p=0",
        str(video_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return proc.returncode == 0 and bool(proc.stdout.strip())


def encode_h264_with_audio(
    raw_video_path: Path,
    source_video_path: Path,
    final_output_path: Path,
) -> bool:
    """Re-encode video to H.264 MP4 and preserve source audio if present."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return False

    keep_audio = has_audio_stream(source_video_path)
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(raw_video_path),
    ]
    if keep_audio:
        cmd.extend(["-i", str(source_video_path)])

    cmd.extend(
        [
            "-map",
            "0:v:0",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "fast",
            "-crf",
            "23",
            "-movflags",
            "+faststart",
        ]
    )
    if keep_audio:
        cmd.extend(["-map", "1:a:0", "-c:a", "aac", "-shortest"])

    cmd.append(str(final_output_path))
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        print(
            f"[警告] ffmpeg 轉檔 H.264 失敗，將改用原始 OpenCV 輸出：{proc.stderr.splitlines()[-1] if proc.stderr else ''}",
            file=sys.stderr,
        )
        return False
    return True


def can_open_gui(headless: bool) -> bool:
    """Check whether OpenCV GUI preview can safely be displayed."""
    if headless:
        return False
    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
        return False
    return True


def process_image(
    source_path: Path,
    output_path: Path,
    model: YOLO,
    class_ids: list[int],
    class_order: list[str],
    args: argparse.Namespace,
    device: str,
) -> None:
    """Run detection/segmentation on a single image."""
    image = cv2.imread(str(source_path))
    if image is None:
        raise RuntimeError(f"無法讀取圖片：{source_path}")

    target_size = compute_output_size(image.shape[1], image.shape[0], args.width)
    resized = resize_frame(image, target_size)

    results = model.predict(
        resized,
        conf=args.conf,
        classes=class_ids,
        device=device,
        verbose=False,
    )
    annotated, counts = annotate_frame(
        resized,
        results[0],
        model=model,
        class_order=class_order,
        is_video=False,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), annotated):
        raise RuntimeError(f"無法寫入輸出圖片：{output_path}")

    summary = ", ".join(f"{name}={counts.get(name, 0)}" for name in class_order)
    print(f"圖片辨識完成：{output_path}")
    print(f"偵測數量：{summary}（共 {sum(counts.values())} 輛）")

    if can_open_gui(args.headless):
        try:
            cv2.imshow("Vehicle Detection", annotated)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        except cv2.error:
            pass


def process_video(
    source_path: Path,
    output_path: Path,
    model: YOLO,
    class_ids: list[int],
    class_order: list[str],
    args: argparse.Namespace,
    device: str,
) -> None:
    """Run detection, segmentation, and tracking on a video."""
    cap = cv2.VideoCapture(str(source_path))
    if not cap.isOpened():
        raise RuntimeError(f"無法開啟影片：{source_path}")

    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0 or np.isnan(fps):
        fps = 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    target_size = compute_output_size(orig_w, orig_h, args.width)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix.lower() != ".mp4":
        output_path = output_path.with_suffix(".mp4")

    tmp_fd, tmp_name = tempfile.mkstemp(suffix=".mp4", dir=str(output_path.parent))
    os.close(tmp_fd)
    raw_output_path = Path(tmp_name)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(raw_output_path), fourcc, fps, target_size)
    if not writer.isOpened():
        cap.release()
        raw_output_path.unlink(missing_ok=True)
        raise RuntimeError(f"無法建立暫存影片寫入器：{raw_output_path}")

    show_gui = can_open_gui(args.headless)
    seen_ids_by_class: dict[str, set[int]] = {name: set() for name in class_order}
    frame_idx = 0
    max_frames = args.max_frames if args.max_frames and args.max_frames > 0 else None

    try:
        while True:
            if max_frames is not None and frame_idx >= max_frames:
                break
            ok, frame = cap.read()
            if not ok:
                break

            frame_idx += 1
            resized = resize_frame(frame, target_size)
            results = model.track(
                resized,
                persist=True,
                tracker="bytetrack.yaml",
                conf=args.conf,
                classes=class_ids,
                device=device,
                verbose=False,
            )

            frame_label = (
                f"Frame: {frame_idx}/{total_frames}" if total_frames > 0 else f"Frame: {frame_idx}"
            )
            annotated, _ = annotate_frame(
                resized,
                results[0],
                model=model,
                class_order=class_order,
                is_video=True,
                frame_info=frame_label,
                seen_ids_by_class=seen_ids_by_class,
            )
            writer.write(annotated)

            if frame_idx % 30 == 0 or frame_idx == 1:
                unique_now = sum(len(v) for v in seen_ids_by_class.values())
                print(f"處理進度：第 {frame_idx} 幀（累計追蹤車輛 ID 數：{unique_now}）")

            if show_gui:
                try:
                    cv2.imshow("Vehicle Detection", annotated)
                    if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                        break
                except cv2.error:
                    show_gui = False
    finally:
        cap.release()
        writer.release()
        if show_gui:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass

    if frame_idx == 0:
        raw_output_path.unlink(missing_ok=True)
        raise RuntimeError(f"影片中沒有可讀取的影格：{source_path}")

    if encode_h264_with_audio(raw_output_path, source_path, output_path):
        raw_output_path.unlink(missing_ok=True)
    else:
        shutil.move(str(raw_output_path), str(output_path))

    total_unique = sum(len(v) for v in seen_ids_by_class.values())
    class_summary = ", ".join(
        f"{name}={len(seen_ids_by_class.get(name, set()))}" for name in class_order
    )
    print(f"影片處理完成：{output_path}")
    print(f"共處理影格數：{frame_idx} 幀（解析度 {target_size[0]}x{target_size[1]}，FPS {fps:.2f}）")
    print(f"跨幀追蹤獨立車輛數：{class_summary}（總計 {total_unique} 輛）")


def main() -> int:
    """CLI entry point."""
    args = parse_args()
    source_path = Path(args.source)
    if not source_path.is_file():
        print(f"錯誤：找不到輸入檔案 {source_path}", file=sys.stderr)
        return 1

    ext = source_path.suffix.lower()
    if ext in IMAGE_EXTENSIONS:
        is_video = False
    elif ext in VIDEO_EXTENSIONS:
        is_video = True
    else:
        print(
            f"錯誤：不支援的檔案格式 '{ext}'。支援圖片 ({', '.join(sorted(IMAGE_EXTENSIONS))}) "
            f"與影片 ({', '.join(sorted(VIDEO_EXTENSIONS))})。",
            file=sys.stderr,
        )
        return 1

    output_path = (
        Path(args.output)
        if args.output
        else build_default_output_path(source_path, is_video=is_video)
    )
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"載入模型：{args.model}（裝置：{device}）...")
    model = YOLO(args.model)

    try:
        class_ids, class_order = resolve_target_classes(model, args.classes)
    except ValueError as exc:
        print(f"錯誤：{exc}", file=sys.stderr)
        return 1

    try:
        if is_video:
            process_video(source_path, output_path, model, class_ids, class_order, args, device)
        else:
            process_image(source_path, output_path, model, class_ids, class_order, args, device)
    except Exception as exc:
        print(f"執行失敗：{exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
