"""
src/predict.py
使用训练好的 YOLO26-Seg 模型对测试集图像执行实例分割推理，保存带掩码的结果图与检测汇总 CSV（实验十一 任务 5）。

用法（在 实验十一/src 目录下运行）：
    python predict.py --model ../runs/segment/train/weights/best.pt --source ../dataset/test/images --output ../results/test_predictions
"""

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent


def save_image_cn(path: Path, image: np.ndarray) -> None:
    """兼容 Windows 中文路径的图片保存函数。"""
    ok, encoded = cv2.imencode(path.suffix or ".png", image)
    if not ok:
        raise RuntimeError(f"无法编码图片: {path}")
    encoded.tofile(path)


def read_image_cn(path: Path) -> np.ndarray:
    """兼容 Windows 中文路径的图片读取函数。"""
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"无法读取图片: {path}")
    return img


def predict_images(
    model_path: str,
    source_path: str,
    output_dir: str,
    conf: float = 0.25,
    img_size: int = 640,
    device: str = "auto",
):
    model_file = Path(model_path)
    src = Path(source_path)
    out = Path(output_dir)

    if not model_file.is_file():
        print(f"[错误] 找不到权重文件: {model_file}")
        sys.exit(1)
    if not src.exists():
        print(f"[错误] 找不到输入路径: {src}")
        sys.exit(1)

    selected_device = ("0" if torch.cuda.is_available() else "cpu") if device.lower() == "auto" else device
    out.mkdir(parents=True, exist_ok=True)

    img_exts = {".png", ".jpg", ".jpeg", ".bmp"}
    if src.is_file():
        image_files = [src]
    else:
        image_files = sorted(f for f in src.iterdir() if f.is_file() and f.suffix.lower() in img_exts)

    if not image_files:
        print(f"[错误] 在 {src} 中未找到任何图像。")
        sys.exit(1)

    print("=" * 60)
    print("  YOLO26-Seg 测试集推理（实验十一）")
    print("=" * 60)
    print(f"  权重文件 : {model_file}")
    print(f"  测试图像 : {len(image_files)} 张 ({src})")
    print(f"  输出目录 : {out}")
    print(f"  计算设备 : {selected_device}")
    print("=" * 60 + "\n")

    model = YOLO(str(model_file))
    summary_rows = []

    for img_path in image_files:
        image = read_image_cn(img_path)
        result = model.predict(
            source=image,
            conf=conf,
            imgsz=img_size,
            device=selected_device,
            verbose=False,
        )[0]

        plotted = result.plot()
        save_image_cn(out / f"pred_{img_path.name}", plotted)

        # 生成左右拼接对比图（左：原图，右：分割结果）
        side_by_side = np.hstack([image, plotted])
        save_image_cn(out / f"compare_{img_path.name}", side_by_side)

        boxes = result.boxes
        names = result.names
        det_items = []
        if boxes is not None and len(boxes) > 0:
            for cls_id, score in zip(boxes.cls.tolist(), boxes.conf.tolist()):
                cls_name = names[int(cls_id)]
                det_items.append(f"{cls_name}({score:.2f})")
                summary_rows.append((img_path.name, cls_name, f"{score:.4f}"))
        else:
            summary_rows.append((img_path.name, "NONE", "0.0000"))

        print(f"  {img_path.name:<18} -> 检出 {len(det_items)} 个: {', '.join(det_items) if det_items else '无'}")

    csv_path = out / "predictions_summary.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "class_name", "confidence"])
        writer.writerows(summary_rows)

    print(f"\n推理完成！预测图、对比图与统计表已保存至: {out}")


def main():
    parser = argparse.ArgumentParser(description="YOLO26-Seg 测试集实例分割推理脚本")
    parser.add_argument("--model", type=str, default=str(ROOT / "runs" / "segment" / "train" / "weights" / "best.pt"))
    parser.add_argument("--source", type=str, default=str(ROOT / "dataset" / "test" / "images"))
    parser.add_argument("--output", type=str, default=str(ROOT / "results" / "test_predictions"))
    parser.add_argument("--conf", type=float, default=0.25, help="置信度阈值")
    parser.add_argument("--imgsz", type=int, default=640, help="输入尺寸")
    parser.add_argument("--device", type=str, default="auto", help="设备：auto / 0 / cpu")
    args = parser.parse_args()

    predict_images(
        model_path=args.model,
        source_path=args.source,
        output_dir=args.output,
        conf=args.conf,
        img_size=args.imgsz,
        device=args.device,
    )


if __name__ == "__main__":
    main()
