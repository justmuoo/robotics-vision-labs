"""
src/validate.py
在验证集或测试集上评估训练好的 YOLO26-Seg 模型指标（实验十一 任务 5）。

用法（在 实验十一/src 目录下运行）：
    python validate.py --model ../runs/segment/train/weights/best.pt --data ../config.yaml
"""

import argparse
import sys
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent


def resolve_device(device_arg: str):
    if device_arg.lower() == "auto":
        return "0" if torch.cuda.is_available() else "cpu"
    return device_arg


def validate_model(
    model_path: str,
    data_config: str,
    split: str = "val",
    batch_size: int = 16,
    img_size: int = 640,
    conf: float = 0.25,
    iou: float = 0.6,
    device: str = "auto",
    augment: bool = False,
    half: bool = False,
):
    if not Path(model_path).is_file():
        print(f"[错误] 找不到权重文件: {model_path}")
        sys.exit(1)
    if not Path(data_config).is_file():
        print(f"[错误] 找不到配置文件: {data_config}")
        sys.exit(1)

    selected_device = resolve_device(device)
    workers = 0 if selected_device == "cpu" else 4
    print("=" * 60)
    print("  YOLO26-Seg 模型验证评估（实验十一）")
    print("=" * 60)
    print(f"  权重文件 : {model_path}")
    print(f"  数据集   : {data_config} (split={split})")
    print(f"  计算设备 : {selected_device}")
    print("=" * 60 + "\n")

    model = YOLO(model_path)
    metrics = model.val(
        data=data_config,
        split=split,
        batch=batch_size,
        imgsz=img_size,
        workers=workers,
        conf=conf,
        iou=iou,
        device=selected_device,
        project=str(ROOT / "runs" / "segment"),
        name=f"val_{split}",
        exist_ok=True,
        save=True,
        plots=True,
        augment=augment,
        half=half,
    )

    print("\n" + "=" * 60)
    print("  验证结果汇总")
    print("=" * 60)
    if hasattr(metrics, "box") and metrics.box:
        print("\n[目标检测 Box 指标]")
        print(f"  mAP@50           : {metrics.box.map50:.4f}")
        print(f"  mAP@50-95        : {metrics.box.map:.4f}")
    if hasattr(metrics, "seg") and metrics.seg:
        print("\n[实例分割 Mask 指标]")
        print(f"  mAP@50 (mask)    : {metrics.seg.map50:.4f}")
        print(f"  mAP@50-95 (mask) : {metrics.seg.map:.4f}")
    if hasattr(metrics, "results_dict") and metrics.results_dict:
        rd = metrics.results_dict
        print("\n[精确率 Precision / 召回率 Recall]")
        if "metrics/precision(B)" in rd:
            print(f"  Precision (box)  : {rd['metrics/precision(B)']:.4f}")
        if "metrics/recall(B)" in rd:
            print(f"  Recall (box)     : {rd['metrics/recall(B)']:.4f}")
        if "metrics/precision(M)" in rd:
            print(f"  Precision (mask) : {rd['metrics/precision(M)']:.4f}")
        if "metrics/recall(M)" in rd:
            print(f"  Recall (mask)    : {rd['metrics/recall(M)']:.4f}")
    print("=" * 60)
    return metrics


def main():
    parser = argparse.ArgumentParser(description="验证 YOLO26-Seg 模型性能")
    parser.add_argument("--model", type=str, default=str(ROOT / "runs" / "segment" / "train" / "weights" / "best.pt"))
    parser.add_argument("--data", type=str, default=str(ROOT / "config.yaml"))
    parser.add_argument("--split", type=str, default="val", choices=["val", "test"], help="评估哪个子集")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.6)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--half", action="store_true")
    args = parser.parse_args()

    validate_model(
        model_path=args.model,
        data_config=args.data,
        split=args.split,
        batch_size=args.batch,
        img_size=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        augment=args.augment,
        half=args.half,
    )


if __name__ == "__main__":
    main()
