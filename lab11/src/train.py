"""
src/train.py
使用 YOLO26-Seg 训练彩色立方体实例分割模型（实验十一 任务 4）。

用法（在 实验十一/src 目录下运行）：
    python train.py --data ../config.yaml --model yolo26n-seg.pt --epochs 100 --batch 16 --imgsz 640
"""

import argparse
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent


def resolve_device(device_arg: str):
    """自动选择可用 GPU，无 GPU 时平滑降级为 CPU。"""
    if device_arg.lower() == "auto":
        return 0 if torch.cuda.is_available() else "cpu"
    return int(device_arg) if device_arg.isdigit() else device_arg


def train_model(
    data_config: str,
    model_weights: str,
    epochs: int = 50,
    batch_size: int = 8,
    img_size: int = 640,
    workers: int | None = None,
    device="auto",
    project: str = str(ROOT / "runs" / "segment"),
    name: str = "train",
):
    selected_device = resolve_device(str(device))
    if workers is None:
        workers = 0 if selected_device == "cpu" else 4

    print("=" * 60)
    print("  YOLO26-Seg 实例分割模型训练（实验十一）")
    print("=" * 60)
    print(f"  数据集配置 : {data_config}")
    print(f"  预训练权重 : {model_weights}")
    print(f"  训练轮数   : {epochs}")
    print(f"  Batch Size : {batch_size}")
    print(f"  输入尺寸   : {img_size}")
    print(f"  计算设备   : {selected_device} (CUDA可用={torch.cuda.is_available()})")
    print(f"  输出目录   : {Path(project) / name}")
    print("=" * 60 + "\n")

    model = YOLO(model_weights)

    results = model.train(
        data=data_config,
        epochs=epochs,
        batch=batch_size,
        imgsz=img_size,
        workers=workers,
        device=selected_device,
        project=project,
        name=name,
        exist_ok=True,
        # 数据增强参数（适合 100 张左右小数据集，提升泛化能力）
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=15.0,
        translate=0.1,
        scale=0.5,
        shear=2.0,
        perspective=0.0,
        flipud=0.0,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.0,
        copy_paste=0.0,
        # 优化器与学习率
        lr0=0.01,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        optimizer="MuSGD",
        # 保存与验证
        save=True,
        save_period=10,
        val=True,
        plots=True,
    )

    out_dir = Path(project) / name
    print("\n" + "=" * 60)
    print("  训练完成！")
    print(f"  最佳权重 : {out_dir / 'weights' / 'best.pt'}")
    print(f"  末轮权重 : {out_dir / 'weights' / 'last.pt'}")
    print("=" * 60)
    return results


def main():
    parser = argparse.ArgumentParser(description="训练 YOLO26-Seg 实例分割模型")
    parser.add_argument("--data", type=str, default=str(ROOT / "config.yaml"), help="config.yaml 路径")
    parser.add_argument("--model", type=str, default="yolo26n-seg.pt", help="预训练权重（推荐 yolo26n-seg.pt 或 yolo26s-seg.pt）")
    parser.add_argument("--epochs", type=int, default=50, help="训练轮数（纯 CPU 建议 30~50 轮，GPU 可用 100 轮）")
    parser.add_argument("--batch", type=int, default=8, help="批量大小（纯 CPU 建议 8，避免内存占用过高）")
    parser.add_argument("--imgsz", type=int, default=640, help="输入图像尺寸（纯 CPU 想更快可设为 416 或 512）")
    parser.add_argument("--workers", type=int, default=None, help="数据加载线程数（默认 CPU 用 0，GPU 用 4）")
    parser.add_argument("--device", type=str, default="auto", help="设备：auto / 0 / cpu")
    parser.add_argument("--project", type=str, default=str(ROOT / "runs" / "segment"), help="结果保存根目录")
    parser.add_argument("--name", type=str, default="train", help="本次训练子目录名")
    args = parser.parse_args()

    train_model(
        data_config=args.data,
        model_weights=args.model,
        epochs=args.epochs,
        batch_size=args.batch,
        img_size=args.imgsz,
        workers=args.workers,
        device=args.device,
        project=args.project,
        name=args.name,
    )


if __name__ == "__main__":
    main()
