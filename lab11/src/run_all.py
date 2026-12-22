"""
src/run_all.py
实验十一全流程脚本：依次执行模型训练、验证集评估与测试集推理。
"""

import argparse
import sys
import time
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from predict import predict_images
from train import train_model
from validate import validate_model


def save_metrics_report(metrics, out_file: Path, elapsed_sec: float, args) -> None:
    """将训练耗时与验证集指标汇总保存至文本文件。"""
    out_file.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "================ 实验十一 训练与验证结果汇总 ================",
        f"模型权重 : {args.model}",
        f"训练轮数 : {args.epochs}",
        f"Batch    : {args.batch}",
        f"输入尺寸 : {args.imgsz}",
        f"总耗时   : {elapsed_sec / 60:.1f} 分钟 ({elapsed_sec:.0f} 秒)",
        "",
    ]
    if hasattr(metrics, "box") and metrics.box:
        lines.append("[目标检测 Box]")
        lines.append(f"  mAP@50           : {metrics.box.map50:.4f}")
        lines.append(f"  mAP@50-95        : {metrics.box.map:.4f}")
    if hasattr(metrics, "seg") and metrics.seg:
        lines.append("[实例分割 Mask]")
        lines.append(f"  mAP@50 (mask)    : {metrics.seg.map50:.4f}")
        lines.append(f"  mAP@50-95 (mask) : {metrics.seg.map:.4f}")
    if hasattr(metrics, "results_dict") and metrics.results_dict:
        rd = metrics.results_dict
        lines.append("[Precision / Recall]")
        for key, label in (
            ("metrics/precision(B)", "Precision (box) "),
            ("metrics/recall(B)", "Recall (box)    "),
            ("metrics/precision(M)", "Precision (mask)"),
            ("metrics/recall(M)", "Recall (mask)   "),
        ):
            if key in rd:
                lines.append(f"  {label} : {rd[key]:.4f}")
    out_file.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="实验十一 一键运行：训练 + 验证 + 测试推理")
    parser.add_argument("--model", type=str, default="yolo26n-seg.pt", help="预训练权重")
    parser.add_argument("--epochs", type=int, default=50, help="训练轮数（纯 CPU 推荐 50）")
    parser.add_argument("--batch", type=int, default=8, help="Batch Size（纯 CPU 推荐 8）")
    parser.add_argument("--imgsz", type=int, default=640, help="输入尺寸")
    parser.add_argument("--device", type=str, default="auto", help="设备：auto / 0 / cpu")
    args = parser.parse_args()

    t0 = time.time()
    data_cfg = str(ROOT / "config.yaml")
    project_dir = str(ROOT / "runs" / "segment")
    best_pt = ROOT / "runs" / "segment" / "train" / "weights" / "best.pt"

    print("\n>>> [第 1/3 步] 开始训练 YOLO26-Seg 模型...")
    train_model(
        data_config=data_cfg,
        model_weights=args.model,
        epochs=args.epochs,
        batch_size=args.batch,
        img_size=args.imgsz,
        device=args.device,
        project=project_dir,
        name="train",
    )

    if not best_pt.is_file():
        raise FileNotFoundError(f"训练结束但未找到权重文件: {best_pt}")

    print("\n>>> [第 2/3 步] 开始在验证集上评估最佳模型...")
    metrics = validate_model(
        model_path=str(best_pt),
        data_config=data_cfg,
        split="val",
        batch_size=args.batch,
        img_size=args.imgsz,
        device=args.device,
    )

    print("\n>>> [第 3/3 步] 开始对 12 张测试集图像进行实例分割推理...")
    predict_images(
        model_path=str(best_pt),
        source_path=str(ROOT / "dataset" / "test" / "images"),
        output_dir=str(ROOT / "results" / "test_predictions"),
        img_size=args.imgsz,
        device=args.device,
    )

    elapsed = time.time() - t0
    report_txt = ROOT / "results" / "val_metrics.txt"
    save_metrics_report(metrics, report_txt, elapsed, args)

    print("\n" + "=" * 60)
    print(f"  实验十一 全部三步已完成！总耗时: {elapsed / 60:.1f} 分钟")
    print(f"  1. 训练曲线与权重 : {ROOT / 'runs' / 'segment' / 'train'}")
    print(f"  2. 验证指标汇总表 : {report_txt}")
    print(f"  3. 测试集预测图   : {ROOT / 'results' / 'test_predictions'}")
    print("=" * 60)


if __name__ == "__main__":
    main()
