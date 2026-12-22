"""
src/dataset_split.py
自动将 raw_data 下的图像与 YOLO-Seg 标注按 7:2:1 划分为 train / val / test 三个子集。

用法（在 实验十一/src 目录下运行）：
    python dataset_split.py --source ../raw_data --output ../dataset --ratios 0.7 0.2 0.1
"""

import argparse
import random
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def split_dataset(
    source_dir: str | Path,
    output_dir: str | Path,
    train_ratio: float = 0.7,
    val_ratio: float = 0.2,
    test_ratio: float = 0.1,
    seed: int = 42,
):
    """只向空目录写入，先核对图像与标注是否一一对应。"""
    base, dest = Path(source_dir), Path(output_dir)
    weights = (train_ratio, val_ratio, test_ratio)
    if not all(0 <= x <= 1 for x in weights) or abs(sum(weights) - 1) > 1e-6:
        raise ValueError("划分比例必须非负，且三项之和为 1")
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError(f"请指定空的输出目录，保留已有数据 {dest}")
    records = sorted(p for p in (base / "images").iterdir()
                     if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
    if not records or len({p.stem for p in records}) != len(records):
        raise ValueError("缺少图片或存在同名图片")
    labels = {p: base / "labels" / (p.stem + ".txt") for p in records}
    for label in labels.values():
        if not label.is_file():
            raise FileNotFoundError(label)
    random.Random(seed).shuffle(records)
    a = int(len(records) * train_ratio)
    b = a + int(len(records) * val_ratio)
    groups = dict(train=records[:a], val=records[a:b], test=records[b:])
    for name, samples in groups.items():
        folder = dest / name
        for kind in ("images", "labels"):
            (folder / kind).mkdir(parents=True, exist_ok=True)
        for image in samples:
            shutil.copyfile(image, folder / "images" / image.name)
            shutil.copyfile(labels[image], folder / "labels" / labels[image].name)
        print(f"{name}: {len(samples)}")
    return groups


def main():
    parser = argparse.ArgumentParser(description="将 YOLO-Seg 数据集划分为 train / val / test")
    parser.add_argument("--source", type=str, default=str(ROOT / "raw_data"), help="原始数据目录（含 images/ 和 labels/）")
    parser.add_argument("--output", type=str, default=str(ROOT / "dataset"), help="划分后输出目录")
    parser.add_argument("--ratios", type=float, nargs=3, default=[0.7, 0.2, 0.1], help="train val test 比例")
    parser.add_argument("--seed", type=int, default=42, help="随机种子（保证可复现）")
    args = parser.parse_args()

    split_dataset(
        source_dir=args.source,
        output_dir=args.output,
        train_ratio=args.ratios[0],
        val_ratio=args.ratios[1],
        test_ratio=args.ratios[2],
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
