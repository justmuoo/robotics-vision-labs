"""实验九共用的文件路径、图片读写和坐标保存。"""

import csv
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


LAB_FOLDER = Path(__file__).resolve().parent
OUTPUT = LAB_FOLDER / "results"


def create_run_folder(task):
    run_folder = OUTPUT / f"{task}_run_{datetime.now():%Y%m%d_%H%M%S_%f}"
    run_folder.mkdir(parents=True)
    return run_folder


def read_photo(path):
    data = np.fromfile(path, dtype=np.uint8)
    photo = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if photo is None:
        raise ValueError(f"无法读取图片：{path}")
    return photo, cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)


def save_png(path, image):
    # imencode 加 tofile 可在 Windows 下写入含中文的路径。
    success, encoded = cv2.imencode(".png", image)
    if not success:
        raise RuntimeError(f"无法编码图片：{path}")
    encoded.tofile(path)


def save_points(path, header, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def save_grid_results(photo, size, coordinates, source, kind, *, output_folder=OUTPUT):
    points = coordinates.reshape(-1, 2)
    count = size[0] * size[1]
    if len(points) != count:
        raise RuntimeError(f"应有 {count} 个特征点，实际检测到 {len(points)} 个。")

    cv2.drawChessboardCorners(photo, size, coordinates, True)
    stem = output_folder / f"{kind}_{source.stem}"
    save_png(Path(f"{stem}.png"), photo)
    save_points(
        Path(f"{stem}.csv"),
        ("index", "row", "column", "x_px", "y_px"),
        ((index + 1, index // size[0] + 1, index % size[0] + 1, f"{x:.4f}", f"{y:.4f}")
         for index, (x, y) in enumerate(points)),
    )
    print(f"检测到 {len(points)}/{count} 个点，网格为 {size[0]} 列 × {size[1]} 行。")
    print(f"已保存标注图和像素坐标：{stem}.png / .csv")
