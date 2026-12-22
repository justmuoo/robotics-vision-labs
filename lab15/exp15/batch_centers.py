import csv
from pathlib import Path

import cv2
import numpy as np


data_dir = Path(__file__).resolve().parent / "data"

# 原图尺寸 1920 × 1200。坐标依次为左、上、右、下。
x_min, y_min, x_max, y_max = 540, 230, 1200, 1010

rows_2d = []

for group in range(1, 10):
    image_path = data_dir / f"15-{group}.bmp"
    gray = cv2.imdecode(
        np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE
    )
    if gray is None:
        raise ValueError(f"无法读取图像：{image_path}")

    roi = gray[y_min:y_max, x_min:x_max]
    candidates = []
    # 暗圆点用低阈值补齐，较高的阈值有助于把粘连的亮区分开。
    for threshold in (75, 45, 115, 155):
        _, binary = cv2.threshold(roi, threshold, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(
            binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
            offset=(x_min, y_min),
        )
        for contour in contours:
            area = cv2.contourArea(contour)
            if len(contour) < 5 or not 150 <= area <= 5000:
                continue

            x, y, width, height = cv2.boundingRect(contour)
            if x == x_min or y == y_min or x + width == x_max or y + height == y_max:
                continue

            center, axes, _ = cv2.fitEllipse(contour)
            short_axis, long_axis = sorted(axes)
            if long_axis == 0 or short_axis / long_axis < 0.25:
                continue
            ellipse_area = np.pi * short_axis * long_axis / 4
            if not 0.80 <= area / ellipse_area <= 1.20:
                continue

            # 同一个白点可能在多个阈值下出现，只保留一条轮廓。
            if any(
                cv2.pointPolygonTest(previous, center, False) >= 0
                or cv2.pointPolygonTest(contour, previous_center, False) >= 0
                for previous, previous_center in candidates
            ):
                continue
            candidates.append((contour, center))

    grid_indices = set()

    if len(candidates) >= 20:
        points = np.asarray(
            [center for _, center in candidates], dtype=np.float32
        )
        found, ordered = cv2.findCirclesGrid(
            points.reshape(-1, 1, 2),
            (4, 5),
            cv2.CALIB_CB_ASYMMETRIC_GRID | cv2.CALIB_CB_CLUSTERING,
            None,
            cv2.CirclesGridFinderParameters(),
        )

        if not found:
            for min_solidity in (0.97, 0.95, 0.90):
                filtered = []
                for contour, center in candidates:
                    hull_area = cv2.contourArea(cv2.convexHull(contour))
                    if hull_area > 0 and cv2.contourArea(contour) / hull_area >= min_solidity:
                        filtered.append(center)

                if len(filtered) < 20:
                    continue

                filtered_points = np.asarray(filtered, dtype=np.float32)
                found, ordered = cv2.findCirclesGrid(
                    filtered_points.reshape(-1, 1, 2),
                    (4, 5),
                    cv2.CALIB_CB_ASYMMETRIC_GRID | cv2.CALIB_CB_CLUSTERING,
                    None,
                    cv2.CirclesGridFinderParameters(),
                )
                if found:
                    print(f"{image_path.name}：轮廓筛选后识别成功，候选 {len(filtered)} 个")
                    break

        if found:
            # 把识别出的阵列圆心对应回各自的候选轮廓。
            for center in ordered.reshape(-1, 2):
                distances = np.linalg.norm(points - center, axis=1)
                grid_indices.add(int(np.argmin(distances)))

            grid = ordered.reshape(5, 4, 2)
            # 左侧的交错点位于端点连线内侧，据此统一列方向。
            edge = grid[4, 0] - grid[0, 0]
            stagger = grid[1, 0] - grid[0, 0]
            across = grid[0, 3] - grid[0, 0]
            if np.linalg.det([edge, stagger]) * np.linalg.det([edge, across]) < 0:
                grid = grid[:, ::-1]

            # 标定板正面在图像中的右向与下向应具有相同的朝向约定。
            across = grid[0, 3] - grid[0, 0]
            down = grid[4, 0] - grid[0, 0]
            if np.linalg.det([across, down]) < 0:
                grid = grid[::-1]

            p_o, p_a, p_b = grid[4, 0], grid[4, 3], grid[0, 0]
            for name, (u, v) in (("P_O", p_o), ("P_A", p_a), ("P_B", p_b)):
                print(f"{image_path.name} {name}: u={u:.2f}, v={v:.2f}")
                rows_2d.append([
                    image_path.stem, name, float(u), float(v),
                    gray.shape[1], gray.shape[0],
                ])

    print(f"{image_path.name}：归入阵列的轮廓 {len(grid_indices)} 个")

with (data_dir.parent / "centers_2d.csv").open(
    "w", newline="", encoding="utf-8-sig"
) as file:
    writer = csv.writer(file)
    writer.writerow(["group", "point", "u", "v", "width", "height"])
    writer.writerows(rows_2d)
