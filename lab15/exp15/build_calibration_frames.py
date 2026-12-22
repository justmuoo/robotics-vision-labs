import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from batch_points_3d import load_xyz_image


FEATURE_NAMES = {"P_O", "P_A", "P_B"}


def read_feature_points(path):
    groups = defaultdict(dict)
    with path.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            group, name = row["group"], row["point"]
            if name not in FEATURE_NAMES or name in groups[group]:
                raise ValueError(f"{group}：特征点名称无效或重复：{name}")
            if row["status"] != "有效":
                raise ValueError(f"{group}：{name} 的三维坐标无效")

            point = np.array([float(row[axis]) for axis in "XYZ"])
            if not np.isfinite(point).all():
                raise ValueError(f"{group}：{name} 的三维坐标包含非有限值")
            groups[group][name] = point

    if not groups:
        raise ValueError(f"没有读到任何特征点：{path}")
    return groups


def build_camera_from_board(origin, point_a, point_b):
    """把标定板坐标转换为相机坐标。"""
    x_axis = point_a - origin
    x_length = np.linalg.norm(x_axis)
    if x_length == 0:
        raise ValueError("P_O 与 P_A 重合")
    x_axis /= x_length

    y_hint = point_b - origin
    y_axis = y_hint - np.dot(y_hint, x_axis) * x_axis
    y_length = np.linalg.norm(y_axis)
    if y_length <= 1e-6 * np.linalg.norm(y_hint):
        raise ValueError("三个特征点共线或近似共线")
    y_axis /= y_length
    z_axis = np.cross(x_axis, y_axis)

    transform = np.eye(4)
    transform[:3, :3] = np.column_stack((x_axis, y_axis, z_axis))
    transform[:3, 3] = origin
    return transform


def draw_calibration_frame(image, xyz, transform):
    # Recover the projection from the registered XYZ and pixel correspondences.
    v, u = np.nonzero(np.isfinite(xyz).all(axis=2) & (xyz[:, :, 2] > 0))
    camera_points = xyz[v, u]
    normalized = camera_points[:, :2] / camera_points[:, 2, None]
    projection = []
    for direction, pixels in zip(normalized.T, (u, v)):
        design = np.column_stack((direction, np.ones(len(direction))))
        coefficients, _, rank, _ = np.linalg.lstsq(design, pixels, rcond=None)
        if rank != 2 or np.percentile(abs(design @ coefficients - pixels), 95) > 1:
            raise ValueError("点云与图像的投影关系无法可靠拟合")
        projection.append(coefficients)

    origin = transform[:3, 3]
    axis_length = 35.0  # 与点云坐标使用相同单位。
    endpoints = np.vstack((origin, origin + axis_length * transform[:3, :3].T))
    normalized_endpoints = endpoints[:, :2] / endpoints[:, 2, None]
    focal, principal = np.asarray(projection).T
    pixels = np.rint(normalized_endpoints * focal + principal).astype(int)
    start = tuple(pixels[0])
    for label, pixel, color in zip(
        ("X", "Y", "Z"), pixels[1:], ((0, 0, 255), (0, 210, 0), (255, 100, 0))
    ):
        end = tuple(pixel)
        cv2.arrowedLine(image, start, end, color, 3, cv2.LINE_AA, tipLength=0.2)
        location = (end[0] + 8, end[1] - 8)
        cv2.putText(image, label, location, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(image, label, location, cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
    cv2.circle(image, start, 4, (255, 255, 255), -1, cv2.LINE_AA)
    return image


def main():
    folder = Path(__file__).resolve().parent
    groups = read_feature_points(folder / "centers_3d.csv")
    transforms = {}
    output_dir = folder / "output"
    output_dir.mkdir(exist_ok=True)

    for group, points in groups.items():
        if points.keys() != FEATURE_NAMES:
            raise ValueError(f"{group}：缺少特征点 {sorted(FEATURE_NAMES - points.keys())}")
        try:
            transform = build_camera_from_board(points["P_O"], points["P_A"], points["P_B"])
        except ValueError as exc:
            raise ValueError(f"{group}：{exc}") from exc
        transforms[group] = transform.tolist()

        source = folder / "data" / f"{group}.bmp"
        image = cv2.imdecode(np.fromfile(source, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"无法读取图像：{source}")
        height, width = image.shape[:2]
        xyz = load_xyz_image(source.with_suffix(".pcd"), width, height)
        preview = draw_calibration_frame(image, xyz, transform)
        ok, encoded = cv2.imencode(".png", preview)
        if not ok:
            raise RuntimeError(f"坐标系图编码失败：{group}")
        encoded.tofile(output_dir / f"{group}.png")
        print(f"{group}  T_cam_cal =\n{np.array2string(transform, precision=6)}")

    output_path = folder / "T_cam_cal.json"
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(transforms, file, indent=2)
        file.write("\n")
    print(f"已保存 {len(transforms)} 组标定板位姿：{output_path}")


if __name__ == "__main__":
    main()
