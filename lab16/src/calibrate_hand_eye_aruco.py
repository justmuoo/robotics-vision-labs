"""眼在手外高精度手眼标定脚本（利用夹爪上的 ArUco 标记 + RGB-D + 示教位姿联合优化）。"""

from __future__ import annotations

import argparse
import csv
import os
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from calibrate_hand_eye_points import solve_rigid_transform_kabsch

ROOT = Path(__file__).resolve().parent.parent

# ==================== 1. 常量与单组样本数据结构 ====================

# 单位边长正方形 ArUco 标记的 4 个角点局部坐标（乘以实际边长 L 即为物理坐标）
BOARD = np.array([[-0.5, 0.5, 0.0], [0.5, 0.5, 0.0], [0.5, -0.5, 0.0], [-0.5, -0.5, 0.0]])
POSE_FIELDS = ("x_mm", "y_mm", "z_mm", "rx_deg", "ry_deg", "rz_deg")
ERROR_FIELDS = ("center_mm", "corner_rmse_mm", "reprojection_rmse_px")


@dataclass
class Sample:
    """保存单组采集数据提取出的像素角点与三维角点。"""

    pose_id: int
    pixels: np.ndarray               # ArUco 4 个角点的二维像素坐标 (4×2)
    depth_corners: np.ndarray        # 由深度平面求交得到的 4 个三维角点 (4×3, mm)
    point_cloud_corners: np.ndarray  # 由 PLY 点云求交得到的 4 个三维角点（用于一致性核验）
    depth_plane_rmse_mm: float       # 标记内部深度拟合平面的均方根残差 (mm)


# ==================== 2. 相机投影与单帧 ArUco 三维角点提取 ====================

def load_camera_parameters(path: Path) -> tuple[np.ndarray, tuple[int, int]]:
    """读取实验十二导出的彩色相机内参矩阵 K 和分辨率 (高, 宽)。"""
    storage = cv2.FileStorage(path.read_text(encoding="utf-8-sig"), cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY)
    matrix = storage.getNode("color_camera_matrix").mat()
    width, height = storage.getNode("color_resolution").mat().ravel()
    storage.release()
    return matrix, (int(height), int(width))


def camera_rays(pixels: np.ndarray, camera: np.ndarray) -> np.ndarray:
    """将像素坐标 (u, v) 转换为相机光心射出的归一化方向射线 [(u-cx)/fx, (v-cy)/fy, 1]。"""
    xy = (pixels - camera[:2, 2]) / camera.diagonal()[:2]
    return np.concatenate((xy, np.ones_like(xy[..., :1])), axis=-1)


def project(points: np.ndarray, camera: np.ndarray) -> np.ndarray:
    """将相机系三维点 (X, Y, Z) 按针孔模型投影回二维像素坐标 (u, v)。"""
    return points[..., :2] / points[..., 2:] * camera.diagonal()[:2] + camera[:2, 2]


def infer_corners(points: np.ndarray, rays: np.ndarray) -> tuple[np.ndarray, float]:
    """
    通过“内部点拟合平面 + 射线求交”计算精确三维角点。
    为什么不直接读四个角点的深度？因为角点位于黑白边缘，深度相机在边缘处噪声大、易缺失；
    用标记内部平整区域的数百个点拟合平面后再与 4 条角点射线求交，精度高得多。
    """
    inliers = np.ones(len(points), dtype=bool)
    for _ in range(5):
        center = points[inliers].mean(axis=0)
        # SVD 最小奇异值对应的右奇异向量即平面法向量
        normal = np.linalg.svd(points[inliers] - center, full_matrices=False)[2][-1]
        distance = (points - center) @ normal
        sigma = 1.4826 * np.median(np.abs(distance - np.median(distance)))
        inliers = np.abs(distance) < 3.0 * max(0.4, sigma)
    scale = (center @ normal) / (rays @ normal)
    return rays * scale[:, None], float(np.sqrt(np.mean(distance[inliers] ** 2)))


def load_sample(folder: Path, pose_id: int, detector: cv2.aruco.ArucoDetector,
                camera: np.ndarray, size: tuple[int, int]) -> Sample:
    """读取第 pose_id 组彩图、深度图与 PLY，输出该组 ArUco 的二维与三维角点。"""
    prefix = f"pose_{pose_id:02}"
    rgb = cv2.imread(str(folder / f"{prefix}_Color.png"), cv2.IMREAD_COLOR)
    depth = np.load(folder / f"{prefix}_Depth.npy", allow_pickle=False)
    if rgb is None or rgb.shape[:2] != size or depth.shape != size:
        raise ValueError(f"{prefix} 彩图、深度或内参分辨率不一致")

    # 1. 检测彩图中的唯一 ArUco ID 0，提取亚像素级 4 个角点
    found_corners, ids, _ = detector.detectMarkers(cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY))
    matches = np.flatnonzero(ids.ravel() == 0) if ids is not None else []
    if len(matches) != 1:
        raise ValueError(f"{prefix} 应当检测到唯一的 ArUco ID 0")
    corners = found_corners[matches[0]][0].astype(np.float64)

    # 2. 构造标记内部掩膜并向内腐蚀，仅保留远离边界的干净深度点反投影成 3D 点
    mask = cv2.fillConvexPoly(np.zeros(size, dtype=np.uint8), np.round(corners).astype(np.int32), 1)
    mask = cv2.erode(mask, np.ones((27, 27), dtype=np.uint8))
    v, u = np.where(mask[::3, ::3])
    v, u = 3 * v, 3 * u
    z = depth[v, u]
    valid = np.isfinite(z) & (z > 0)
    depth_points = camera_rays(np.column_stack([u[valid], v[valid]]), camera) * z[valid, None]

    # 3. 同步读取 PLY 点云并校验像素索引与彩色内参完全一致（交叉验证数据无误）
    with (folder / f"{prefix}_PointCloud.ply").open("rb") as stream:
        for line in stream:
            if line.strip() == b"end_header":
                break
        cloud = np.loadtxt(stream, usecols=(0, 1, 2))
    if len(cloud) * 5 != depth.size:
        raise ValueError(f"{prefix} 的点云数量与采样方式不一致")
    row, col = np.divmod(np.arange(len(cloud)) * 5, size[1])
    valid_cloud = np.isfinite(cloud).all(axis=1) & (cloud[:, 2] > 0)
    projected = project(cloud[valid_cloud], camera)
    if not np.allclose(projected, np.column_stack([col[valid_cloud], row[valid_cloud]]), atol=0.001, rtol=0):
        raise ValueError(f"{prefix} 的点云投影与彩色内参不一致")

    cloud_points = cloud[valid_cloud & (mask[row, col] > 0)]
    if min(len(depth_points), len(cloud_points)) < 30:
        raise ValueError(f"{prefix} 的标记区域有效深度点不足")

    # 4. 分别用深度图内部点和 PLY 内部点拟合平面求交，得到精确三维角点
    rays = camera_rays(corners, camera)
    depth_corners, plane_rmse = infer_corners(depth_points, rays)
    cloud_corners, _ = infer_corners(cloud_points, rays)
    return Sample(pose_id, corners, depth_corners, cloud_corners, plane_rmse)


# ==================== 3. 手眼标定联合求解与精度评估 ====================

def initial_guess(base_rotation: np.ndarray, base_translation: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """
    构建非线性优化的初值（13 维未知参数）：
      parameters[0:3]  -> 相机相对基座的旋转向量 (R_base_cam)
      parameters[3:6]  -> 相机原点在基座系下的位置 (t_base_cam)
      parameters[6:9]  -> 标记相对夹爪 TCP 的旋转向量 (R_tcp_marker)
      parameters[9:12] -> 标记中心在夹爪 TCP 系下的偏置 (t_tcp_marker)
      parameters[12]   -> ArUco 标记实际物理边长 (mm)
    思路：利用两两运动满足闭环等式 T_base_tcp * T_tcp_marker = T_base_cam * T_cam_marker，
    先对齐所有相对旋转轴解出旋转初值，再列线性最小二乘方程解出平移初值。
    """
    marker_rotation = np.array([solve_rigid_transform_kabsch(BOARD, pts)[:3, :3] for pts in corners])
    i, j = np.array(list(combinations(range(len(corners)), 2))).T
    base_motion = base_rotation[j] @ base_rotation[i].transpose(0, 2, 1)
    cam_motion = marker_rotation[j] @ marker_rotation[i].transpose(0, 2, 1)
    base_vectors = Rotation.from_matrix(base_motion).as_rotvec()
    cam_vectors = Rotation.from_matrix(cam_motion).as_rotvec()
    if np.linalg.matrix_rank(base_vectors, tol=1e-4) < 2:
        raise ValueError("机器人姿态需绕至少两条不同方向的轴变化")

    base_cam, _ = Rotation.align_vectors(base_vectors, cam_vectors)
    tcp_marker = Rotation.from_matrix(base_rotation.transpose(0, 2, 1) @ base_cam.as_matrix() @ marker_rotation).mean()
    design = np.concatenate([np.broadcast_to(np.eye(3), base_rotation.shape), -base_rotation], axis=-1)
    rhs = base_translation - base_cam.apply(corners.mean(axis=1))
    translation, _, rank, _ = np.linalg.lstsq(design.reshape(-1, 6), rhs.ravel(), rcond=None)
    if rank < 6:
        raise ValueError("机器人位姿分布不足，无法区分相机与标记的平移量")
    return np.r_[base_cam.as_rotvec(), translation[:3], tcp_marker.as_rotvec(), translation[3:], 100.0]


def predict(parameters: np.ndarray, base_rotation: np.ndarray, base_translation: np.ndarray) -> np.ndarray:
    """正向几何链路：标记局部角点 -> 变到 TCP 系 -> 变到机器人基座系 -> 变到相机系。"""
    base_cam = Rotation.from_rotvec(parameters[:3]).as_matrix()
    tcp_marker = Rotation.from_rotvec(parameters[6:9])
    tcp_points = tcp_marker.apply(BOARD * parameters[12]) + parameters[9:12]
    base_points = tcp_points @ base_rotation.transpose(0, 2, 1) + base_translation[:, None]
    return (base_points - parameters[3:6]) @ base_cam


def solve(base_rotation: np.ndarray, base_translation: np.ndarray, pixels: np.ndarray,
          reference: np.ndarray, camera: np.ndarray) -> np.ndarray:
    """非线性最小二乘精优化：同时最小化像素重投影误差和三维深度误差，并采用 soft_l1 抗异常点。"""
    def residual(parameters: np.ndarray) -> np.ndarray:
        predicted = predict(parameters, base_rotation, base_translation)
        pixel_error = project(predicted, camera) - pixels
        z_error = predicted[..., 2] - reference[..., 2]
        return np.r_[pixel_error.ravel(), z_error.ravel() / 2.0]

    init = initial_guess(base_rotation, base_translation, reference)
    solution = least_squares(residual, init, x_scale="jac", loss="soft_l1", f_scale=2.0, max_nfev=300)
    if not solution.success or solution.x[12] <= 0:
        raise RuntimeError(f"手眼矩阵拟合失败：{solution.message}")
    return solution.x


def measure(predicted: np.ndarray, reference: np.ndarray, pixels: np.ndarray, camera: np.ndarray) -> np.ndarray:
    """统计每组样本的 3 项指标：[标记中心三维误差 mm, 四角点均方根误差 mm, 重投影像素误差 px]。"""
    delta = predicted - reference
    center = np.linalg.norm(delta.mean(axis=1), axis=1)
    corners = np.sqrt(np.mean(np.sum(delta ** 2, axis=-1), axis=1))
    reprojection = np.sqrt(np.mean(np.sum((project(predicted, camera) - pixels) ** 2, axis=-1), axis=1))
    return np.column_stack((center, corners, reprojection))


def rms(values: np.ndarray) -> np.ndarray:
    return np.sqrt(np.mean(values ** 2, axis=0))


def write_yaml(path: Path, parameters: np.ndarray, fit: np.ndarray, loo: np.ndarray, pose_ids: list[int]) -> None:
    """把最优 4×4 手眼矩阵 T_base_cam 与拟合/留一误差统计写入 YAML 文件。"""
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_rotvec(parameters[:3]).as_matrix()
    matrix[:3, 3] = parameters[3:6]
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "calibrated": False,
        "unit": "mm",
        "note": "九组 ArUco RGB-D 数据已完成离线标定。现场确认示教器基座坐标系并验证抓取点后再启用真机。",
        "T_base_cam": matrix.round(10).tolist(),
        "calibration": {
            "method": "eye-to-hand ArUco RGB-D joint pose fit",
            "pose_ids": pose_ids,
            "marker_side_estimate_mm": round(float(parameters[12]), 4),
            "marker_center_in_tcp_mm": parameters[9:12].round(4).tolist(),
            "fit_rmse": dict(zip(ERROR_FIELDS, rms(fit).round(4).tolist())),
            "leave_one_out_rmse": dict(zip(ERROR_FIELDS, rms(loo).round(4).tolist())),
            "leave_one_out_max": dict(zip(ERROR_FIELDS, loo.max(axis=0).round(4).tolist())),
        },
    }
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")


# ==================== 4. 主入口：读数据 -> 求解 -> 留一验证 -> 导出 ====================

def main() -> None:
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description="Lab16 ArUco RGB-D 眼在手外标定")
    parser.add_argument("--data", type=Path, default=Path("calib_data"))
    parser.add_argument("--camera", type=Path, default=ROOT.parent / "lab12" / "camera_param.yaml")
    parser.add_argument("--output", type=Path, default=Path("results/hand_eye_recomputed.yaml"))
    parser.add_argument("--metrics", type=Path, default=Path("results/hand_eye_errors.csv"))
    args = parser.parse_args()

    # ---------- 第 1 步：读入 9 组示教器位姿与相机内参 ----------
    with (args.data / "robot_poses.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    pose_ids = [int(row["pose_id"]) for row in rows]
    if len(pose_ids) < 5 or len(pose_ids) != len(set(pose_ids)):
        raise ValueError("至少需要 5 组互不重复的示教位姿以进行逐组留一验证")

    poses = np.array([[float(row[key]) for key in POSE_FIELDS] for row in rows])
    camera, size = load_camera_parameters(args.camera)

    # ---------- 第 2 步：逐组提取 ArUco 像素角点与三维角点 ----------
    det_cfg = cv2.aruco.DetectorParameters()
    det_cfg.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_1000), det_cfg)
    samples = [load_sample(args.data, pid, detector, camera, size) for pid in pose_ids]

    pixels = np.array([s.pixels for s in samples])
    reference = np.array([s.depth_corners for s in samples])
    cloud_reference = np.array([s.point_cloud_corners for s in samples])

    # ---------- 第 3 步：全量 9 组联合求解最优手眼矩阵 ----------
    # 节卡示教器 Rx, Ry, Rz 采用外旋 XYZ 约定，对应 R = Rz(RZ) @ Ry(RY) @ Rx(RX)
    rotations = Rotation.from_euler("xyz", poses[:, 3:], degrees=True).as_matrix()
    translations = poses[:, :3]
    params = solve(rotations, translations, pixels, reference, camera)
    errors = measure(predict(params, rotations, translations), reference, pixels, camera)

    # ---------- 第 4 步：逐组留一交叉验证（检验对未见位姿的真实泛化精度） ----------
    holdout = []
    for i in range(len(samples)):
        keep = np.arange(len(samples)) != i
        params_i = solve(rotations[keep], translations[keep], pixels[keep], reference[keep], camera)
        predicted_i = predict(params_i, rotations[i:i + 1], translations[i:i + 1])
        holdout.append(measure(predicted_i, reference[i:i + 1], pixels[i:i + 1], camera)[0])
    holdout = np.array(holdout)

    # ---------- 第 5 步：与 PLY 点云求解交叉核对，并保存矩阵与误差 CSV ----------
    cloud_delta = np.linalg.norm((cloud_reference - reference).mean(axis=1), axis=1)
    cloud_params = solve(rotations, translations, pixels, cloud_reference, camera)

    print(f"有效组数 {len(samples)}/{len(rows)}，ArUco 边长估计 {params[12]:.2f} mm")
    print(f"拟合 RMSE [中心 mm, 角点 mm, 重投影 px]：{rms(errors).round(4)}")
    print(f"留一 RMSE [中心 mm, 角点 mm, 重投影 px]：{rms(holdout).round(4)}")
    print(f"留一最大 [中心 mm, 角点 RMS mm, 重投影 RMS px]：{holdout.max(axis=0).round(4)}")
    print(f"PLY 与深度图的标记中心最大差异：{cloud_delta.max():.4f} mm")
    print(f"改用 PLY 后，两次求解的相机平移差：{np.linalg.norm(cloud_params[3:6] - params[3:6]):.4f} mm")

    args.metrics.parent.mkdir(parents=True, exist_ok=True)
    with args.metrics.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "pose_id", "cam_center_x_mm", "cam_center_y_mm", "cam_center_z_mm",
            "depth_plane_rmse_mm", "ply_center_delta_mm",
            *[f"fit_{name}" for name in ERROR_FIELDS],
            *[f"loo_{name}" for name in ERROR_FIELDS],
        ])
        for i, sample in enumerate(samples):
            values = [*reference[i].mean(axis=0), sample.depth_plane_rmse_mm, cloud_delta[i], *errors[i], *holdout[i]]
            writer.writerow([sample.pose_id, *[f"{v:.4f}" for v in values]])

    write_yaml(args.output, params, errors, holdout, pose_ids)
    print(f"矩阵：{args.output}\n逐组误差：{args.metrics}")


if __name__ == "__main__":
    main()
