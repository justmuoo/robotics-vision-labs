"""实验十三 任务一：相机-转台标定（单组倾斜平板，转台 0°/30°/60°）"""
from contextlib import chdir
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
FRAMES = ["plate1_0deg", "plate1_30deg", "plate1_60deg"]   # 每帧有同名 .pcd 和 .bmp


def fit_plane(name):
    """用棋盘格截取平板点云，RANSAC 拟合平面，返回 [a, b, c, d]（单位法向，c > 0）。"""
    with chdir(HERE):  # Open3D 在 Windows 上不支持中文路径
        pcd = o3d.io.read_point_cloud(name + ".pcd", remove_nan_points=False)
        gray = cv2.imread(name + ".bmp", cv2.IMREAD_GRAYSCALE)
    xyz = np.asarray(pcd.points).reshape(*gray.shape, 3)   # 有序点云，与灰度图逐像素对应

    found, corners = cv2.findChessboardCornersSB(gray, (11, 8))
    assert found, f"{name}.bmp 未识别到棋盘格"
    mask = np.zeros(gray.shape, np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(corners.astype(np.int32)), 1)
    points = xyz[mask > 0]
    points = points[np.isfinite(points).all(axis=1)]

    o3d.utility.random.seed(0)
    board = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    plane, _ = board.segment_plane(distance_threshold=1.0, ransac_n=3, num_iterations=1000)
    plane = np.array(plane) / np.linalg.norm(plane[:3])
    return plane if plane[2] > 0 else -plane


def main():
    planes = np.array([fit_plane(name) for name in FRAMES])
    N, d = planes[:, :3], planes[:, 3]

    # 损失函数：P 到各平面的距离 a·x + b·y + c·z + d，LM 求使其最小的 P（轴上一点）
    P = least_squares(lambda p: N @ p + d, np.zeros(3), method="lm").x

    # 转轴方向：法向绕轴转动时 n·u 不变，故 u ⊥ (n1 - n0) 且 u ⊥ (n2 - n0)
    u = np.cross(N[1] - N[0], N[2] - N[0])
    u /= np.linalg.norm(u)
    if u @ P > 0:          # 取指向相机（台面上方）的方向
        u = -u

    # 转台坐标系：原点 P，Z = u，X 取相机 X 轴在垂轴平面上的投影，Y = Z × X
    x = np.array([1.0, 0, 0]) - u[0] * u
    x /= np.linalg.norm(x)
    T_pos_cam = np.eye(4)                                    # P_cam = T_pos_cam · P_pos
    T_pos_cam[:3] = np.column_stack([x, np.cross(u, x), u, P])
    T_cam_pos = np.linalg.inv(T_pos_cam)                     # P_pos = T_cam_pos · P_cam

    np.set_printoptions(precision=6, suppress=True)
    print("平面 [a b c d]:\n", planes)
    print("轴上点 P:", P)
    print("转轴方向 u:", u)
    print("T_pos_cam:\n", T_pos_cam)
    print("T_cam_pos:\n", T_cam_pos)

    rows = lambda T: "".join(f"  - [{', '.join(f'{v:.9f}' for v in r)}]\n" for r in T)
    (HERE / "calibration_result.yaml").write_text(
        f"T_camera_from_table:\n{rows(T_pos_cam)}T_table_from_camera:\n{rows(T_cam_pos)}", encoding="utf-8")


if __name__ == "__main__":
    main()
