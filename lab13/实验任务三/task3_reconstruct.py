"""实验十三 任务三：多视角点云拼接与后处理。

流程（按实验指导书）：
    坐标变换到转台坐标系 → 合并 → 统计滤波 → 直通滤波 → 体素降采样
每一步保存一个点云文件到「处理结果」文件夹，最后用 Open3D 显示最终点云。

运行：python task3_reconstruct.py
"""
from contextlib import chdir
from pathlib import Path

import numpy as np
import open3d as o3d
import yaml

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parent / "实验任务二"                              # 各视角点云
CALIB_FILE = HERE.parent / "实验任务一" / "calibration_result.yaml"  # 任务一标定结果
OUT_DIR = HERE / "处理结果"

# 各视角点云文件及其转台角度（相对首帧，绕转台 +Z 轴逆时针为正）
VIEWS = [(f"view_{angle:03d}.pcd", angle) for angle in range(0, 360, 60)]

# 后处理参数（单位 mm）
NB_NEIGHBORS, STD_RATIO = 20, 2.0           # 统计滤波：邻域点数、标准差倍数
BOX_MIN = (-100.0, -100.0, -37.4)           # 直通滤波范围：Z 下限略高于转台台面（约 -38 mm）
BOX_MAX = (100.0, 100.0, 90.0)
VOXEL_SIZE = 0.5                            # 体素边长


# Windows 版 Open3D 不支持中文路径，因此先进入目录，再用英文文件名读写
def load_pcd(folder, name):
    with chdir(folder):
        return o3d.io.read_point_cloud(name, remove_nan_points=True, remove_infinite_points=True)


def save_pcd(pcd, name):
    with chdir(OUT_DIR):
        o3d.io.write_point_cloud(name, pcd)
    print(f"  已保存 {name:<28} 点数 {len(pcd.points):>9,}")


def rot_z(angle_deg):
    """绕 Z 轴旋转的 4×4 齐次矩阵。"""
    a = np.deg2rad(angle_deg)
    T = np.eye(4)
    T[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    return T


def main():
    OUT_DIR.mkdir(exist_ok=True)

    # 1. 读取标定结果：p_table = T_table_from_camera · p_camera
    with open(CALIB_FILE, encoding="utf-8-sig") as f:
        T_table_cam = np.array(yaml.safe_load(f)["T_table_from_camera"], dtype=float)

    # 2. 坐标变换并合并：先从相机系变换到转台系，再绕 Z 轴转回 -θ，统一到 0° 位置
    merged = o3d.geometry.PointCloud()
    for name, angle in VIEWS:
        pcd = load_pcd(DATA_DIR, name)
        pcd.transform(rot_z(-angle) @ T_table_cam)
        print(f"  {angle:3d}°  {name}  点数 {len(pcd.points):,}")
        merged += pcd
    print("后处理：")
    save_pcd(merged, "1_merged.pcd")

    # 3. 统计滤波：去除离群点
    stat, _ = merged.remove_statistical_outlier(nb_neighbors=NB_NEIGHBORS, std_ratio=STD_RATIO)
    save_pcd(stat, "2_statistical.pcd")

    # 4. 直通滤波：只保留工件所在的长方体范围，去除转台台面和背景
    box = o3d.geometry.AxisAlignedBoundingBox(BOX_MIN, BOX_MAX)
    cropped = stat.crop(box)
    save_pcd(cropped, "3_passthrough.pcd")

    # 5. 体素降采样：统一点云密度，作为最终重建结果
    final = cropped.voxel_down_sample(VOXEL_SIZE)
    save_pcd(final, "final_reconstruction.pcd")

    # 6. 可视化最终结果，检查拼接质量（点云无颜色信息，Open3D 会按高度 Z 自动着色）
    o3d.visualization.draw_geometries([final],
                                      window_name="Task 3 - final reconstruction")


if __name__ == "__main__":
    main()
