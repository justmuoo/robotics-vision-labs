"""
离线打开已保存的 PCD 点云进行三维交互旋转查看。
"""

import argparse
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
import open3d as o3d

ROOT = Path(__file__).resolve().parent
DEFAULT_PCD = ROOT / "results" / "manual_pointcloud.pcd"


def load_pcd_cn(path: Path) -> o3d.geometry.PointCloud:
    if not path.is_file():
        raise FileNotFoundError(f"找不到点云文件: {path}")
    with TemporaryDirectory() as tmp_dir:
        tmp_pcd = Path(tmp_dir) / "cloud.pcd"
        shutil.copyfile(path, tmp_pcd)
        return o3d.io.read_point_cloud(str(tmp_pcd))


def main():
    parser = argparse.ArgumentParser(description="三维交互查看 PCD 点云")
    parser.add_argument("pcd", type=Path, nargs="?", default=DEFAULT_PCD, help="点云文件路径")
    args = parser.parse_args()

    pcd = load_pcd_cn(args.pcd)
    pts = np.asarray(pcd.points)
    coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=100.0, origin=[0.0, 0.0, 0.0])

    print(f"已加载点云: {args.pcd} ({len(pts):,} 点)")
    print("操作说明：左键拖拽旋转 | 滚轮缩放 | 中键拖拽平移 | +/- 调整点大小 | Q 退出")
    o3d.visualization.draw_geometries(
        [pcd, coord_frame],
        window_name=f"点云查看器 - {args.pcd.name}",
        width=1280,
        height=720,
        lookat=pts.mean(axis=0).tolist() if len(pts) > 0 else [0.0, 0.0, 800.0],
        front=[0.25, -0.18, -0.95],
        up=[0.0, -1.0, 0.0],
        zoom=0.65,
    )


if __name__ == "__main__":
    main()
