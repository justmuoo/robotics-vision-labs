"""实验九任务 4：从点云提取棋盘格板面。"""

from argparse import Namespace
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np

from exp09_common import LAB_FOLDER, OUTPUT, create_run_folder


CLOUD_FILE = LAB_FOLDER / "board.pcd"
INPUT_UNIT = "mm"
DISTANCE_THRESHOLD_MM = 0.5
RANSAC_ITERATIONS = 1000


def plane(args, *, output_folder=None):
    try:
        import open3d as o3d
    except ModuleNotFoundError as error:
        if error.name != "open3d":
            raise
        raise ValueError("请用运行此脚本的 Python 安装 Open3D：python -m pip install open3d==0.20.0") from None

    if args.cloud.suffix.lower() not in {".ply", ".pcd"}:
        raise ValueError("点云文件需为 .ply 或 .pcd。")
    if not np.isfinite(args.threshold_mm) or args.threshold_mm <= 0 or args.iterations < 1:
        raise ValueError("距离阈值和迭代次数都必须大于 0。")

    # 在 Windows 上，以 ASCII 临时文件名交给 Open3D，避免中文路径兼容问题。
    with TemporaryDirectory() as temporary:
        staged = Path(temporary) / f"cloud{args.cloud.suffix.lower()}"
        shutil.copyfile(args.cloud, staged)
        cloud = o3d.io.read_point_cloud(str(staged), remove_nan_points=True, remove_infinite_points=True)
    if len(cloud.points) < 3:
        raise ValueError("点云读取失败，或者有效点少于 3 个。")
    if args.unit == "mm":
        cloud.scale(0.001, center=(0, 0, 0))

    # Open3D 使用点云坐标的单位，这里把毫米阈值也换成米。
    threshold = args.threshold_mm / 1000
    model, inliers = cloud.segment_plane(
        distance_threshold=threshold, ransac_n=3, num_iterations=args.iterations
    )
    if len(inliers) < 3:
        raise ValueError("未找到有效平面，请检查点云单位与距离阈值。")
    # model 是方程的四个系数，inliers 是被判为板面的点的索引。
    a, b, c, d = model
    text = (
        f"平面方程：{a:.8f}x {b:+.8f}y {c:+.8f}z {d:+.8f} = 0\n"
        f"方程坐标单位：m。输入点云单位：{args.unit}。\n"
        f"点到平面阈值：{args.threshold_mm:g} mm。RANSAC 采样点数：3，"
        f"最大迭代次数：{args.iterations}。\n"
        f"内点数：{len(inliers)} / {len(cloud.points)}。\n"
    )
    folder = OUTPUT if output_folder is None else output_folder
    stem = folder / f"plane_{args.cloud.stem}"
    plot_plane(np.asarray(cloud.points), inliers, Path(f"{stem}.png"))
    Path(f"{stem}.txt").write_text(text, encoding="utf-8")
    print(text)
    print(f"已保存分割图和平面方程：{stem}.png / .txt")


def plot_plane(points, inliers, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FormatStrFormatter, LinearLocator, MaxNLocator

    mask = np.zeros(len(points), dtype=bool)
    mask[inliers] = True
    rng = np.random.default_rng(9)
    fig = plt.figure(figsize=(11.2, 5.7), layout="constrained")
    grid = fig.add_gridspec(1, 2, width_ratios=(1.25, 1))
    spatial = fig.add_subplot(grid[0], projection="3d", computed_zorder=False)
    top = fig.add_subplot(grid[1])
    for selected, color, name, size in (
        (mask, "#13679a", "Plane inliers", 2),
        (~mask, "#cf4328", "Outliers", 12),
    ):
        xyz = points[selected]
        if len(xyz):
            count = len(xyz)
            if count > 25000:
                xyz = xyz[rng.choice(count, size=25000, replace=False)]
            spatial.scatter(*xyz.T, s=size, c=color, depthshade=False, linewidths=0)
            top.scatter(*xyz[:, :2].T, s=size, c=color, label=f"{name} ({count:,})", linewidths=0)

    extent = np.maximum(np.ptp(points, axis=0), 0.01)
    extent[2] = max(extent[2], 0.30 * max(extent[:2]))
    spatial.set(xlabel="X (m)", ylabel="Y (m)", zlabel="Z (m)", title="3D view")
    spatial.set_box_aspect(extent)
    spatial.xaxis.set_major_locator(MaxNLocator(5))
    spatial.yaxis.set_major_locator(MaxNLocator(5))
    spatial.zaxis.set_major_locator(LinearLocator(3))
    spatial.zaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    spatial.view_init(elev=27, azim=-63)
    top.set(xlabel="X (m)", ylabel="Y (m)", title="Top view")
    top.set_aspect("equal", adjustable="box")
    top.xaxis.set_major_locator(MaxNLocator(5))
    top.yaxis.set_major_locator(MaxNLocator(5))
    top.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncols=2, frameon=False, fontsize=9)
    fig.suptitle("RANSAC plane segmentation")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    args = Namespace(
        cloud=CLOUD_FILE,
        unit=INPUT_UNIT,
        threshold_mm=DISTANCE_THRESHOLD_MM,
        iterations=RANSAC_ITERATIONS,
    )
    plane(args, output_folder=create_run_folder("plane"))


if __name__ == "__main__":
    main()
