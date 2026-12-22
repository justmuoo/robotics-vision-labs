"""
实验十二 任务 2：深度图反投影彩色点云重建与 SDK 点云对比。
"""

from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time

import cv2
import numpy as np
import open3d as o3d
from pyorbbecsdk import OBFormat

from camera_utils import OrbbecCamera, frame_to_bgr_image
from task1_camera_params import DEFAULT_YAML, load_camera_params

ROOT = Path(__file__).resolve().parent
RESULT_DIR = ROOT / "results"


def save_png_cn(path: Path, image: np.ndarray) -> None:
    """兼容 Windows 中文路径保存 PNG 图片。"""
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError(f"无法编码图片: {path}")
    encoded.tofile(path)


def save_pcd_cn(path: Path, points: np.ndarray, colors: np.ndarray) -> o3d.geometry.PointCloud:
    """将 Nx3 坐标(mm) 和 Nx3 RGB颜色(0~255) 打包成 Open3D 点云，并兼容中文路径保存为 PCD。"""
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points.astype(np.float64))
    pcd.colors = o3d.utility.Vector3dVector(np.clip(colors, 0, 255).astype(np.float64) / 255.0)

    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as tmp_dir:
        tmp_pcd = Path(tmp_dir) / "cloud.pcd"
        o3d.io.write_point_cloud(str(tmp_pcd), pcd)
        shutil.copyfile(tmp_pcd, path)
    return pcd


def undistort_image(img: np.ndarray, K: np.ndarray, D: np.ndarray) -> np.ndarray:
    """使用 OpenCV 对图像进行镜头畸变校正。"""
    if np.allclose(D, 0):
        return img.copy()
    return cv2.undistort(img, K, D)


def depth_to_pointcloud(
    depth_data: np.ndarray,
    color_img: np.ndarray,
    params: dict,
    min_depth_mm: float = 100.0,
    max_depth_mm: float = 5000.0,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    核心算法：手动将原始深度图 + 彩色图重建为彩色三维点云。

    参数:
        depth_data : 原始深度图 (H_d × W_d)，float32，单位 mm（Gemini 2L 为 800×1280）
        color_img  : 畸变校正后的彩色图 (H_c × W_c × 3)，BGR 格式（Gemini 2L 为 720×1280×3）
        params     : 由 load_camera_params() 读取的字典，含 depth_K, color_K, R, T
    返回:
        points     : N×3 数组，彩色相机坐标系下的 [X, Y, Z] (mm)
        colors     : N×3 数组，对应的 [R, G, B] (0~255)
        stats      : 统计信息字典（总像素数、有效深度点数、最终着色彩点云数等）
    """
    t0 = time.perf_counter()
    depth = np.asarray(depth_data, dtype=float)
    valid = np.isfinite(depth) & (depth > 0) & (depth >= min_depth_mm) & (depth <= max_depth_mm)
    rows, cols = np.nonzero(valid)
    rays = np.stack((cols, rows, np.ones_like(cols)), axis=1) @ np.linalg.inv(params["depth_K"]).T
    cloud = (rays * depth[valid, None]) @ np.asarray(params["R"]).T + np.ravel(params["T"])
    front = cloud[cloud[:, 2] > 0]
    projection = front @ np.asarray(params["color_K"]).T
    x, y = np.rint(projection[:, :2] / projection[:, 2:]).astype(np.int64).T
    h, w = color_img.shape[:2]
    visible = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    rgb = color_img[y[visible], x[visible], ::-1].copy()
    selected = front[visible]
    return selected, rgb, {
        "depth_shape": depth.shape, "total_pixels": depth.size,
        "valid_depth_count": len(rows), "colored_points": len(selected),
        "valid_depth_ratio": len(rows) * 100 / max(1, depth.size),
        "colored_ratio": len(selected) * 100 / max(1, depth.size),
        "elapsed_ms": 1000 * (time.perf_counter() - t0),
    }


def capture_synced_raw_frame(camera: OrbbecCamera):
    """从同一帧同步 FrameSet 中取出未对齐的原始深度图(1280×800)和彩色图(1280×720)。"""
    for _ in range(10):
        frames = camera.pipeline.wait_for_frames(1000)
        if frames is None:
            continue
        color_frame = frames.get_color_frame()
        depth_frame = frames.get_depth_frame()
        if color_frame is None or depth_frame is None:
            continue

        color_img = frame_to_bgr_image(color_frame)
        if color_img is None:
            continue

        w = depth_frame.get_width()
        h = depth_frame.get_height()
        scale = depth_frame.get_depth_scale()
        depth_raw = np.frombuffer(depth_frame.get_data(), dtype=np.uint16).copy().reshape((h, w))
        depth_mm = depth_raw.astype(np.float32) * scale
        return color_img, depth_mm

    raise RuntimeError("连续多次等待同步帧失败，请检查相机 USB3.0 连接。")


def summarize_cloud(name: str, pts: np.ndarray) -> str:
    """生成点云范围与质心统计文本，用于对比手动生成与 SDK 生成的差异。"""
    if len(pts) == 0:
        return f"  {name}: 0 个点（空）"
    mins = pts.min(axis=0)
    maxs = pts.max(axis=0)
    mean = pts.mean(axis=0)
    return (
        f"  {name}:\n"
        f"    有效点数 : {len(pts):,}\n"
        f"    X 范围   : [{mins[0]:.1f}, {maxs[0]:.1f}] mm\n"
        f"    Y 范围   : [{mins[1]:.1f}, {maxs[1]:.1f}] mm\n"
        f"    Z 范围   : [{mins[2]:.1f}, {maxs[2]:.1f}] mm\n"
        f"    点云质心 : ({mean[0]:.2f}, {mean[1]:.2f}, {mean[2]:.2f}) mm"
    )


def main():
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    params = load_camera_params(DEFAULT_YAML)
    print(f"已加载相机参数: {DEFAULT_YAML}")

    devices = OrbbecCamera.list_connected_devices()
    if not devices:
        print("未检测到奥比中光相机，请确认 Gemini 2L 已接入 USB 3.0 接口。")
        return

    # align_mode="NONE" 保留原始 1280×800 深度图用于反投影，enable_point_cloud=True 用于获取 SDK 点云对比
    camera = OrbbecCamera(
        serial_number=devices[0]["serial_number"],
        color_resolution=(1280, 720),
        depth_resolution=(1280, 800),
        fps=30,
        align_mode="NONE",
        enable_sync=True,
        enable_point_cloud=True,
        color_format=OBFormat.MJPG,
    )

    try:
        # 丢弃前几帧让自动曝光稳定
        for _ in range(5):
            camera.pipeline.wait_for_frames(1000)

        # 1. 采集同步的原始彩色图 (1280×720) 与原始深度图 (1280×800)
        color_raw, depth_raw = capture_synced_raw_frame(camera)
        save_png_cn(RESULT_DIR / "raw_color.png", color_raw)
        np.save(RESULT_DIR / "raw_depth.npy", depth_raw, allow_pickle=False)

        # 2. 对彩色图做畸变校正（深度图畸变系数全为 0，保持原值）
        color_undist = undistort_image(color_raw, params["color_K"], params["color_D"])
        depth_undist = undistort_image(depth_raw, params["depth_K"], params["depth_D"])

        # 3. 手动反投影 + 外参变换生成彩色点云
        manual_pts, manual_colors, stats = depth_to_pointcloud(depth_undist, color_undist, params)
        manual_pcd_path = RESULT_DIR / "manual_pointcloud.pcd"
        manual_pcd = save_pcd_cn(manual_pcd_path, manual_pts, manual_colors)

        # 4. 使用 SDK 内置接口生成一份 RGB-D 彩色点云做对比
        t_sdk = time.perf_counter()
        sdk_raw = camera.get_rgbd_point_cloud()
        sdk_ms = (time.perf_counter() - t_sdk) * 1000.0
        sdk_pts = np.empty((0, 3), dtype=np.float64)
        sdk_colors = np.empty((0, 3), dtype=np.float64)
        if sdk_raw is not None and len(sdk_raw) > 0:
            # 过滤 SDK 点云中的零点/超范围无效点
            z_sdk = sdk_raw[:, 2]
            valid_sdk = np.isfinite(z_sdk) & (z_sdk >= 100.0) & (z_sdk <= 5000.0)
            sdk_pts = sdk_raw[valid_sdk, :3]
            sdk_colors = sdk_raw[valid_sdk, 3:6]
            save_pcd_cn(RESULT_DIR / "sdk_pointcloud.pcd", sdk_pts, sdk_colors)

        # 5. 输出并保存点云统计信息
        summary_lines = [
            "================ 实验十二 任务 2：彩色点云三维重建统计 ================",
            f"原始深度图尺寸       : {stats['depth_shape'][1]} × {stats['depth_shape'][0]}（共 {stats['total_pixels']:,} 像素）",
            f"有效深度像素(100~5000mm) : {stats['valid_depth_count']:,} / {stats['total_pixels']:,} ({stats['valid_depth_ratio']:.2f}%)",
            f"落入彩色视野着色点云 : {stats['colored_points']:,} / {stats['total_pixels']:,} ({stats['colored_ratio']:.2f}%)",
            f"手动重建计算耗时     : {stats['elapsed_ms']:.1f} ms",
            f"SDK 接口生成耗时     : {sdk_ms:.1f} ms",
            "",
            "[手动重建点云 vs SDK 生成点云对比]",
            summarize_cloud("手动反投影点云 (manual_pointcloud.pcd)", manual_pts),
            summarize_cloud("SDK 内置点云   (sdk_pointcloud.pcd)", sdk_pts),
            "========================================================================",
        ]
        summary_text = "\n".join(summary_lines)
        print("\n" + summary_text)
        (RESULT_DIR / "task2_summary.txt").write_text(summary_text + "\n", encoding="utf-8")
        print(f"\n点云与统计结果已保存至: {RESULT_DIR}")
    finally:
        camera.close()

    # 6. 用 Open3D 弹出 3D 交互窗口（附带 100 mm 三色坐标轴：红=+X右, 绿=+Y下, 蓝=+Z前）
    print("\n正在打开 Open3D 3D 可视化窗口（鼠标左键旋转、滚轮缩放、中键平移；按 Q 或关闭窗口退出）...")
    coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=100.0, origin=[0.0, 0.0, 0.0])
    lookat = manual_pts.mean(axis=0).tolist() if len(manual_pts) > 0 else [0.0, 0.0, 500.0]
    o3d.visualization.draw_geometries(
        [manual_pcd, coord_frame],
        window_name="实验十二：手动重建 RGB-D 彩色点云（红X / 绿Y / 蓝Z）",
        width=1280,
        height=720,
        lookat=lookat,
        front=[0.0, -0.25, -1.0],
        up=[0.0, -1.0, 0.0],
        zoom=0.65,
    )


if __name__ == "__main__":
    main()
