"""实验八：配置 Gemini 2L，检查 RGB-D 数据并按需保存一组图像。"""

import argparse
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

COLOR_RESOLUTION = (1280, 720)
DEPTH_RESOLUTION = (1280, 800)
FPS = 30
DEPTH_RANGE_MM = (100, 5000)
INTRINSIC_KEYS = ("fx", "fy", "cx", "cy")


def print_intrinsics(intrinsics, name, resolution):
    width, height = resolution
    if (intrinsics.get("width"), intrinsics.get("height")) != resolution:
        raise RuntimeError(f"未取得 {width}×{height} 的{name}相机内参。")
    print(f"\n{name}相机内参（{width}×{height}，像素）")
    for key in INTRINSIC_KEYS:
        print(f"  {key} = {intrinsics[key]:.6f}")


def colorize_depth(depth_data):
    """Render depth in millimeters with near colors warm and invalid pixels black."""
    import cv2

    valid = np.isfinite(depth_data) & (depth_data > 0)
    indices = np.full(depth_data.shape, 127, dtype=np.uint8)
    if valid.any():
        distances = depth_data[valid]
        near_mm, far_mm = np.percentile(distances, [5, 95])
        if far_mm > near_mm:
            scale = np.clip((far_mm - distances) / (far_mm - near_mm), 0, 1)
            indices[valid] = np.rint(scale * 255).astype(np.uint8)

    depth_vis = cv2.applyColorMap(indices, cv2.COLORMAP_JET)
    depth_vis[~valid] = 0
    return depth_vis


def save_capture(student_id, color_img, depth_data):
    import cv2

    depth_vis = colorize_depth(depth_data)
    output_root = Path(__file__).resolve().parent / "captures"
    output_root.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_dir = output_root / f"Exp08_{student_id}_{timestamp}"
    prefix = f"Exp08_{student_id}"
    color_name = f"{prefix}_Color.png"
    depth_name = f"{prefix}_Depth.npy"
    vis_name = f"{prefix}_DepthVis.png"

    with TemporaryDirectory(dir=output_root) as temporary:
        capture = Path(temporary) / "capture"
        capture.mkdir()
        for name, image in ((color_name, color_img), (vis_name, depth_vis)):
            path = capture / name
            # 通过 NumPy 写入字节，兼容 Windows 上含中文的文件夹路径。
            success, encoded = cv2.imencode(".png", image)
            if not success:
                raise RuntimeError(f"无法编码图像：{name}")
            encoded.tofile(path)
            decoded = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
            if not np.array_equal(decoded, image):
                raise RuntimeError(f"图片回读校验失败：{name}")

        depth_path = capture / depth_name
        np.save(depth_path, depth_data, allow_pickle=False)
        reloaded_depth = np.load(depth_path, allow_pickle=False)
        if reloaded_depth.dtype != depth_data.dtype or not np.array_equal(
            reloaded_depth, depth_data, equal_nan=True
        ):
            raise RuntimeError(f"深度数组回读校验失败：{depth_name}")
        capture.rename(output_dir)

    print(f"\n文件已保存并回读核对：{output_dir}")
    for name, array in ((color_name, color_img), (depth_name, depth_data), (vis_name, depth_vis)):
        height, width = array.shape[:2]
        print(f"  {name}  {width}×{height}  {(output_dir / name).stat().st_size:,} 字节")

    valid_depth = depth_data[np.isfinite(depth_data) & (depth_data > 0)]
    invalid_percent = 100 * (1 - valid_depth.size / depth_data.size)
    print(f"无效深度比例：{invalid_percent:.1f}%")
    if valid_depth.size:
        print(f"有效深度范围：{valid_depth.min():.1f}–{valid_depth.max():.1f} mm")
    else:
        print("本帧没有有效深度，请检查标定板位置并重新采集。")


def run(student_id=None):
    import cv2

    try:
        import pyorbbecsdk as sdk
    except ModuleNotFoundError as exc:
        if exc.name != "pyorbbecsdk":
            raise
        raise SystemExit("当前 Python 缺少 Orbbec SDK。请运行 python -m pip install pyorbbecsdk2。") from None

    from main import OrbbecCamera

    print(f"环境检查通过：Orbbec SDK、NumPy {np.__version__}、OpenCV {cv2.__version__}")
    print("目标流配置：彩色 1280×720（MJPG），原始深度 1280×800（Y16），均为 30 fps。")
    camera = OrbbecCamera(
        color_resolution=COLOR_RESOLUTION,
        depth_resolution=DEPTH_RESOLUTION,
        fps=FPS,
        align_mode="HW",
        enable_sync=True,
        enable_point_cloud=False,
        color_format=sdk.OBFormat.MJPG,
    )
    try:
        info = camera.get_device_info()
        if not info:
            raise RuntimeError("未能读取相机设备信息。")
        print(f"\n设备名称：{info['name']}")
        print(f"序列号：{info['serial_number']}")
        print(f"固件版本：{info['fw_version']}")

        intrinsics = camera.get_camera_intrinsics()
        print_intrinsics(intrinsics.get("color", {}), "彩色", COLOR_RESOLUTION)
        print_intrinsics(intrinsics.get("depth", {}), "原始深度", DEPTH_RESOLUTION)

        print("\n参数设置")
        settings = (
            ("彩色自动曝光开启", camera.set_color_auto_exposure, True),
            ("彩色自动白平衡开启", camera.set_color_auto_white_balance, True),
            ("彩色亮度 50", camera.set_color_brightness, 50),
        )
        incomplete = [label for label, setter, value in settings if not setter(value)]
        near_mm, far_mm = DEPTH_RANGE_MM
        min_applied = camera.set_min_depth(near_mm)
        max_applied = camera.set_max_depth(far_mm)
        software_depth_range = None
        if not (min_applied and max_applied):
            if student_id is None:
                software_depth_range = DEPTH_RANGE_MM
                print(f"任务一改用采集后深度阈值：{near_mm}–{far_mm} mm，超出范围的像素设为 0。")
            else:
                if not min_applied:
                    incomplete.append(f"设备端深度下限 {near_mm} mm")
                if not max_applied:
                    incomplete.append(f"设备端深度上限 {far_mm} mm")
        if camera.active_align_mode != "HW":
            incomplete.append("硬件深度对齐")
        if not camera.frame_sync_enabled:
            incomplete.append("帧同步")

        color_img, depth_data, depth_vis = camera.get_color_depth_data(depth_range_mm=software_depth_range)
        if color_img is None or depth_data is None or depth_vis is None:
            raise RuntimeError("未取得完整帧：需同时得到彩色图、深度数据和叠加图。")

        print(f"\n彩色图（BGR）    shape={color_img.shape}, dtype={color_img.dtype}")
        print(f"深度数据（mm）   shape={depth_data.shape}, dtype={depth_data.dtype}")
        print(f"彩色深度叠加图   shape={depth_vis.shape}, dtype={depth_vis.dtype}")

        width, height = COLOR_RESOLUTION
        if color_img.shape != (height, width, 3) or color_img.dtype != np.uint8:
            raise RuntimeError("彩色图应为 720×1280×3 的 uint8 数组。")
        if depth_data.shape != (height, width) or depth_data.dtype != np.float32:
            raise RuntimeError("对齐后的深度应为 720×1280 的 float32 数组。")
        if depth_vis.shape != color_img.shape or depth_vis.dtype != np.uint8:
            raise RuntimeError("叠加图应与彩色图同尺寸，类型为 uint8。")

        if software_depth_range is not None:
            valid_depth = depth_data[depth_data != 0]
            if not valid_depth.size:
                raise RuntimeError("深度阈值过滤后没有有效像素，请调整相机朝向后重试。")
            if not np.isfinite(valid_depth).all() or valid_depth.min() < near_mm or valid_depth.max() > far_mm:
                raise RuntimeError("深度数据含有超出软件阈值范围的有效像素。")
            print(f"软件过滤后有效像素数：{valid_depth.size:,} / {depth_data.size:,}")
            print(f"软件过滤后有效深度范围：{valid_depth.min():.1f}–{valid_depth.max():.1f} mm")

        extrinsics = camera.get_camera_extrinsics()
        if not extrinsics:
            raise RuntimeError("未能读取深度到彩色相机的外参。")
        rotation = np.asarray(extrinsics["rotation"]).reshape(3, 3)
        translation = np.asarray(extrinsics["translation"]).reshape(3)

        print("\n深度坐标系 → 彩色坐标系")
        print(f"旋转矩阵 R：\n{rotation}")
        print(f"平移向量 t（mm）：{translation}")
        print("\n已取得三个非空对象，数组尺寸与类型符合要求。")
        if incomplete:
            print(f"待确认的设置：{'、'.join(incomplete)}")
        if student_id is not None:
            save_capture(student_id, color_img, depth_data)
        return not incomplete
    finally:
        camera.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="实验八 Gemini 2L 相机测试")
    parser.add_argument("--student-id", metavar="学号", help="同时保存任务二的三份采集文件")
    args = parser.parse_args()
    if args.student_id is not None and not (args.student_id.isascii() and args.student_id.isalnum()):
        parser.error("学号仅支持英文字母和数字。")
    run(args.student_id)
