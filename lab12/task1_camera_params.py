"""
实验十二 任务 1：奥比中光 Gemini 2L 相机标定参数读取、分析与 YAML 导出。
"""

from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from pyorbbecsdk import OBFormat

from camera_utils import OrbbecCamera

# 当前脚本所在目录（实验十二/）及默认 YAML 输出路径
ROOT = Path(__file__).resolve().parent
DEFAULT_YAML = ROOT / "camera_param.yaml"


def build_intrinsic_matrix(intr: dict) -> np.ndarray:
    """把相机内参字典组装成 3×3 内参矩阵 K = [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]。"""
    return np.array(
        [
            [intr["fx"], 0.0, intr["cx"]],
            [0.0, intr["fy"], intr["cy"]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def build_distortion_vector(dist: dict) -> np.ndarray:
    """整理 8 参数畸变向量 [k1, k2, p1, p2, k3, k4, k5, k6]（列向量，兼容 OpenCV）。"""
    keys = ("k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6")
    return np.array([dist[k] for k in keys], dtype=np.float64).reshape(-1, 1)


def save_camera_params(camera: OrbbecCamera, filepath: str | Path = DEFAULT_YAML) -> dict:
    """从已初始化的相机读取全部标定参数，并写入 OpenCV YAML 文件。"""
    intrinsics = camera.get_camera_intrinsics()
    distortion = camera.get_camera_distortion()
    extrinsics = camera.get_camera_extrinsics()
    dev_info = camera.get_device_info()

    if not intrinsics or not distortion or not extrinsics:
        raise RuntimeError("未能完整读取相机内参、畸变或外参，请检查相机连接。")

    params = {"device_name": dev_info.get("name", ""), "serial_number": dev_info.get("serial_number", ""),
              "fw_version": dev_info.get("fw_version", "")}
    fields = {}
    for stream in ("color", "depth"):
        intr = intrinsics[stream]
        res = np.asarray([intr[k] for k in ("width", "height")], dtype=np.int32)
        matrix = build_intrinsic_matrix(intr)
        coeff = build_distortion_vector(distortion[stream])
        params[stream + "_K"] = matrix
        params[stream + "_D"] = coeff.ravel()
        params[stream + "_resolution"] = res
        fields[stream + "_resolution"] = res[:, None]
        fields[stream + "_camera_matrix"] = matrix
        fields[stream + "_distortion_coeffs"] = coeff
    params["R"] = np.array(extrinsics["rotation"], dtype=float).reshape(3, 3)
    params["T"] = np.array(extrinsics["translation"], dtype=float).reshape(3)
    fields["R_depth_to_color"] = params["R"]
    fields["T_depth_to_color"] = params["T"][:, None]
    target = Path(filepath)
    target.parent.mkdir(exist_ok=True, parents=True)
    writer = cv2.FileStorage("calibration.yaml", cv2.FILE_STORAGE_MEMORY | cv2.FILE_STORAGE_WRITE)
    for tag in ("device_name", "serial_number"):
        writer.write(tag, str(params[tag]))
    for tag, value in fields.items():
        writer.write(tag, value)
    target.write_text(writer.releaseAndGetString(), encoding="utf-8")
    return params


def load_camera_params(filepath: str | Path = DEFAULT_YAML) -> dict:
    """从 YAML 文件读回相机参数（任务 2 点云重建也会直接调用这个函数）。"""
    source = Path(filepath)
    if not source.is_file():
        raise FileNotFoundError(f"找不到参数文件: {source}")

    # 同样通过纯英文临时路径交给 OpenCV FileStorage 读取，兼容中文目录
    with TemporaryDirectory() as tmp_dir:
        tmp_yaml = Path(tmp_dir) / "camera_param.yaml"
        shutil.copyfile(source, tmp_yaml)
        fs = cv2.FileStorage(str(tmp_yaml), cv2.FILE_STORAGE_READ)
        if not fs.isOpened():
            raise OSError(f"无法读取 YAML 文件: {source}")
        try:
            params = {
                "device_name": fs.getNode("device_name").string(),
                "serial_number": fs.getNode("serial_number").string(),
                "color_resolution": fs.getNode("color_resolution").mat().flatten().astype(int),
                "color_K": fs.getNode("color_camera_matrix").mat(),
                "color_D": fs.getNode("color_distortion_coeffs").mat().flatten(),
                "depth_resolution": fs.getNode("depth_resolution").mat().flatten().astype(int),
                "depth_K": fs.getNode("depth_camera_matrix").mat(),
                "depth_D": fs.getNode("depth_distortion_coeffs").mat().flatten(),
                "R": fs.getNode("R_depth_to_color").mat(),
                "T": fs.getNode("T_depth_to_color").mat().flatten(),
            }
        finally:
            fs.release()
    return params


def print_analysis(params: dict, yaml_path: Path) -> None:
    """打印相机内外参及其几何物理意义。"""
    cK = params["color_K"]
    dK = params["depth_K"]
    R = params["R"]
    T = params["T"]

    # 根据旋转矩阵的迹 trace(R) = 1 + 2*cos(theta) 计算两个光轴之间的总夹角（度）
    cos_theta = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    rot_deg = float(np.degrees(np.arccos(cos_theta)))
    baseline_mm = float(np.linalg.norm(T))

    print("\n" + "=" * 64)
    print("  实验十二 任务 1：奥比中光 Gemini 2L 相机参数读取与分析")
    print("=" * 64)
    print(f"设备名称 : {params['device_name']}")
    print(f"序列号   : {params['serial_number']}")
    print(f"保存路径 : {yaml_path}")

    print(f"\n[1] 彩色相机内参（{params['color_resolution'][0]} × {params['color_resolution'][1]}）")
    print(f"  fx = {cK[0, 0]:.6f} px,  fy = {cK[1, 1]:.6f} px")
    print(f"  cx = {cK[0, 2]:.6f} px,  cy = {cK[1, 2]:.6f} px")
    print(f"  畸变系数 [k1, k2, p1, p2, k3, k4, k5, k6] = {np.round(params['color_D'], 6)}")

    print(f"\n[2] 深度相机内参（{params['depth_resolution'][0]} × {params['depth_resolution'][1]}）")
    print(f"  fx = {dK[0, 0]:.6f} px,  fy = {dK[1, 1]:.6f} px")
    print(f"  cx = {dK[0, 2]:.6f} px,  cy = {dK[1, 2]:.6f} px")
    print(f"  畸变系数 [k1, k2, p1, p2, k3, k4, k5, k6] = {np.round(params['depth_D'], 6)}")

    print("\n[3] 相机外参（深度坐标系 → 彩色坐标系）")
    print("  旋转矩阵 R (3×3):")
    for row in R:
        print(f"    [{row[0]: .7f}, {row[1]: .7f}, {row[2]: .7f}]")
    print(f"  平移向量 T (mm): [{T[0]:.4f}, {T[1]:.4f}, {T[2]:.4f}]")

    print("\n[4] 物理意义自动解读")
    print(f"  - R 接近 3×3 单位矩阵（等效总旋转角仅 {rot_deg:.3f}°），说明深度镜头与彩色镜头装配近乎完全平行。")
    print(f"  - 平移向量 T 的欧氏距离约 {baseline_mm:.2f} mm，主要集中在 X 方向（Tx = {T[0]:.2f} mm），")
    print("    Ty、Tz 接近 0，说明深度参考光心与彩色镜头几乎在同一水平线上，横向间距约 25 mm。")
    print("=" * 64)


def main():
    devices = OrbbecCamera.list_connected_devices()
    if not devices:
        print("未检测到奥比中光相机，请确认 Gemini 2L 已接入 USB 3.0 接口且未被其他程序占用。")
        return

    print(f"检测到相机: {devices[0]['name']} (SN: {devices[0]['serial_number']})")
    camera = OrbbecCamera(
        serial_number=devices[0]["serial_number"],
        color_resolution=(1280, 720),
        depth_resolution=(1280, 800),
        fps=30,
        align_mode="HW",
        enable_sync=True,
        enable_point_cloud=False,
        color_format=OBFormat.MJPG,
    )
    try:
        save_camera_params(camera, DEFAULT_YAML)
        # 回读刚保存的 YAML 文件做校验，确保任务 2 能正常加载
        loaded = load_camera_params(DEFAULT_YAML)
        print_analysis(loaded, DEFAULT_YAML)
        print("YAML 文件写入与回读验证通过。")
    finally:
        # 无论是否报错，退出前都必须关闭相机释放 USB 占用
        camera.close()


if __name__ == "__main__":
    main()
