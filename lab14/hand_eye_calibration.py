"""
实验十四  眼在手上（Eye-in-Hand）手眼标定

坐标变换链（标定板固定，Base_T_Cal 为常量）：
    Base_T_Cal = Base_T_TCP · TCP_T_Cam · Cam_T_Cal
                 (示教器读取)  (待求 X)    (ArUco + PnP)

程序结构（指导书 7.1 节）：
    模块1  load_camera_intrinsics   读取相机内参
    模块2  kuka_pose_to_transform   KUKA XYZABC -> Base_T_TCP
    模块3  detect_aruco_pose        ArUco 检测 + PnP -> Cam_T_Cal
    模块4  solve_hand_eye           cv2.calibrateHandEye 求解 TCP_T_Cam
    模块5  validate_calibration     精度验证；save_result 保存 YAML
    主函数 main

单位：程序内部长度用 m，显示时换算为 mm；角度用 deg。
"""

import csv
from pathlib import Path

import cv2
import numpy as np
import yaml


# ================================ 参数配置 ================================
LAB_DIR = Path(__file__).resolve().parent
INTRINSICS_FILE = LAB_DIR / "camera_intrinsics.yaml"   # 实验十的相机内参
POSES_FILE = LAB_DIR / "robot_poses.csv"               # 机器人 TCP 位姿记录
IMAGE_DIR = LAB_DIR / "images"                         # aruco_pose_01.png ...
OUTPUT_DIR = LAB_DIR / "hand_eye_results"              # 结果输出目录

ARUCO_DICT_NAME = "DICT_6X6_1000"
ARUCO_ID = 0
MARKER_LENGTH = 0.100                                  # ArUco 码黑框实测边长 (m)

METHODS = {
    "TSAI": cv2.CALIB_HAND_EYE_TSAI,
    "PARK": cv2.CALIB_HAND_EYE_PARK,
    "HORAUD": cv2.CALIB_HAND_EYE_HORAUD,
    "ANDREFF": cv2.CALIB_HAND_EYE_ANDREFF,
    "DANIILIDIS": cv2.CALIB_HAND_EYE_DANIILIDIS,
}

# 验收指标（指导书第九部分）
MIN_POSES = 8
MAX_MEAN_POS_MM = 5.0
MAX_POS_MM = 10.0
MAX_MEAN_ANG_DEG = 2.0

# ArUco 码四个角点在 {Cal} 下的坐标：原点在码中心，顺序 左上、右上、右下、左下
OBJECT_POINTS = MARKER_LENGTH / 2 * np.array(
    [[-1, 1, 0], [1, 1, 0], [1, -1, 0], [-1, -1, 0]], dtype=np.float64)

LINE = "=" * 64


# ================================ 通用工具 ================================
def make_T(R, t):
    """由旋转矩阵 R 和平移 t 组成 4x4 齐次变换矩阵。"""
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.ravel(t)
    return T


def rotation_angle_deg(R):
    """旋转矩阵对应的转角 (deg)，用于衡量两个姿态的差异。"""
    return np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))


def matrix_to_abc(R):
    """旋转矩阵 -> KUKA A, B, C (deg)，即 R = Rz(A)·Ry(B)·Rx(C) 的逆运算。"""
    A = np.arctan2(R[1, 0], R[0, 0])
    B = np.arcsin(np.clip(-R[2, 0], -1, 1))
    C = np.arctan2(R[2, 1], R[2, 2])
    return np.degrees([A, B, C])


def average_transforms(Ts):
    """多个位姿取平均：平移取均值，旋转取均值后用 SVD 投影回旋转矩阵。"""
    U, _, Vt = np.linalg.svd(sum(T[:3, :3] for T in Ts))
    R = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
    return make_T(R, np.mean([T[:3, 3] for T in Ts], axis=0))


def read_image(path):
    """用 np.fromfile + imdecode 读图：上级目录含中文时 cv2.imread 会失败。"""
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)


def write_image(path, image):
    cv2.imencode(Path(path).suffix, image)[1].tofile(str(path))


# ========================== 模块1：读取相机内参 ==========================
def load_camera_intrinsics(path):
    """返回内参矩阵 K (3x3)、畸变系数 dist、标定分辨率 (宽, 高)。"""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    K = np.array(data["camera_matrix"]["data"], dtype=np.float64)
    dist = np.array(data["distortion_coefficients"]["data"], dtype=np.float64)
    return K, dist, (data["image_width"], data["image_height"])


# ===================== 模块2：机器人位姿 -> 齐次变换 =====================
def kuka_pose_to_transform(X, Y, Z, A, B, C):
    """KUKA TCP 位姿 (mm, deg) -> Base_T_TCP。ABC 为 Z-Y-X 欧拉角：R = Rz(A)·Ry(B)·Rx(C)。"""
    a, b, c = np.radians([A, B, C])
    Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    Ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(c), -np.sin(c)], [0, np.sin(c), np.cos(c)]])
    return make_T(Rz @ Ry @ Rx, np.array([X, Y, Z]) / 1000.0)


def load_robot_poses(path):
    """读取位姿 CSV，返回 [(编号, 图像文件名, Base_T_TCP), ...]。"""
    keys = ("x_mm", "y_mm", "z_mm", "a_deg", "b_deg", "c_deg")
    with open(path, encoding="utf-8-sig", newline="") as f:
        return [(int(r["id"]), r["image"], kuka_pose_to_transform(*(float(r[k]) for k in keys)))
                for r in csv.DictReader(f)]


# ======================= 模块3：ArUco 检测与位姿估计 =======================
def detect_aruco_pose(image, K, dist):
    """
    检测 ID=ARUCO_ID 的 ArUco 码，用 PnP 求标定板相对相机的位姿。
    返回 (corners, rvec, tvec)，满足 P_cam = R(rvec)·P_cal + tvec；未检测到返回 None。
    注：OpenCV 4.7+ 已移除 estimatePoseSingleMarkers，这里用等价的 solvePnP(IPPE_SQUARE)。
    """
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX      # 亚像素角点
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, ARUCO_DICT_NAME))
    corners, ids, _ = cv2.aruco.ArucoDetector(dictionary, params).detectMarkers(
        cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
    if ids is None or ARUCO_ID not in ids:
        return None

    pixels = corners[list(ids.ravel()).index(ARUCO_ID)].reshape(4, 2).astype(np.float64)
    ok, rvec, tvec = cv2.solvePnP(OBJECT_POINTS, pixels, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if not ok:
        return None
    rvec, tvec = cv2.solvePnPRefineLM(OBJECT_POINTS, pixels, K, dist, rvec, tvec)
    return pixels, rvec, tvec


# ========================== 模块4：手眼标定求解 ==========================
def solve_hand_eye(robot_T, camera_T, method=cv2.CALIB_HAND_EYE_TSAI):
    """
    OpenCV 命名对应：gripper2base = Base_T_TCP，target2cam = Cam_T_Cal，
    输出 cam2gripper = TCP_T_Cam。
    """
    R, t = cv2.calibrateHandEye(
        [T[:3, :3] for T in robot_T], [T[:3, 3] for T in robot_T],
        [T[:3, :3] for T in camera_T], [T[:3, 3] for T in camera_T],
        method=method)
    return make_T(R, t)


# ========================= 模块5：结果验证与保存 =========================
def validate_calibration(T_tcp_cam, robot_T, camera_T, corners, K, dist):
    """
    1) 每组算 Base_T_Cal,i = Base_T_TCP,i · X · Cam_T_Cal,i，取平均作为标定板位姿
    2) 预测 Cam_T_Cal = (Base_T_TCP,i · X)^-1 · Base_T_Cal，与视觉实测比较
    返回：位置误差数组 (mm)、角度误差数组 (deg)、角点重投影 RMS (px)
    """
    T_base_cal = average_transforms([Tb @ T_tcp_cam @ Tc for Tb, Tc in zip(robot_T, camera_T)])
    pos, ang, sq = [], [], []
    for T_base_tcp, T_meas, pixels in zip(robot_T, camera_T, corners):
        T_pred = np.linalg.inv(T_base_tcp @ T_tcp_cam) @ T_base_cal
        pos.append(1000 * np.linalg.norm(T_pred[:3, 3] - T_meas[:3, 3]))
        ang.append(rotation_angle_deg(T_pred[:3, :3].T @ T_meas[:3, :3]))
        projected, _ = cv2.projectPoints(OBJECT_POINTS, cv2.Rodrigues(T_pred[:3, :3])[0],
                                         T_pred[:3, 3], K, dist)
        sq.extend(np.sum((projected.reshape(-1, 2) - pixels) ** 2, axis=1))
    return np.array(pos), np.array(ang), float(np.sqrt(np.mean(sq)))


def save_result(path, T, method, pose_count, pos, ang, passed):
    """保存标定结果，后续实验读取 T_tcp_cam 即可。"""
    t = T[:3, 3] * 1000
    abc = matrix_to_abc(T[:3, :3])
    matrix = "\n".join("  - [" + ", ".join(f"{v:11.8f}" for v in row) + "]" for row in T)
    Path(path).write_text(f"""\
# 实验十四 眼在手上手眼标定结果
# 用法：Base_T_Obj = Base_T_TCP · T_tcp_cam · Cam_T_Obj

T_tcp_cam:            # 相机坐标系 -> TCP 坐标系，平移单位 m
{matrix}

translation_mm: [{t[0]:.3f}, {t[1]:.3f}, {t[2]:.3f}]
euler_abc_deg: [{abc[0]:.3f}, {abc[1]:.3f}, {abc[2]:.3f}]    # KUKA Z-Y-X

method: {method}
pose_count: {pose_count}
mean_position_error_mm: {pos.mean():.2f}
max_position_error_mm: {pos.max():.2f}
mean_angle_error_deg: {ang.mean():.2f}
passed: {str(passed).lower()}
""", encoding="utf-8")


# ================================ 主函数 ================================
def main():
    K, dist, image_size = load_camera_intrinsics(INTRINSICS_FILE)
    poses = load_robot_poses(POSES_FILE)
    detection_dir = OUTPUT_DIR / "aruco_detections"
    detection_dir.mkdir(parents=True, exist_ok=True)

    print(LINE)
    print("  实验十四  眼在手上手眼标定")
    print(LINE)
    print("[1] 数据读取")
    print(f"    相机内参    {image_size[0]} x {image_size[1]}")
    print(f"    机器人位姿  {len(poses)} 组")
    print(f"    ArUco 码    {ARUCO_DICT_NAME} / ID {ARUCO_ID} / 边长 {MARKER_LENGTH * 1000:g} mm")

    # ---- ArUco 检测：得到每组的 Cam_T_Cal，并保存可视化图 ----
    ids, robot_T, camera_T, corners, failed = [], [], [], [], []
    for pose_id, image_name, T_base_tcp in poses:
        image = read_image(IMAGE_DIR / image_name)
        if image is None or image.shape[1::-1] != image_size:
            raise ValueError(f"图像无法读取或分辨率与内参不一致：{image_name}")
        detection = detect_aruco_pose(image, K, dist)
        if detection is None:
            failed.append(pose_id)
            continue
        pixels, rvec, tvec = detection
        ids.append(pose_id)
        robot_T.append(T_base_tcp)
        camera_T.append(make_T(cv2.Rodrigues(rvec)[0], tvec))
        corners.append(pixels)

        cv2.aruco.drawDetectedMarkers(image, [pixels.reshape(1, 4, 2).astype(np.float32)],
                                      np.array([[ARUCO_ID]]))
        cv2.drawFrameAxes(image, K, dist, rvec, tvec, MARKER_LENGTH / 2, 6)
        write_image(detection_dir / f"aruco_pose_{pose_id:02d}.jpg", image)

    print(f"\n[2] ArUco 检测  {len(ids)}/{len(poses)} 成功"
          + (f"，失败位姿 {failed}" if failed else ""))
    if len(ids) < 3:
        raise ValueError("有效位姿少于 3 组，无法求解 AX = XB")

    # ---- 多种方法求解并验证，选重投影误差最小者 ----
    results = {}
    for name, method in METHODS.items():
        try:
            T = solve_hand_eye(robot_T, camera_T, method)
        except cv2.error:
            continue
        results[name] = (T, *validate_calibration(T, robot_T, camera_T, corners, K, dist))
    if not results:
        raise ValueError("所有求解方法均失败")
    best = min(results, key=lambda n: results[n][3])
    T, pos, ang, _ = results[best]

    print("\n[3] 求解方法对比（位置 mm / 角度 deg / 重投影 px）")
    print("    方法        位置均值  位置最大  角度均值  角度最大    重投影")
    print("    " + "-" * 60)
    for name, (_, p, a, rep) in results.items():
        mark = "  <- 采用" if name == best else ""
        print(f"    {name:<12}{p.mean():>8.2f}{p.max():>10.2f}"
              f"{a.mean():>10.2f}{a.max():>10.2f}{rep:>10.1f}{mark}")

    print(f"\n[4] 逐组误差（{best}）")
    print("      位姿  位置误差(mm)  角度误差(deg)")
    for i, p, a in zip(ids, pos, ang):
        print(f"    {i:>6}{p:>14.2f}{a:>15.2f}")

    t = T[:3, 3] * 1000
    A, B, C = matrix_to_abc(T[:3, :3])
    print(f"\n[5] 标定结果 T_tcp_cam（平移单位 m）")
    for row in T:
        print("    [" + "".join(f"{v:>11.6f}" for v in row) + " ]")
    print(f"    平移 (mm)   X = {t[0]:8.2f}   Y = {t[1]:8.2f}   Z = {t[2]:8.2f}")
    print(f"    姿态 (deg)  A = {A:8.2f}   B = {B:8.2f}   C = {C:8.2f}")

    checks = [
        ("有效位姿数", f"{len(ids)}", f"≥ {MIN_POSES}", len(ids) >= MIN_POSES),
        ("检测成功率", f"{len(ids)}/{len(poses)}", "100%", not failed),
        ("平均位置误差", f"{pos.mean():.2f} mm", f"≤ {MAX_MEAN_POS_MM:g} mm", pos.mean() <= MAX_MEAN_POS_MM),
        ("最大位置误差", f"{pos.max():.2f} mm", f"≤ {MAX_POS_MM:g} mm", pos.max() <= MAX_POS_MM),
        ("平均角度误差", f"{ang.mean():.2f} deg", f"≤ {MAX_MEAN_ANG_DEG:g} deg", ang.mean() <= MAX_MEAN_ANG_DEG),
    ]
    print("\n[6] 精度验收")
    for name, value, require, ok in checks:
        print(f"    {'√' if ok else '×'}  {name}{'  ' * (7 - len(name))}{value:<12}要求 {require}")
    passed = all(ok for *_, ok in checks)

    result_file = OUTPUT_DIR / "hand_eye_calibration.yaml"
    save_result(result_file, T, best, len(ids), pos, ang, passed)

    print(LINE)
    print(f"  结论：{'标定达标' if passed else '标定未达标'}（采用 {best} 方法）")
    print(f"  结果文件：{result_file.relative_to(LAB_DIR).as_posix()}")
    print(f"  检测图像：{detection_dir.relative_to(LAB_DIR).as_posix()}/")
    print(LINE)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, cv2.error) as exc:
        raise SystemExit(f"标定失败：{exc}") from None
