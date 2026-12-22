import json
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
import yaml


def read_poses(path):
    with path.open(encoding="utf-8") as file:
        poses = {group: np.asarray(value, dtype=float) for group, value in json.load(file).items()}
    for group, pose in poses.items():
        if pose.shape != (4, 4) or not np.isfinite(pose).all():
            raise ValueError(f"{path.name} {group}：位姿矩阵无效")
        rotation = pose[:3, :3]
        if (not np.allclose(pose[3], [0, 0, 0, 1])
                or not np.allclose(rotation.T @ rotation, np.eye(3))
                or not np.isclose(np.linalg.det(rotation), 1)):
            raise ValueError(f"{path.name} {group}：齐次变换或旋转矩阵无效")
    return poses


def rotation_error_deg(rotation):
    return float(np.degrees(np.arccos(np.clip((np.trace(rotation) - 1) / 2, -1, 1))))


def solve_eye_to_hand(robot_poses, camera_poses):
    # Robot relative motion is G_j @ inv(G_i), so OpenCV receives inv(G_i).
    # The result maps camera coordinates into the stationary robot base.
    base_to_flange = [np.linalg.inv(pose) for pose in robot_poses]
    motions = []
    for i, j in combinations(range(len(robot_poses)), 2):
        d = robot_poses[j] @ base_to_flange[i]
        e = camera_poses[j] @ np.linalg.inv(camera_poses[i])
        # Match the informative-motion filter of OpenCV's Tsai solver.
        norms = [2 * np.sin(np.radians(rotation_error_deg(p[:3, :3])) / 2) for p in (d, e)]
        if all(0.3 <= value <= 1.7 for value in norms):
            motions.append(d[:3, :3] - np.eye(3))
    if len(motions) < 2 or np.linalg.matrix_rank(np.vstack(motions)) < 3:
        raise ValueError("有效相对旋转不足，无法确定手眼变换")

    rotation, translation = cv2.calibrateHandEye(
        [pose[:3, :3] for pose in base_to_flange],
        [pose[:3, 3] for pose in base_to_flange],
        [pose[:3, :3] for pose in camera_poses],
        [pose[:3, 3] for pose in camera_poses],
        method=cv2.CALIB_HAND_EYE_TSAI,
    )
    result = np.eye(4)
    result[:3, :3] = rotation
    result[:3, 3] = translation.ravel()
    if not np.isfinite(result).all() or not np.isclose(np.linalg.det(rotation), 1):
        raise ValueError("手眼求解返回了无效变换")
    return result, len(motions)


def evaluate_board_consistency(groups, robot_poses, camera_poses, transform):
    # Each reconstructed flange-from-board pose should represent the same mount.
    mounts = np.stack([
        np.linalg.inv(robot) @ transform @ camera
        for robot, camera in zip(robot_poses, camera_poses)
    ])
    center = mounts[:, :3, 3].mean(axis=0)
    u, _, vt = np.linalg.svd(mounts[:, :3, :3].mean(axis=0))
    mean_rotation = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
    samples = {
        group: {
            "position_mm": float(np.linalg.norm(pose[:3, 3] - center)),
            "rotation_deg": rotation_error_deg(mean_rotation.T @ pose[:3, :3]),
        }
        for group, pose in zip(groups, mounts)
    }
    return {
        "reference": "mean reconstructed board pose in flange coordinates",
        "per_group": samples,
        **{
            metric: {
                "mean": float(np.mean([sample[metric] for sample in samples.values()])),
                "max": max(sample[metric] for sample in samples.values()),
            }
            for metric in ("position_mm", "rotation_deg")
        },
    }


def main():
    folder = Path(__file__).resolve().parent
    robot = read_poses(folder / "T_rob_fla.json")
    camera = read_poses(folder / "T_cam_cal.json")
    if robot.keys() != camera.keys() or len(robot) < 3:
        raise ValueError("两套位姿必须按相同组号配对，且至少包含三组")

    groups = list(robot)
    robot_poses = [robot[group] for group in groups]
    camera_poses = [camera[group] for group in groups]
    transform, pair_count = solve_eye_to_hand(robot_poses, camera_poses)
    validation = evaluate_board_consistency(groups, robot_poses, camera_poses, transform)
    output = {
        "method": "Tsai-Lenz (OpenCV), eye-to-hand",
        "robot_model": "KUKA KR 4 R600 nominal kinematics",
        "transform_direction": "camera coordinates to robot base coordinates",
        "translation_unit": "mm",
        "camera_input_scale": "point cloud coordinates treated as millimeters",
        "groups": groups,
        "relative_pairs_used": pair_count,
        "T_rob_cam": transform.tolist(),
        "validation": validation,
    }
    path = folder / "T_rob_cam.yaml"
    with path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(output, file, sort_keys=False)
    print(np.array2string(transform, precision=6))
    for metric in ("position_mm", "rotation_deg"):
        summary = validation[metric]
        print(f"{metric}: mean={summary['mean']:.3f}, max={summary['max']:.3f}")
    print(f"{len(groups)} 组位姿，使用 {pair_count} 对相对运动。结果：{path}")


if __name__ == "__main__":
    main()
