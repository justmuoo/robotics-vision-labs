import csv
import json
from pathlib import Path

import numpy as np


# KR 4 R600 nominal URDF joint origins. Translation converted to mm, RPY in degrees.
# https://github.com/kuka-ros/kuka_robot_descriptions/blob/master/kuka_agilus_support/urdf/kr4_r600_macro.xacro
JOINT_ORIGINS = (
    ((0.0, 0.0, 149.4), (180.0, 0.0, 0.0)),
    ((0.0, -63.6, -180.6), (90.0, 0.0, 0.0)),
    ((290.0, 0.0, -4.6), (0.0, 0.0, 0.0)),
    ((169.4, -20.0, -59.0), (90.0, 0.0, -90.0)),
    ((0.0, 45.0, -140.6), (0.0, 90.0, 90.0)),
    ((46.5, 0.0, -45.0), (90.0, 0.0, -90.0)),
)
FLANGE_ORIGIN = ((0.0, 0.0, -28.5), (0.0, 90.0, 0.0))


def rotation_z(angle_deg):
    angle = np.deg2rad(angle_deg)
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def origin_transform(position, rpy):
    roll, pitch, yaw = rpy
    cr, cp = np.cos(np.deg2rad([roll, pitch]))
    sr, sp = np.sin(np.deg2rad([roll, pitch]))
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    transform = np.eye(4)
    # URDF fixed-axis RPY corresponds to Rz(yaw) @ Ry(pitch) @ Rx(roll).
    transform[:3, :3] = rotation_z(yaw) @ ry @ rx
    transform[:3, 3] = position
    return transform


def forward_kinematics(joint_angles_deg):
    """Return the nominal flange-to-base transform with translation in mm."""
    angles = np.asarray(joint_angles_deg, dtype=float)
    if angles.shape != (6,) or not np.isfinite(angles).all():
        raise ValueError("需要 6 个有限的关节角度")

    transform = np.eye(4)
    for (position, rpy), angle in zip(JOINT_ORIGINS, angles):
        # All six revolute axes use +Z in their own URDF joint frames.
        transform = transform @ origin_transform(position, rpy)
        transform[:3, :3] = transform[:3, :3] @ rotation_z(angle)
    return transform @ origin_transform(*FLANGE_ORIGIN)


def main():
    folder = Path(__file__).resolve().parent
    transforms = {}
    with (folder / "joint_angles.csv").open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            group = row["group"]
            if group in transforms:
                raise ValueError(f"关节角记录组号重复：{group}")
            angles = [float(row[f"theta_{i}_deg"]) for i in range(1, 7)]
            transform = forward_kinematics(angles)
            transforms[group] = transform.tolist()
            print(f"{group} 法兰 XYZ (mm): {transform[:3, 3].round(3)}")

    if not transforms:
        raise ValueError("没有读到关节角记录")
    output_path = folder / "T_rob_fla.json"
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(transforms, file, indent=2)
        file.write("\n")
    print(f"已保存 {len(transforms)} 组标称法兰位姿：{output_path}")


if __name__ == "__main__":
    main()
