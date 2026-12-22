"""模块 3：手眼坐标变换与安全限位检查（负责加载手眼矩阵、合成安全抓放位姿并做越界拦截）。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml


# ==================== 1. 数据结构 ====================

@dataclass
class TransformResult:
    """坐标变换模块的统一输出结构（交给 main.py 决定是否下发给机器人）。"""

    base_raw_xyz_mm: tuple[float, float, float]  # 方块在基座系下的原始几何中心 (mm)
    grasp_xyz_mm: tuple[float, float, float]     # 加微调补偿并锁抓握高度 (-75 mm) 后的抓取点
    approach_xyz_mm: tuple[float, float, float]  # 悬停接近点 (-40 mm，先到位再相对下降 -35 mm)
    rpy_deg: tuple[float, float, float]          # 末端垂直向下抓取姿态 (Rx, Ry, Rz, 度)
    is_safe: bool                                # 是否落在安全工作空间内
    message: str


# ==================== 2. 手眼变换与安全检查核心类 ====================

class HandEyeTransformer:
    """加载 T_base_cam 眼在手外矩阵，合成最终抓取/悬停点并在下发前做安全限位校验。"""

    def __init__(self, hand_eye_path: Path, grasp_cfg: dict[str, Any]):
        self.grasp_cfg = grasp_cfg
        with Path(hand_eye_path).open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f)

        self.calibrated = data.get("calibrated") is True
        self.T_base_cam = np.asarray(data["T_base_cam"], dtype=np.float64)
        if self.T_base_cam.shape != (4, 4):
            raise ValueError(f"T_base_cam 必须为 4x4 矩阵，当前形状: {self.T_base_cam.shape}")

    # ==================== 3. 坐标变换与防撞校验流程 ====================

    def compute_grasp_pose(
        self,
        cam_xyz_mm: tuple[float, float, float],
        base_xyz_mm: tuple[float, float, float] | None = None,
    ) -> TransformResult:
        """
        生成机械臂最终执行位姿：
        若视觉模块已用顶面几何算法算出基座系中心 base_xyz_mm 则直接复用，
        否则执行 P_base = T_base_cam @ [Xc, Yc, Zc, 1]^T 完成坐标变换。
        """
        # 1. 得到方块基座系原始中心
        if base_xyz_mm is not None:
            base_raw = np.asarray(base_xyz_mm, dtype=np.float64)
        else:
            p_cam = np.array([cam_xyz_mm[0], cam_xyz_mm[1], cam_xyz_mm[2], 1.0], dtype=np.float64)
            base_raw = (self.T_base_cam @ p_cam)[:3]

        # 2. 叠加可选微调补偿，并锁定桌面稳抓高度 Z（-75 mm）
        offset = np.asarray(self.grasp_cfg.get("offset_mm", [0.0, 0.0, 0.0]), dtype=np.float64)
        target = base_raw + offset
        if self.grasp_cfg.get("use_fixed_grasp_z", True):
            target[2] = float(self.grasp_cfg["fixed_grasp_z_mm"])

        # 3. 向上抬高 35 mm 得到悬停接近点（Z = -40 mm），与 Coboπ 下降 -35 mm 动作精准衔接
        approach = target.copy()
        approach[2] += float(self.grasp_cfg.get("approach_offset_z_mm", 35.0))
        rpy = tuple(float(v) for v in self.grasp_cfg.get("default_rpy_deg", [-180.0, 0.0, -10.0]))

        # 4. 工作空间软限位检查（任一轴越界则拦截）
        is_safe = True
        msg = "坐标位于安全工作区内"
        bounds = self.grasp_cfg.get("workspace_bounds_mm", {})
        for idx, axis in enumerate(("x", "y", "z")):
            if axis in bounds:
                lo, hi = float(bounds[axis][0]), float(bounds[axis][1])
                if not (lo <= target[idx] <= hi):
                    is_safe = False
                    msg = f"{axis.upper()}={target[idx]:.1f} mm 超出安全区 [{lo:.1f}, {hi:.1f}] mm"
                    break

        return TransformResult(
            base_raw_xyz_mm=(float(base_raw[0]), float(base_raw[1]), float(base_raw[2])),
            grasp_xyz_mm=(float(target[0]), float(target[1]), float(target[2])),
            approach_xyz_mm=(float(approach[0]), float(approach[1]), float(approach[2])),
            rpy_deg=rpy,
            is_safe=is_safe,
            message=msg,
        )
