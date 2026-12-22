"""模块 2：视觉感知与三维目标定位（桌面基准 + 顶面精确几何中心定位，彻底消除斜视偏心与背景误检）。"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from ultralytics import YOLO


# ==================== 1. 数据结构 ====================

@dataclass
class Detection3D:
    """视觉定位模块的统一输出结构（交给 main.py 传递给手眼变换与日志模块）。"""

    found: bool                             # 是否找到唯一合格目标方块
    target_class: str                       # 目标类别名（如 "red_cube"）
    confidence: float                       # YOLO 检测置信度
    cam_xyz_mm: tuple[float, float, float]  # 方块在彩色相机坐标系下的三维中心 (mm)
    base_xyz_mm: tuple[float, float, float] | None  # 由顶面几何算法直接解出的基座系中心 (mm，可选)
    valid_points: int                       # 参与定位的有效顶面/掩膜点数
    vision_ms: float                        # 推理与三维定位耗时 (ms)
    message: str                            # 状态说明或失败原因
    annotated_image: np.ndarray | None = None


# ==================== 2. 视觉定位核心类 ====================

class VisionLocalizer:
    """
    职责：
    1. 驱动 Gemini 2L 采集像素对齐且时间同步的彩色+深度图（拍图前自动丢弃队列旧帧）；
    2. 用实验十一 YOLO26-Seg 分割目标掩膜；
    3. 结合手眼矩阵 T_base_cam 估计局部桌面高度，提取方块顶面（桌面 + 30 mm）并检验真实物理宽度
       （16~46 mm），算出无斜视偏心的方块几何中心。
    """

    def __init__(
        self,
        model_path: Path,
        lab12_dir: Path,
        camera_cfg: dict[str, Any],
        vision_cfg: dict[str, Any],
        T_base_cam: np.ndarray | None = None,
    ):
        self.model_path = Path(model_path).resolve()
        self.lab12_dir = Path(lab12_dir).resolve()
        self.camera_cfg = camera_cfg
        self.T_base_cam = T_base_cam  # 用于把点云变到基座系，精确分离“桌面”和“30mm顶面”

        # ---------- (1) 推理设备与定位参数 ----------
        dev = str(vision_cfg.get("device", "auto")).lower()
        self.device = ("0" if torch.cuda.is_available() else "cpu") if dev == "auto" else dev

        self.conf_threshold = float(vision_cfg.get("conf_threshold", 0.45))
        self.imgsz = int(vision_cfg.get("imgsz", 640))
        self.cube_side_mm = float(vision_cfg.get("cube_side_mm", 30.0))
        span = vision_cfg.get("top_span_range_mm", [16.0, 46.0])
        self.min_span_mm, self.max_span_mm = float(span[0]), float(span[1])
        self.table_margin_px = int(vision_cfg.get("table_margin_px", 18))
        self.height_tol_mm = float(vision_cfg.get("height_tol_mm", 6.0))
        self.mask_erode_px = int(vision_cfg.get("mask_erode_px", 3))
        self.depth_iqr_factor = float(vision_cfg.get("depth_iqr_factor", 1.5))
        self.min_valid_points = int(vision_cfg.get("min_valid_points", 30))
        self.require_unique_color = bool(vision_cfg.get("require_unique_color", True))

        self.min_depth_mm = float(camera_cfg.get("min_depth_mm", 200.0))
        self.max_depth_mm = float(camera_cfg.get("max_depth_mm", 1500.0))
        self.flush_frames = int(camera_cfg.get("flush_frames", 2))

        # ---------- (2) 加载 YOLO 权重 & 初始化 Gemini 2L ----------
        print(f"[视觉] 加载 YOLO26-Seg: {self.model_path} (device={self.device})")
        self.model = YOLO(str(self.model_path))
        self.camera = None
        self.intrinsics: dict[str, float] = {}
        self._init_camera()

    def _init_camera(self) -> None:
        """借用实验十二 OrbbecCamera 打开相机，优先使用硬件 D2C 对齐（不支持时自动降级 SW）。"""
        if str(self.lab12_dir) not in sys.path:
            sys.path.insert(0, str(self.lab12_dir))

        from camera_utils import OrbbecCamera
        from pyorbbecsdk import OBFormat

        devices = OrbbecCamera.list_connected_devices()
        if not devices:
            raise RuntimeError("未检测到 Gemini 2L 相机，请检查 USB 3.0 连接")

        color_res = tuple(self.camera_cfg.get("color_resolution", [1280, 720]))
        depth_res = tuple(self.camera_cfg.get("depth_resolution", [1280, 800]))
        fps = int(self.camera_cfg.get("fps", 30))
        align_mode = str(self.camera_cfg.get("align_mode", "HW"))

        try:
            self.camera = OrbbecCamera(
                serial_number=devices[0]["serial_number"],
                color_resolution=color_res,
                depth_resolution=depth_res,
                fps=fps,
                align_mode=align_mode,
                enable_sync=True,
                enable_point_cloud=True,
                color_format=OBFormat.MJPG,
            )
        except Exception:
            # 硬件对齐不可用时自动切回软件对齐
            self.camera = OrbbecCamera(
                serial_number=devices[0]["serial_number"],
                color_resolution=color_res,
                depth_resolution=depth_res,
                fps=fps,
                align_mode="SW",
                enable_sync=True,
                enable_point_cloud=True,
                color_format=OBFormat.MJPG,
            )

        # 丢弃开机初始帧等待自动曝光收敛
        for _ in range(int(self.camera_cfg.get("warmup_frames", 5))):
            self.camera.pipeline.wait_for_frames(1000)

        intr = self.camera.color_intrinsics
        self.intrinsics = {"fx": float(intr.fx), "fy": float(intr.fy), "cx": float(intr.cx), "cy": float(intr.cy)}
        print(f"[视觉] 相机就绪: fx={intr.fx:.1f}, fy={intr.fy:.1f}, cx={intr.cx:.1f}, cy={intr.cy:.1f}")

    # ==================== 3. 实时采帧与顶面几何定位 ====================

    def capture_aligned_rgbd(self) -> tuple[np.ndarray, np.ndarray]:
        """采集一帧最新且对齐到彩色画幅的 (color_bgr, depth_mm)，先冲掉队列旧帧防延迟。"""
        from camera_utils import frame_to_bgr_image

        # 丢弃可能滞留在缓冲区里的旧帧，确保拿到说话后此刻的最新画面
        for _ in range(self.flush_frames):
            self.camera.pipeline.wait_for_frames(200)

        for _ in range(10):
            frames = self.camera.pipeline.wait_for_frames(1000)
            if frames is None:
                continue

            # 硬件对齐 (HW) 下深度帧已在设备端对齐到彩色，无需再用软件 AlignFilter 重复对齐
            use_sw_filter = (
                getattr(self.camera, "active_align_mode", "SW") != "HW"
                and self.camera.align_filter is not None
            )
            aligned = self.camera.align_filter.process(frames) if use_sw_filter else frames
            if aligned is None:
                continue

            fset = aligned.as_frame_set() if hasattr(aligned, "as_frame_set") else aligned
            color_frame, depth_frame = fset.get_color_frame(), fset.get_depth_frame()
            if color_frame is None or depth_frame is None:
                continue

            color_bgr = frame_to_bgr_image(color_frame)
            if color_bgr is None:
                continue

            w, h = depth_frame.get_width(), depth_frame.get_height()
            raw = np.frombuffer(depth_frame.get_data(), dtype=np.uint16).copy().reshape((h, w))
            depth_mm = raw.astype(np.float32) * depth_frame.get_depth_scale()
            if depth_mm.shape[:2] != color_bgr.shape[:2]:
                depth_mm = cv2.resize(depth_mm, (color_bgr.shape[1], color_bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
            return color_bgr, depth_mm

        raise RuntimeError("连续采帧失败，无法获取对齐 RGB-D 图像")

    def _locate_by_table_and_top(
        self, mask: np.ndarray, depth_mm: np.ndarray
    ) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[int, int], int] | None:
        """
        桌面基准 + 顶面精确几何定位算法（彻底消除斜视角侧面偏心和背景误检）：
        1. 取目标掩膜向外扩 18 px 的局部框，把所有有效深度反投影并变到机器人基座系；
        2. 用掩膜外围像素估算局部桌面高度 table_z，并校验桌面平整度（淘汰悬空手/屏幕）；
        3. 提取掩膜内高度位于“桌面 + 30 mm (±6 mm)”的纯顶面点，并检验其水平跨度在 16~46 mm；
        4. 对纯顶面点求均值得到顶面中心，向下减半个边长 (15 mm) 即方块真实三维几何中心。
        """
        if self.T_base_cam is None:
            return None

        h_img, w_img = depth_mm.shape[:2]
        x, y, w, h = cv2.boundingRect(mask)
        m = self.table_margin_px
        x0, y0 = max(0, x - m), max(0, y - m)
        x1, y1 = min(w_img, x + w + m), min(h_img, y + h + m)

        roi_depth = depth_mm[y0:y1, x0:x1]
        roi_mask = mask[y0:y1, x0:x1] > 0
        vs, us = np.nonzero(np.isfinite(roi_depth) & (roi_depth >= self.min_depth_mm) & (roi_depth <= self.max_depth_mm))
        if len(us) < 100:
            return None

        # 反投影局部区域全部像素到相机系，再乘 T_base_cam 变到机械臂基座系
        fx, fy = self.intrinsics["fx"], self.intrinsics["fy"]
        cx, cy = self.intrinsics["cx"], self.intrinsics["cy"]
        u_full = (us + x0).astype(np.float64)
        v_full = (vs + y0).astype(np.float64)
        z_vals = roi_depth[vs, us].astype(np.float64)

        cam_pts = np.column_stack([(u_full - cx) * z_vals / fx, (v_full - cy) * z_vals / fy, z_vals])
        R = self.T_base_cam[:3, :3]
        t = self.T_base_cam[:3, 3]
        base_pts = cam_pts @ R.T + t  # 对所有点批量执行 R @ P_cam + t

        # 1. 用掩膜外围点估算局部桌面高度，验证周围确实是平整桌面
        inside = roi_mask[vs, us]
        around_z = base_pts[~inside, 2]
        if len(around_z) < 100:
            return None
        table_z = float(np.median(around_z))
        if float(np.mean(np.abs(around_z - table_z) < self.height_tol_mm)) < 0.4:
            return None

        # 2. 只保留掩膜内位于方块顶面高度（table_z + 30 mm ± 6 mm）的点，剥离倾斜侧面干扰
        top_mask = inside & (np.abs(base_pts[:, 2] - (table_z + self.cube_side_mm)) < self.height_tol_mm)
        top_count = int(top_mask.sum())
        if top_count < max(60, int(0.2 * int(mask.sum()))):
            return None

        # 3. 校验顶面真实水平跨度必须落在 16~46 mm（30 mm 方块），直接淘汰鼠标/电脑屏幕/严重遮挡
        xy_span = np.ptp(np.percentile(base_pts[top_mask, :2], [2, 98], axis=0), axis=0)
        if np.any((xy_span < self.min_span_mm) | (xy_span > self.max_span_mm)):
            return None

        # 4. 计算顶面中心，向下偏移半个方块高度 (15 mm) 得到方块几何中心
        p_cam_top = cam_pts[top_mask].mean(axis=0)
        p_base_top = base_pts[top_mask].mean(axis=0)
        p_base_center = p_base_top - np.array([0.0, 0.0, self.cube_side_mm / 2.0])
        u_mid = int(np.rint(np.mean(u_full[top_mask])))
        v_mid = int(np.rint(np.mean(v_full[top_mask])))
        return (
            (float(p_cam_top[0]), float(p_cam_top[1]), float(p_cam_top[2])),
            (float(p_base_center[0]), float(p_base_center[1]), float(p_base_center[2])),
            (u_mid, v_mid),
            top_count,
        )

    def locate_target(self, target_class: str) -> Detection3D:
        """
        主定位流程：采帧 -> YOLO26-Seg 分割 -> 逐个掩膜执行桌面+顶面几何筛选 -> 画准星返回。
        """
        color_bgr, depth_mm = self.capture_aligned_rgbd()
        t0 = time.perf_counter()

        # ---------- 第 1 步：YOLO26-Seg 实例分割 ----------
        result = self.model.predict(
            source=color_bgr, conf=self.conf_threshold, imgsz=self.imgsz, device=self.device, verbose=False
        )[0]
        annotated = result.plot()
        boxes, masks, names = result.boxes, result.masks, result.names

        if boxes is None or masks is None or len(boxes) == 0:
            ms = (time.perf_counter() - t0) * 1000.0
            return Detection3D(False, target_class, 0.0, (0.0, 0.0, 0.0), None, 0, ms, "画面中未检测到任何方块", annotated)

        # ---------- 第 2 步：对所有匹配颜色的实例做顶面 3D 几何验证 ----------
        h_img, w_img = color_bgr.shape[:2]
        candidates = []
        for i, (cls_id, conf) in enumerate(zip(boxes.cls.tolist(), boxes.conf.tolist())):
            if names[int(cls_id)] != target_class:
                continue
            raw_mask = masks.data[i].cpu().numpy()
            mask = (cv2.resize(raw_mask, (w_img, h_img), interpolation=cv2.INTER_NEAREST) > 0.5).astype(np.uint8)
            geom = self._locate_by_table_and_top(mask, depth_mm)
            if geom is not None:
                candidates.append((float(conf), geom))

        # ---------- 第 3 步：安全唯一性判定（同色有多个合格方块时不乱猜） ----------
        if not candidates:
            seen = ", ".join(sorted({names[int(c)] for c in boxes.cls.tolist()}))
            ms = (time.perf_counter() - t0) * 1000.0
            return Detection3D(False, target_class, 0.0, (0.0, 0.0, 0.0), None, 0, ms, f"未检测到合格的 {target_class}（画面检出: {seen}）", annotated)

        if self.require_unique_color and len(candidates) > 1:
            ms = (time.perf_counter() - t0) * 1000.0
            return Detection3D(False, target_class, 0.0, (0.0, 0.0, 0.0), None, 0, ms, f"画面中同时存在 {len(candidates)} 个合格 {target_class}，为防抓错已跳过", annotated)

        # 取置信度最高的合格目标
        candidates.sort(key=lambda item: item[0], reverse=True)
        best_conf, (cam_xyz, base_xyz, (u_mid, v_mid), top_cnt) = candidates[0]

        # ---------- 第 4 步：在复核图上画黄色十字准星和基座系坐标 ----------
        cv2.drawMarker(annotated, (u_mid, v_mid), (0, 255, 255), cv2.MARKER_CROSS, 24, 2)
        text = f"{target_class} base=({base_xyz[0]:.1f}, {base_xyz[1]:.1f}) mm"
        cv2.putText(annotated, text, (max(10, u_mid - 130), max(30, v_mid - 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA)

        ms = (time.perf_counter() - t0) * 1000.0
        return Detection3D(True, target_class, best_conf, cam_xyz, base_xyz, top_cnt, ms, "定位成功", annotated)

    def close(self) -> None:
        """程序结束时关闭相机流，释放 USB 占用。"""
        if self.camera is not None:
            self.camera.close()
            self.camera = None
