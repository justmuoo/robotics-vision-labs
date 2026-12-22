"""备用快速标定工具：利用 4~8 组对应三维点（Kabsch/SVD）直接求解手眼矩阵 T_base_cam。"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_POINTS_FILE = ROOT / "config" / "calib_points.yaml"
DEFAULT_OUTPUT_FILE = ROOT / "config" / "hand_eye.yaml"


def create_template(path: Path) -> None:
    # 没有配对点文件时，自动生成一份带示例坐标的 YAML 模板
    template = {
        "unit": "mm",
        "note": "至少填入 4~6 组不共线的配对点（cam=相机系质心，base=示教器基座坐标）",
        "pairs": [
            {"id": 1, "cam": [0.0, 0.0, 500.0], "base": [300.0, 0.0, 50.0]},
            {"id": 2, "cam": [100.0, 0.0, 500.0], "base": [300.0, -100.0, 50.0]},
            {"id": 3, "cam": [0.0, 100.0, 500.0], "base": [200.0, 0.0, 50.0]},
            {"id": 4, "cam": [80.0, 80.0, 470.0], "base": [220.0, -80.0, 80.0]},
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(template, f, allow_unicode=True, sort_keys=False)


def solve_rigid_transform_kabsch(pts_src: np.ndarray, pts_dst: np.ndarray) -> np.ndarray:
    if pts_src.shape != pts_dst.shape or pts_src.shape[0] < 3 or pts_src.shape[1] != 3:
        raise ValueError("配对点至少需要 3 组三维坐标且数量一致")

    # 第 1 步：两组点各自减去自己的质心（先把平移剥离出来，只算纯旋转）
    c_src = pts_src.mean(axis=0)
    c_dst = pts_dst.mean(axis=0)
    q_src = pts_src - c_src
    q_dst = pts_dst - c_dst

    # 第 2 步：对协方差矩阵做 SVD 分解，求最优旋转矩阵 R（确保 det(R)=+1 不发生镜像翻转）
    H = q_src.T @ q_dst
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T

    # 第 3 步：由 t = dst质心 - R × src质心 还原平移，拼成 4x4 齐次矩阵返回
    t = c_dst - R @ c_src
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def main() -> None:
    parser = argparse.ArgumentParser(description="眼在手外多点刚体标定工具 (Kabsch/SVD)")
    parser.add_argument("--points", type=Path, default=DEFAULT_POINTS_FILE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_FILE)
    parser.add_argument("--init-template", action="store_true", help="生成配对点模板文件")
    args = parser.parse_args()

    # 读入配对点（如果没有就先建模板退出）
    if args.init_template or not args.points.is_file():
        create_template(args.points)
        print(f"已生成配对点模板: {args.points}，填好实测坐标后重新运行即可。")
        return

    with args.points.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    pairs = data.get("pairs", [])
    if len(pairs) < 4:
        raise ValueError(f"建议至少提供 4 组配对点，当前仅有 {len(pairs)} 组")

    pts_cam = np.array([p["cam"] for p in pairs], dtype=np.float64)
    pts_base = np.array([p["base"] for p in pairs], dtype=np.float64)

    # 求解 T_base_cam -> 把每个 cam 点乘进去验算误差 RMSE -> 写入 config/hand_eye.yaml
    T_base_cam = solve_rigid_transform_kabsch(pts_cam, pts_base)
    pts_cam_h = np.hstack([pts_cam, np.ones((len(pts_cam), 1))])
    pts_pred = (T_base_cam @ pts_cam_h.T).T[:, :3]
    errors = np.linalg.norm(pts_pred - pts_base, axis=1)
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    max_err = float(np.max(errors))

    np.set_printoptions(precision=6, suppress=True)
    print("求得的 T_base_cam (mm):\n", T_base_cam)
    for idx, (pair, err) in enumerate(zip(pairs, errors), start=1):
        print(f"  点 {pair.get('id', idx)}: 误差 = {err:.2f} mm")
    print(f"RMSE = {rmse:.2f} mm | 最大误差 = {max_err:.2f} mm")

    out_data = {
        "calibrated": False,
        "unit": str(data.get("unit", "mm")),
        "method": "Kabsch_SVD_PointRegistration",
        "num_pairs": len(pairs),
        "rmse_mm": round(rmse, 3),
        "max_error_mm": round(max_err, 3),
        "T_base_cam": [[round(float(v), 6) for v in row] for row in T_base_cam.tolist()],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        yaml.safe_dump(out_data, f, allow_unicode=True, sort_keys=False)
    print(f"标定矩阵已保存至: {args.output}")


if __name__ == "__main__":
    main()
