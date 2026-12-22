"""实验十三 任务三：测量重建模型的关键尺寸，并与卡尺实测值对比（误差要求 ±1 mm）。

先运行 task3_reconstruct.py 生成点云，再运行：python task3_measure.py
"""
import csv
from contextlib import chdir
from pathlib import Path

import numpy as np
import open3d as o3d

RESULT_DIR = Path(__file__).resolve().parent / "处理结果"

# 游标卡尺实测值（mm），未测量的项目填 None
CALIPER = {
    "底板边长A": None,
    "底板边长B": None,
    "底板厚度": None,
    "肋板高": None,
    "工件总高": None,
    "肋板1厚度": None,
    "肋板2厚度": None,
}
TOLERANCE = 1.0  # mm


def load_points(name):
    # Windows 版 Open3D 不支持中文路径，因此先进入目录再读取
    with chdir(RESULT_DIR):
        return np.asarray(o3d.io.read_point_cloud(name).points)


def peak_position(x, bin_size=0.1, window=0.5):
    """一个平面在某坐标方向上的位置：取直方图中点数最多处，再求其附近点的中位数。"""
    counts, edges = np.histogram(x, bins=np.arange(x.min(), x.max() + bin_size, bin_size))
    peak = edges[counts.argmax()] + bin_size / 2
    return np.median(x[np.abs(x - peak) < window])


def rotate(xy, angle_deg):
    """把 XY 坐标转到与底板边对齐的 uv 坐标系（u 沿底板边 A，v 沿底板边 B）。"""
    a = np.deg2rad(angle_deg)
    return xy @ np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def rect_size(xy):
    """平面点集的最小面积外接矩形：每 0.1° 旋转一次，找面积最小的方向。"""
    best = None
    for angle in np.arange(0, 90, 0.1):
        lo, hi = np.percentile(rotate(xy, angle), [0.1, 99.9], axis=0)  # 去掉边缘零星噪点
        size = hi - lo
        if best is None or size[0] * size[1] < best[0][0] * best[0][1]:
            best = (size, angle)
    return best


def rib_thickness(uv, axis):
    """沿 axis 方向的肋板厚度：取肋板两侧面在垂直方向上的位置之差。

    避开十字交叉处（离中心 15 mm 以内）和肋板端部，只用中间段的点。
    """
    along, across = uv[:, axis], uv[:, 1 - axis]
    dist = np.abs(along - np.median(along))
    x = across[(dist > 15) & (dist < 55)]
    x = x[np.abs(x - np.median(x)) < 10]          # 只留这一条肋板附近的点
    mid = np.median(x)
    return peak_position(x[x > mid]) - peak_position(x[x < mid])


def main():
    work = load_points("final_reconstruction.pcd")   # 工件点云（台面已被直通滤波去除）
    merged = load_points("1_merged.pcd")              # 合并后的原始点云，用来找台面

    # 1. 各参考平面高度（水平面在 Z 直方图上是一个尖峰）
    r = np.hypot(merged[:, 0], merged[:, 1])
    table_z = peak_position(merged[(r > 100) & (r < 120), 2])   # 工件外围一圈的转台台面
    base_z = peak_position(work[:, 2])                          # 底板上表面（工件中最大的水平面）
    top_z = np.percentile(work[:, 2], 99.9)                     # 肋板顶端，去掉 0.1% 的噪点

    # 2. 底板长宽：取底板上表面那一层点，求最小外接矩形
    layer = work[np.abs(work[:, 2] - base_z) < 0.8, :2]
    (side_a, side_b), angle = rect_size(layer)

    # 3. 肋板厚度：两条肋板分别平行于底板两边，取底板以上、顶端以下的点
    rib = work[(work[:, 2] > base_z + 10) & (work[:, 2] < top_z - 10), :2]
    rib_uv = rotate(rib, angle)

    print(f"台面 Z = {table_z:.3f} mm，底板上表面 Z = {base_z:.3f} mm，肋板顶端 Z = {top_z:.3f} mm")
    print(f"底板边长 A 的方向：与转台 X 轴成 {angle:.1f}°（肋板1 沿 A 方向，肋板2 沿 B 方向）\n")

    measured = {
        "底板边长A": side_a,
        "底板边长B": side_b,
        "底板厚度": base_z - table_z,
        "肋板高": top_z - base_z,
        "工件总高": top_z - table_z,
        "肋板1厚度": rib_thickness(rib_uv, 0),
        "肋板2厚度": rib_thickness(rib_uv, 1),
    }

    # 4. 与卡尺实测值对比：误差 = 点云测量值 - 卡尺实测值
    rows = [["项目", "点云测量/mm", "卡尺实测/mm", "误差/mm", "判定(±1 mm)"]]
    for name, value in measured.items():
        actual = CALIPER[name]
        if actual is None:
            rows.append([name, f"{value:.2f}", "", "", "待测"])
        else:
            err = value - actual
            rows.append([name, f"{value:.2f}", f"{actual:.2f}", f"{err:+.2f}",
                         "合格" if abs(err) <= TOLERANCE else "超差"])

    for row in rows:
        print("".join(f"{cell:<14}" for cell in row))
    with open(RESULT_DIR / "尺寸测量结果.csv", "w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerows(rows)
    print("\n已保存 处理结果/尺寸测量结果.csv")


if __name__ == "__main__":
    main()
