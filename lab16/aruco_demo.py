"""实验十六的 ArUco 识别演示。只读已保存的彩色图，不连接相机或机械臂。"""
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
POSE = 1  # 换成 2 到 9，可以看其他姿态的照片


def detect(gray, dictionary):
    """与 src/calibrate_hand_eye_aruco.py 相同的识别步骤。"""
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(dictionary, params)

    # 一次调用就能找到标记，并读出每个标记的编号和四个角点。
    corners, ids, rejected = detector.detectMarkers(gray)
    if ids is None:
        raise ValueError("没有识别到 ArUco 标记。")
    print("所有识别到的 ID：", ids.ravel().tolist())
    print("未通过识别的候选框数：", len(rejected))

    # 实验十六只使用夹爪上的 ID 0。先识别，后筛选。
    matches = np.flatnonzero(ids.ravel() == 0)
    if len(matches) != 1:
        raise ValueError(f"需要恰好一个 ID 0，实际找到了 {len(matches)} 个。")
    return corners[matches[0]][0]  # 形状 (4, 2)，四行分别对应四个角点


def read_bits(gray, points):
    """教学演示：用已识别的角点重现读格过程，方便观察。"""
    # 四个角点已经按标记自身的方向排序，将它们映射到正方形的四角。
    dst = np.float32([[0, 0], [319, 0], [319, 319], [0, 319]])
    matrix = cv2.getPerspectiveTransform(points, dst)
    square = cv2.warpPerspective(gray, matrix, (320, 320))
    _, bw = cv2.threshold(square, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # 外圈黑边占一格，内部是 6×6，共 8×8 格。每格 40×40 像素。
    bits = np.zeros((6, 6), dtype=np.uint8)
    for row in range(6):
        for col in range(6):
            y = (row + 1) * 40
            x = (col + 1) * 40
            cell = bw[y+6:y+34, x+6:x+34]  # 忽略格子边缘
            bits[row, col] = int(cell.mean() > 127.5)  # 白色占多数记 1
    return square, bits


def save_figure(image, points, square, bits, marker_id, output):
    """下面只负责画图，理解识别原理时可以先跳过。"""
    from matplotlib.figure import Figure
    from matplotlib.font_manager import FontProperties

    font = FontProperties(fname="C:/Windows/Fonts/msyh.ttc")
    fig = Figure(figsize=(12, 4.45), dpi=110, facecolor="white")
    axes = fig.subplots(1, 3)
    fig.subplots_adjust(left=.025, right=.975, bottom=.10, top=.86, wspace=.13)
    titles = ["实拍图中的四个角点", "透视校正后的标记", f"内部 6 × 6 编码   ID = {marker_id}"]
    for ax, title in zip(axes, titles):
        ax.set_title(title, fontproperties=font, fontsize=16, pad=13, color="#103752")
        ax.axis("off")

    ax = axes[0]
    ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    cx, cy = points.mean(axis=0)
    r = 1.40 * np.abs(points - [cx, cy]).max()
    ax.set_xlim(cx-r, cx+r)
    ax.set_ylim(cy+r, cy-r)
    ax.plot(*points[[0, 1, 2, 3, 0]].T, color="#21E6CA", lw=2)
    for i, (x, y) in enumerate(points):
        color = "#BD481F" if i == 0 else "#005B58"
        ax.scatter(x, y, s=68, c=color, edgecolors="white", zorder=3)
        ax.text(cx + 1.20*(x-cx), cy + 1.20*(y-cy), str(i), color="white",
                fontsize=12, ha="center", va="center", weight="bold",
                bbox=dict(boxstyle="circle,pad=0.26", fc=color, ec="white"))

    axes[1].imshow(square, cmap="gray", vmin=0, vmax=255)
    for edge in range(40, 320, 40):
        axes[1].axhline(edge-.5, lw=.8, color="#34BAAF")
        axes[1].axvline(edge-.5, lw=.8, color="#34BAAF")
    axes[1].text(19.5, 19.5, "0", color="white", ha="center", va="center",
                 fontsize=12, weight="bold", bbox=dict(boxstyle="circle", fc="#BD481F", ec="white"))
    axes[2].imshow(bits, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    for edge in np.arange(-.5, 6, 1):
        axes[2].axhline(edge, lw=1, color="#99AEB7")
        axes[2].axvline(edge, lw=1, color="#99AEB7")
    for (row, col), bit in np.ndenumerate(bits):
        axes[2].text(col, row, str(bit), ha="center", va="center", fontsize=17,
                     color="#103752" if bit else "white", weight="bold")
    fig.savefig(output)


def main():
    source = ROOT / "calib_data" / f"pose_{POSE:02d}_Color.png"
    image = cv2.imdecode(np.fromfile(source, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"无法读取图片 {source}")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_1000)
    points = detect(gray, dictionary)
    for i, (u, v) in enumerate(points):
        print(f"角点 {i}：({u:.2f}, {v:.2f}) 像素")

    # 以下部分用于解释 detectMarkers 的原理，原标定程序不需要再读一次。
    square, bits = read_bits(gray, points)
    print("读出的 36 个格子（黑 0、白 1）：\n", bits)
    ok, marker_id, _ = dictionary.identify(bits, 0.0)  # 教学复核要求逐格匹配
    if not ok or marker_id != 0:
        print("简化的读格演示未能完全匹配，请以 detectMarkers 的结果为准。")
        return
    print(f"查字典复核：ID = {marker_id}")
    output = ROOT / "results" / f"aruco_steps_{POSE:02d}.png"
    output.parent.mkdir(exist_ok=True)
    save_figure(image, points, square, bits, marker_id, output)
    print("已保存：", output)


if __name__ == "__main__":
    main()
