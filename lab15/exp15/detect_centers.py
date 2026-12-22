from pathlib import Path

import cv2
import numpy as np


folder = Path(__file__).resolve().parent
image_path = folder / "data" / "15-1.bmp"
output_path = folder / "15-1_centers.png"

gray = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
if gray is None:
    raise ValueError(f"无法读取图像：{image_path}")

# 在 768 × 480 的预览图上选取标定板区域，再换算到原图坐标。
roi_preview = np.array(
    [[260, 148], [387, 185], [450, 291], [436, 300], [269, 252]],
    dtype=np.float64,
)
height, width = gray.shape
roi = np.rint(roi_preview * [width / 768, height / 480]).astype(np.int32)

mask = np.zeros_like(gray)
cv2.fillPoly(mask, [roi], 255)

# 仅用选定区域内的像素计算二值化阈值。
'''
threshold, _ = cv2.threshold(
    gray[mask != 0], 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU
)
'''
threshold = 45

binary = np.zeros_like(gray)
binary[(gray > threshold) & (mask != 0)] = 255

contours, _ = cv2.findContours(
    binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
)

inner_mask = cv2.erode(mask, np.ones((3, 3), dtype=np.uint8))

ellipses = []
for contour in contours:
    if len(contour) < 5 or not 150 <= cv2.contourArea(contour) <= 2600:
        continue

    # 跳过接触选区边界的轮廓，过滤板边亮条。
    xy = contour[:, 0, :]
    if np.any(inner_mask[xy[:, 1], xy[:, 0]] == 0):
        continue

    ellipse = cv2.fitEllipse(contour)
    short_axis, long_axis = sorted(ellipse[1])
    if long_axis > 0 and short_axis / long_axis >= 0.30:
        ellipses.append(ellipse)

# 按图像纵坐标编号，方便核对检测结果。
ellipses.sort(key=lambda ellipse: ellipse[0][1])
preview = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
cv2.polylines(preview, [roi], True, (255, 180, 0), 2)

for index, ellipse in enumerate(ellipses, start=1):
    u, v = ellipse[0]
    x, y = round(u), round(v)
    cv2.ellipse(preview, ellipse, (0, 255, 0), 2)
    cv2.circle(preview, (x, y), 4, (0, 0, 255), -1)
    cv2.putText(
        preview, str(index), (x + 8, y - 8),
        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2,
    )
    print(f"{index:02d}  u={u:.2f}, v={v:.2f}")

feature_ids = {"P_O": 20, "P_A": 7, "P_B": 16}

for name, index in feature_ids.items():
    u, v = ellipses[index - 1][0]
    x, y = round(u), round(v)
    cv2.circle(preview, (x, y), 10, (255, 255, 0), 2)
    cv2.putText(
        preview, name, (x + 10, y + 22),
        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2,
    )
    print(f"{name}（{index} 号）：u={u:.2f}, v={v:.2f}")

ok, encoded = cv2.imencode(".png", preview)
if not ok:
    raise RuntimeError("检测结果图编码失败")
encoded.tofile(output_path)

print(f"检测到 {len(ellipses)} 个候选圆心，预期 20 个")
print(f"结果图：{output_path}")
