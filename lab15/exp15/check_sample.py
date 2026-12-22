from pathlib import Path

import cv2
import numpy as np
import open3d as o3d


folder = Path(__file__).resolve().parent
image_path = folder / "data" / "15-1.bmp"
cloud_path = folder / "data" / "15-1.pcd"

if not image_path.is_file():
    raise FileNotFoundError(f"找不到图像：{image_path}")
if not cloud_path.is_file():
    raise FileNotFoundError(f"找不到点云：{cloud_path}")

image = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
if image is None:
    raise ValueError(f"图像解码失败：{image_path}")

'''
cloud = o3d.io.read_point_cloud(str(cloud_path))
points = np.asarray(cloud.points)
if len(points) == 0:
    raise ValueError(f"点云为空或读取失败：{cloud_path}")
'''
with cloud_path.open("rb") as pcd_file:
    point_count = None

    for line in pcd_file:
        parts = line.strip().split()
        if parts[:1] == [b"POINTS"]:
            point_count = int(parts[1])
        elif parts[:1] == [b"DATA"]:
            if parts != [b"DATA", b"binary"]:
                raise ValueError(f"此读取代码要求二进制 PCD：{cloud_path}")
            break
    else:
        raise ValueError(f"PCD 文件头缺少 DATA 字段：{cloud_path}")

    if point_count is None or point_count <= 0:
        raise ValueError(f"PCD 文件头缺少有效的 POINTS 字段：{cloud_path}")

    xyz = np.fromfile(pcd_file, dtype="<f4", count=point_count * 3)

if xyz.size != point_count * 3:
    raise ValueError(f"PCD 数据长度与文件头不一致：{cloud_path}")

points = xyz.reshape(point_count, 3)

height, width = image.shape[:2]
print(f"图像尺寸（宽 × 高）：{width} × {height}")
print(f"图像像素数：{width * height}")
print(f"点云点数：{len(points)}")
print(f"有效 XYZ 点数：{np.isfinite(points).all(axis=1).sum()}")
