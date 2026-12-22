import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import plotly.graph_objects as go


def load_xyz_image(path, width, height):
    count = width * height
    expected = {
        b"FIELDS": [b"x", b"y", b"z"],
        b"SIZE": [b"4", b"4", b"4"],
        b"TYPE": [b"F", b"F", b"F"],
        b"WIDTH": [str(width).encode()],
        b"HEIGHT": [str(height).encode()],
        b"POINTS": [str(count).encode()],
        b"DATA": [b"binary"],
    }

    with path.open("rb") as file:
        header = {}
        for line in file:
            parts = line.split()
            if not parts or parts[0].startswith(b"#"):
                continue
            header[parts[0]] = parts[1:]
            if parts[0] == b"DATA":
                break

        if any(header.get(key) != value for key, value in expected.items()):
            raise ValueError("PCD 格式或尺寸与图像不匹配")
        if header.get(b"COUNT", [b"1", b"1", b"1"]) != [b"1", b"1", b"1"]:
            raise ValueError("PCD 坐标字段应各包含一个值")

        xyz = np.fromfile(file, dtype="<f4", count=count * 3)

    if xyz.size != count * 3:
        raise ValueError("PCD 数据长度不足")

    return xyz.reshape(height, width, 3)


def main():
    folder = Path(__file__).resolve().parent
    groups = defaultdict(list)
    with (folder / "centers_2d.csv").open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            groups[row["group"]].append(row)

    output_path = folder / "centers_3d.csv"
    figure = go.Figure()
    displayed_groups = []
    valid_count = 0
    with output_path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["group", "point", "u", "v", "X", "Y", "Z", "status"])

        for group, rows in groups.items():
            width = int(rows[0]["width"])
            height = int(rows[0]["height"])

            try:
                xyz_image = load_xyz_image(folder / "data" / f"{group}.pcd", width, height)
            except (OSError, ValueError) as exc:
                print(f"{group}：{exc}")
                for row in rows:
                    writer.writerow([group, row["point"], row["u"], row["v"], "", "", "", str(exc)])
                continue

            valid_mask = np.isfinite(xyz_image).all(axis=2) & np.any(xyz_image != 0, axis=2)
            cloud_points = xyz_image[valid_mask]
            names = []
            landmarks = []
            for row in rows:
                u, v = float(row["u"]), float(row["v"])
                x, y = round(u), round(v)
                values = ["", "", ""]
                status = "像素超出范围"

                if 0 <= x < width and 0 <= y < height:
                    xyz = xyz_image[y, x]
                    status = "像素无有效 XYZ"
                    if valid_mask[y, x]:
                        values = xyz.tolist()
                        status = "有效"
                        names.append(row["point"])
                        landmarks.append(xyz)

                writer.writerow([group, row["point"], u, v, *values, status])

            visible = not displayed_groups
            displayed_groups.append(group)
            figure.add_trace(go.Scatter3d(
                x=cloud_points[:, 0], y=cloud_points[:, 1], z=cloud_points[:, 2],
                mode="markers", marker=dict(size=2, color="#547f9d"),
                name="点云", visible=visible, hoverinfo="skip",
            ))
            landmark_xyz = np.asarray(landmarks, dtype=np.float32).reshape(-1, 3)
            figure.add_trace(go.Scatter3d(
                x=landmark_xyz[:, 0], y=landmark_xyz[:, 1], z=landmark_xyz[:, 2],
                mode="markers+text", text=names, textposition="top center",
                marker=dict(size=7, color="#e53a25", line=dict(color="white", width=1)),
                name="标定特征点", visible=visible,
                hovertemplate="%{text}<br>X=%{x:.2f}<br>Y=%{y:.2f}<br>Z=%{z:.2f}<extra></extra>",
            ))
            valid_count += len(landmarks)
            print(f"{group}：有效 XYZ {len(landmarks)}/{len(rows)}")

    print(f"有效 XYZ：{valid_count}/27")
    print(f"结果表：{output_path}")

    if displayed_groups:
        buttons = [
            dict(
                label=group, method="update",
                args=[
                    {"visible": [index // 2 == selected for index in range(len(figure.data))]},
                    {"title.text": f"{group} 三维点云"},
                ],
            )
            for selected, group in enumerate(displayed_groups)
        ]
        figure.update_layout(
            title=f"{displayed_groups[0]} 三维点云",
            margin=dict(l=0, r=0, t=90, b=0),
            updatemenus=[dict(buttons=buttons, x=0.02, y=1.02)],
            scene=dict(
                aspectmode="data", dragmode="orbit",
                xaxis_title="X", yaxis_title="Y", zaxis_title="Z",
                camera=dict(eye=dict(x=0.5, y=-0.35, z=-1.8), up=dict(x=0, y=-1, z=0)),
            ),
        )
        viewer_path = folder / "pointcloud.html"
        figure.write_html(viewer_path, include_plotlyjs=True)
        print(f"点云图：{viewer_path}")


if __name__ == "__main__":
    main()
