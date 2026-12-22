"""实验九任务 3：生成 ArUco 标记，并检测实拍照片。"""

from argparse import Namespace
from pathlib import Path

import cv2

from exp09_common import LAB_FOLDER, OUTPUT, create_run_folder, read_photo, save_png, save_points


ARUCO_DICTIONARY = "DICT_6X6_1000"
NAME = "demo"
STUDENT_ID = "001"
PHOTO_FILE = LAB_FOLDER / "images" / "aruco.png"


def aruco_dictionary():
    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, ARUCO_DICTIONARY))


def aruco_generate(args, *, output_folder=OUTPUT):
    from PIL import Image, ImageDraw, ImageFont

    if not args.student_id.isascii() or not args.student_id.isdecimal() or len(args.student_id) < 3:
        raise ValueError("学号至少填写 3 位数字。")
    marker_id = int(args.student_id[-3:]) % 250
    marker = cv2.aruco.generateImageMarker(aruco_dictionary(), marker_id, 500)

    # 留出白色边缘，在码外添加身份信息，便于打印和检测。
    canvas = Image.new("L", (660, 710), 255)
    canvas.paste(Image.fromarray(marker), (80, 65))
    draw = ImageDraw.Draw(canvas)
    font_path = r"C:\Windows\Fonts\msyh.ttc"
    def font(size):
        for source in (font_path, "DejaVuSans.ttf", "Arial.ttf"):
            try:
                return ImageFont.truetype(source, size)
            except OSError:
                continue
        return ImageFont.load_default(size=size)

    id_font, identity_font = font(40), font(28)
    draw.text((104, 586), f"ID: {marker_id}", font=id_font, fill=0, anchor="lt")
    identity = f"Name: {args.name}    StudentID: {args.student_id}"
    draw.text((104, 642), identity, font=identity_font, fill=0, anchor="lt")
    path = output_folder / f"aruco_ID{marker_id}.png"
    canvas.save(path)
    print(f"字典 {ARUCO_DICTIONARY}，ID {marker_id}。生成图：{path}")


def aruco_detect(args, *, output_folder=OUTPUT):
    photo, gray = read_photo(args.image)
    detector = cv2.aruco.ArucoDetector(aruco_dictionary(), cv2.aruco.DetectorParameters())
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None:
        raise ValueError("未识别到 ArUco，请确认使用同一本字典，整块码和白边都清晰可见。")

    cv2.aruco.drawDetectedMarkers(photo, corners, ids)
    stem = output_folder / f"aruco_detect_{args.image.stem}"
    save_png(Path(f"{stem}.png"), photo)
    rows = ((int(marker_id), index + 1, f"{x:.4f}", f"{y:.4f}")
            for marker_id, marker_corners in zip(ids.ravel(), corners)
            for index, (x, y) in enumerate(marker_corners.reshape(4, 2)))
    save_points(Path(f"{stem}.csv"), ("marker_id", "corner", "x_px", "y_px"), rows)
    print(f"字典 {ARUCO_DICTIONARY}，识别到 ID：{ids.ravel().tolist()}。")
    print(f"已保存标注图和四角坐标：{stem}.png / .csv")


def main():
    run_folder = create_run_folder("aruco")
    aruco_generate(Namespace(name=NAME, student_id=STUDENT_ID), output_folder=run_folder)
    aruco_detect(Namespace(image=PHOTO_FILE), output_folder=run_folder)


if __name__ == "__main__":
    main()
