"""实验九任务 1：棋盘格角点检测。"""

from argparse import Namespace

import cv2

from exp09_common import LAB_FOLDER, OUTPUT, create_run_folder, read_photo, save_grid_results


IMAGE_FILE = LAB_FOLDER / "images" / "chessboard.png"
PATTERN_SIZE = (11, 8)


def chessboard(args, *, output_folder=OUTPUT):
    photo, gray = read_photo(args.image)
    size = (args.cols, args.rows)
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    found, corners = cv2.findChessboardCorners(gray, size, flags)
    if not found:
        raise ValueError("未找到完整棋盘格，请核对内角点列数、行数，并检查板边是否完整清楚。")
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
    save_grid_results(photo, size, refined, args.image, "chessboard", output_folder=output_folder)
    print("角点细化参数：窗口 (11, 11)，最多迭代 30 次，终止精度 0.001。")


def main():
    cols, rows = PATTERN_SIZE
    args = Namespace(
        image=IMAGE_FILE,
        cols=cols,
        rows=rows,
    )
    chessboard(args, output_folder=create_run_folder("chessboard"))


if __name__ == "__main__":
    main()
