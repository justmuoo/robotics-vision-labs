"""实验九任务 2：圆点板圆心检测。"""

from argparse import Namespace

import cv2

from exp09_common import LAB_FOLDER, OUTPUT, create_run_folder, read_photo, save_grid_results


IMAGE_FILE = LAB_FOLDER / "images" / "circles.png"
PATTERN_SIZE = (4, 5)
ASYMMETRIC = True
LIGHT_DOTS = True
MIN_AREA = 20
MAX_AREA = 50_000


def circles(args, *, output_folder=OUTPUT):
    if not (0 < args.min_area < args.max_area):
        raise ValueError("圆点面积筛选要求 0 < min-area < max-area。")
    photo, gray = read_photo(args.image)
    size = (args.cols, args.rows)
    parameters = cv2.SimpleBlobDetector_Params()
    parameters.filterByColor = True
    parameters.blobColor = 255 if args.light_dots else 0
    parameters.filterByArea = True
    parameters.minArea = args.min_area
    parameters.maxArea = args.max_area
    parameters.filterByCircularity = True
    parameters.minCircularity = 0.55
    parameters.filterByConvexity = True
    parameters.minConvexity = 0.70
    parameters.filterByInertia = True
    parameters.minInertiaRatio = 0.10
    detector = cv2.SimpleBlobDetector_create(parameters)
    flags = cv2.CALIB_CB_ASYMMETRIC_GRID if args.asymmetric else cv2.CALIB_CB_SYMMETRIC_GRID
    found, centers = cv2.findCirclesGrid(gray, size, flags=flags, blobDetector=detector)
    if not found:
        raise ValueError("未找到完整圆点阵列，请核对列行数、板型、圆点颜色和面积筛选范围。")
    save_grid_results(photo, size, centers, args.image, "circles", output_folder=output_folder)
    print(f"Blob 筛选参数：面积 {args.min_area:g}–{args.max_area:g} px²，"
          "最小圆度 0.55、最小凸度 0.70、最小惯性率 0.10。")


def main():
    cols, rows = PATTERN_SIZE
    args = Namespace(
        image=IMAGE_FILE,
        cols=cols,
        rows=rows,
        asymmetric=ASYMMETRIC,
        light_dots=LIGHT_DOTS,
        min_area=MIN_AREA,
        max_area=MAX_AREA,
    )
    circles(args, output_folder=create_run_folder("circles"))


if __name__ == "__main__":
    main()
